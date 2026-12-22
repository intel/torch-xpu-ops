// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const crypto = require('node:crypto');
const fs = require('node:fs');

const BOT_LOGIN = 'torchxpubot';
const MARKER = '<!-- bot:review -->';
const PREFIX = `${MARKER}\n`;
const FOLDED_PREFIX = '<details><summary>Outdated automated review';
const IN_PROGRESS = 'in progress';
const READY = 'ready for review';
const OPT_OUT = 'no automated review';

const VERDICTS = new Set(['ready_for_human_review', 'changes_requested']);
const SEVERITIES = new Set(['info', 'minor', 'major']);
const SEVERITY_RANK = { major: 0, minor: 1, info: 2 };

const MAX_FINDINGS = 25;
const MAX_MESSAGE = 1500;
const MAX_SUMMARY = 1500;
const MAX_PATH = 400;
const MAX_BODY = 60000;

const BLOCKING_MARK = '\u{1f534}';
const FOLDED_MARK = '\u26aa';
const PUSH_BACK = 'Disagree with a finding? Reply on its inline thread with your reasoning, then comment `@torchxpubot review` to request a re-review.';
const VERDICT_LINE = {
  changes_requested: 'changes requested before human review',
  ready_for_human_review: 'nothing blocking; ready for human review',
};

const THREADS_QUERY = `query($owner: String!, $repo: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      reviewThreads(first: 100, after: $cursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          id
          isResolved
          path
          line
          comments(first: 1) {
            totalCount
            nodes {
              databaseId: fullDatabaseId
              author { login }
              body
              updatedAt
              pullRequestReview { databaseId: fullDatabaseId body }
            }
          }
        }
      }
    }
  }
}`;

const RESOLVE_MUTATION = `mutation($id: ID!) {
  resolveReviewThread(input: { threadId: $id }) {
    thread { isResolved }
  }
}`;

const MINIMIZE_MUTATION = `mutation($id: ID!) {
  minimizeComment(input: { subjectId: $id, classifier: OUTDATED }) {
    clientMutationId
  }
}`;

function hasLabel(pr, name) {
  return (pr.labels || []).some(label => label.name === name);
}

function isCurrentPR(pr, sha) {
  return pr.state === 'open' && pr.head.sha === sha && !hasLabel(pr, OPT_OUT);
}

function isInGatePR(pr, sha) {
  return isCurrentPR(pr, sha) && !pr.draft && hasLabel(pr, IN_PROGRESS) && !hasLabel(pr, READY);
}

function isBotReview(review) {
  return review?.user?.login === BOT_LOGIN && Boolean(review.body?.includes(MARKER));
}

function defuseBotCommands(text) {
  return (text || '').replace(/@(?=torchxpubot\b)/gi, '@ ');
}

function neutralize(text, limit) {
  if (typeof text !== 'string') return '';
  let out = text
    .replace(/\r\n?/g, '\n')
    .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, '')
    .trim();
  // Defuse @mentions and #123 cross-references so untrusted PR prose cannot
  // notify maintainers or link unrelated issues.
  out = out.replace(/(?<![\w/])([A-Za-z0-9._-]{1,64}\/[A-Za-z0-9._-]{1,64})#(\d+)/g, '$1# $2');
  out = out.replace(/(?<![0-9A-Za-z])@([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/g, '@ $1');
  out = out.replace(/(?<![0-9A-Za-z])#(\d+)/g, '# $1');
  out = defuseBotCommands(out);
  if (out.length > limit) out = `${out.slice(0, Math.max(0, limit - 16)).trimEnd()} ... [TRUNCATED]`;
  return out;
}

// Diff lines GitHub accepts for inline review comments: HEAD (`RIGHT`) covers
// additions and hunk context; deleted files (`LEFT`) cover removed lines.
function changedLines(patch) {
  const lines = { LEFT: new Set(), RIGHT: new Set() };
  let left, right;
  for (const line of (patch || '').split('\n')) {
    const hunk = /^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(line);
    if (hunk) {
      left = Number(hunk[1]);
      right = Number(hunk[2]);
    } else if (left !== undefined) {
      if (line.startsWith('-')) lines.LEFT.add(left++);
      else if (line.startsWith('+')) lines.RIGHT.add(right++);
      else if (line.startsWith(' ')) { lines.RIGHT.add(right); left++; right++; }
    }
  }
  return lines;
}

// Format PR file patches with explicit 1-based line numbers so Stage B anchors
// findings directly from the diff without counting hunk offsets by hand.
function formatDiffForStageB(files) {
  const diffParts = [];
  const fileNames = [];
  for (const file of files || []) {
    if (!file?.filename) continue;
    fileNames.push(file.filename);
    const removed = file.status === 'removed';
    diffParts.push(`=== ${file.filename} (${file.status || 'modified'}) ===`);
    if (!file.patch) {
      diffParts.push('(no text diff)');
      continue;
    }
    let left, right;
    for (const line of file.patch.split('\n')) {
      const hunk = /^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(line);
      if (hunk) {
        left = Number(hunk[1]);
        right = Number(hunk[2]);
        diffParts.push(line);
      } else if (left !== undefined) {
        if (line.startsWith('-')) {
          diffParts.push(removed ? `[deleted line ${left}] ${line}` : `[-] ${line}`);
          left++;
        } else if (line.startsWith('+')) {
          diffParts.push(`[line ${right}] ${line}`);
          right++;
        } else if (line.startsWith(' ')) {
          diffParts.push(`[line ${right}] ${line}`);
          left++;
          right++;
        } else {
          diffParts.push(line);
        }
      }
    }
  }
  return { diff: diffParts.join('\n') + '\n', filesList: fileNames.join('\n') + (fileNames.length ? '\n' : '') };
}

function sanitizeVerdict(raw, files, stepOutcome = 'success', stageA) {
  const invalid = (status = 'schema_invalid') => ({
    status, verdict: null, summary: '', findings: [], previous_findings: [], findings_dropped: 0,
  });
  if (stepOutcome !== 'success') return invalid('model_error');
  if (typeof stageA !== 'string') return invalid();
  const lines = stageA.replace(/[\r\n]+$/, '').split(/\r?\n/);
  const recommendation = /^BOT_VERDICT: (approve|request_changes|needs_discussion)$/.exec(lines.pop());
  if (!recommendation || lines.some(line => /^\s*BOT_VERDICT\s*:/i.test(line))) return invalid();
  let obj = raw;
  if (typeof raw === 'string') {
    try { obj = JSON.parse(raw); } catch { return invalid(); }
  }
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return invalid();
  const { verdict, findings: rawFindings, previous_findings: rawPrevious = [] } = obj;
  const summary = neutralize(obj.summary, MAX_SUMMARY);
  if (!VERDICTS.has(verdict) || !summary || !Array.isArray(rawFindings) || !Array.isArray(rawPrevious)) return invalid();
  if (recommendation[1] === 'request_changes' && verdict !== 'changes_requested') return invalid();

  const resolutions = new Set(['fixed', 'still_present', 'accepted_explanation', 'downgraded', 'unverified']);
  const previous = new Map();
  for (const item of rawPrevious) {
    const { thread_id, resolution } = item || {};
    const reason = neutralize(item?.reason, MAX_MESSAGE);
    // Opaque identifiers must still match live bot threads at publication.
    if (typeof thread_id !== 'string' || !/^[A-Za-z0-9_=-]+$/.test(thread_id) || previous.has(thread_id) ||
        !resolutions.has(resolution) || !reason) return invalid();
    previous.set(thread_id, { thread_id, resolution, reason });
  }

  const diffByPath = new Map();
  for (const file of files || []) {
    if (!file?.filename || !file.patch) continue;
    const removed = file.status === 'removed';
    const parsed = changedLines(file.patch);
    diffByPath.set(file.filename, { removed, lines: removed ? parsed.LEFT : parsed.RIGHT });
  }

  if (rawFindings.some(item => !SEVERITIES.has(item?.severity))) return invalid();
  const ordered = [...rawFindings].sort((a, b) => SEVERITY_RANK[a.severity] - SEVERITY_RANK[b.severity]);
  const seen = new Set();
  const findings = [];
  let anchored = 0;
  for (const item of ordered) {
    const { path, line, severity, previous_thread_id } = item;
    const message = neutralize(item.message, MAX_MESSAGE);
    if (!message) return invalid();
    const entry = { severity, message };
    if (previous_thread_id !== undefined) {
      if (severity !== 'major' || previous.get(previous_thread_id)?.resolution !== 'still_present') return invalid();
      entry.previous_thread_id = previous_thread_id;
    }
    const diff = typeof path === 'string' && path.length <= MAX_PATH && diffByPath.get(path);
    const valid = diff && Number.isSafeInteger(line) && line > 0 && diff.lines.has(line);
    const key = JSON.stringify([valid ? path : null, valid ? line : null, message, previous_thread_id]);
    if (seen.has(key)) continue;
    seen.add(key);
    if (valid) {
      entry.path = path;
      entry.line = line;
      if (diff.removed) entry.removed = true;
      if (++anchored > MAX_FINDINGS) entry.body_only = true;
    } else {
      entry.unanchored = true;
    }
    findings.push(entry);
  }
  const previous_findings = [...previous.values()];
  const blocking = findings.some(f => f.severity === 'major');
  if ((!blocking && verdict === 'changes_requested') || previous_findings.some(p =>
      p.resolution === 'still_present' && !findings.some(f => f.previous_thread_id === p.thread_id))) {
    return invalid();
  }
  return {
    status: 'succeeded', verdict: blocking ? 'changes_requested' : verdict,
    summary, findings, previous_findings, findings_dropped: 0,
  };
}

function mergeExecutions(stageAPath, stageBPath) {
  const readLastResult = (p) => {
    if (!p || !fs.existsSync(p)) return null;
    const data = JSON.parse(fs.readFileSync(p, 'utf8'));
    return Array.isArray(data) ? data.filter(e => e && e.type === 'result').pop() || null : null;
  };
  const a = readLastResult(stageAPath);
  const b = readLastResult(stageBPath);
  if (!a && !b) return [];
  const primary = a || b;
  const usage = {};
  for (const entry of [a, b]) {
    for (const [model, u] of Object.entries(entry?.modelUsage || {})) {
      const cur = usage[model] || {
        inputTokens: 0, outputTokens: 0, cacheReadInputTokens: 0, cacheCreationInputTokens: 0,
      };
      cur.inputTokens += u.inputTokens || 0;
      cur.outputTokens += u.outputTokens || 0;
      cur.cacheReadInputTokens += u.cacheReadInputTokens || 0;
      cur.cacheCreationInputTokens += u.cacheCreationInputTokens || 0;
      usage[model] = cur;
    }
  }
  const isError = Boolean(a?.is_error || b?.is_error || !a || !b);
  const subtype = !a || a.is_error || a.subtype !== 'success'
    ? (a?.subtype || 'error')
    : (b?.subtype || 'error');
  return [{
    type: 'result',
    subtype,
    is_error: isError,
    result: primary.result || '',
    total_cost_usd: (a?.total_cost_usd || 0) + (b?.total_cost_usd || 0),
    modelUsage: usage,
  }];
}

function inlineFinding(f) {
  return f.severity === 'major' && !f.unanchored && !f.body_only && !f.discussion;
}

function contained(text) {
  return (text || '').replace(/`{3,}|~{3,}/g, m => [...m].map(c => '\\' + c).join('')).split('\n');
}

function marked(mark, lines) {
  if (/^(?: {4}|\s*(?:#|[-*+>|]|\d+[.)]|\\[`~]))/.test(lines[0] || '')) {
    return [mark, '', ...lines];
  }
  return [`${mark} ${lines[0] || ''}`, ...lines.slice(1)];
}

function count(n, noun) {
  return `${n} ${noun}${n === 1 ? '' : 's'}`;
}

function permalink(owner, repo, sha, finding) {
  if (finding.removed) {
    const digest = crypto.createHash('sha256').update(finding.path).digest('hex');
    return `https://github.com/${owner}/${repo}/pull/${finding.prNumber}/files#diff-${digest}L${finding.line}`;
  }
  const encoded = finding.path.split('/').map(encodeURIComponent).join('/');
  return `https://github.com/${owner}/${repo}/blob/${sha}/${encoded}#L${finding.line}`;
}

function findingBlocks(owner, repo, sha, prNumber, findings, mark = '') {
  const lines = [];
  for (let i = 0; i < findings.length; i++) {
    const f = findings[i];
    if (i) lines.push('---', '');
    let msgLines = contained(f.message);
    if (mark) msgLines = marked(mark, msgLines);
    if (!f.unanchored) lines.push(permalink(owner, repo, sha, { ...f, prNumber }), '');
    lines.push(...msgLines, '');
    if (f.discussion) lines.push(`Previous discussion: ${f.discussion}`, '');
  }
  return lines;
}

function composeReviewBody({
  owner, repo, pull_number, sha, verdict, summary, findings,
  inline, header = '', jobUrl = '', inGate = true, author = '', findingsDropped = 0,
}) {
  const blocking = findings.filter(f => f.severity === 'major');
  const inBody = blocking.filter(f => !inline || !inlineFinding(f));
  const folded = findings.filter(f => f.severity !== 'major');
  const nInline = blocking.length - inBody.length;

  let keepBody = inBody.length;
  let keepFolded = folded.length;
  while (true) {
    const lines = [MARKER];
    if (header) lines.push(header.trimEnd(), '');
    const gateNote = !inGate
      ? ' This PR is not `in progress` in the bot review gate, so labels are unchanged.'
      : verdict === 'ready_for_human_review'
      ? ' Promotion to `ready for review` requires verification; reviewers check CI.'
      : '';
    lines.push(`**Automated review** of ${sha.slice(0, 12)}: ${VERDICT_LINE[verdict]}.${gateNote}`, '');
    lines.push(...contained(summary), '');
    if (nInline) {
      lines.push(`${BLOCKING_MARK} ${count(nInline, 'blocking finding')} ${nInline === 1 ? 'is' : 'are'} attached to the code below.`, '');
    }
    lines.push(...findingBlocks(owner, repo, sha, pull_number, inBody.slice(0, keepBody), BLOCKING_MARK));
    if (keepFolded) {
      lines.push('<details>', `<summary>${FOLDED_MARK} ${count(keepFolded, 'non-blocking finding')}</summary>`, '');
      lines.push(...findingBlocks(owner, repo, sha, pull_number, folded.slice(0, keepFolded)));
      lines.push('</details>', '');
    }
    const omitted = (inBody.length - keepBody) + (folded.length - keepFolded);
    if (omitted) lines.push(`${count(omitted, 'more finding')} omitted due to GitHub body size limit.`, '');
    if (findingsDropped > 0) {
      lines.push(`${count(findingsDropped, 'finding')} omitted during validation; see the review job.`, '');
    }
    if (verdict === 'changes_requested') {
      const mention = author ? `@${author}, address` : 'Please address';
      lines.push(`${mention} the requested changes and push; the review re-runs while the PR is \`in progress\`.`, '');
    }
    const safeBody = defuseBotCommands(lines.join('\n').trimEnd());
    const pushBack = nInline || blocking.some(f => f.discussion) ? `${PUSH_BACK} ` : '';
    const jobLink = jobUrl ? ` [\`review\` job](${jobUrl}).` : '';
    const full = `${safeBody}\n\n<sub>${pushBack}This review is AI-generated.${jobLink}</sub>`;
    if (full.length <= MAX_BODY || keepBody + keepFolded === 0) return full;
    if (keepFolded) keepFolded--;
    else keepBody--;
  }
}


function threadDigest(open) {
  return crypto.createHash('sha256').update(JSON.stringify(open)).digest('hex');
}

async function fetchBotThreads(github, core, { owner, repo, pull_number }) {
  if (typeof github.graphql !== 'function') return null;
  const threads = [];
  let cursor = null;
  try {
    while (true) {
      const data = await github.graphql(THREADS_QUERY, { owner, repo, number: pull_number, cursor });
      const conn = data?.repository?.pullRequest?.reviewThreads;
      if (!Array.isArray(conn?.nodes) || typeof conn.pageInfo?.hasNextPage !== 'boolean') return null;
      for (const node of conn.nodes) {
        const first = node?.comments?.nodes?.[0];
        if (!first) return null;
        if (first.author?.login !== BOT_LOGIN) continue;
        const review = first.pullRequestReview;
        if (!review?.body?.includes(MARKER)) continue;
        if (!node.id || typeof node.isResolved !== 'boolean' || !first.databaseId || !review.databaseId ||
            !Number.isInteger(node.comments.totalCount) || node.comments.totalCount < 1) return null;
        threads.push({
          id: node.id,
          isResolved: node.isResolved,
          commentCount: node.comments.totalCount,
          rootCommentId: Number(first.databaseId),
          body: first.body || '',
          path: node.path, line: node.line, updatedAt: first.updatedAt,
          reviewId: Number(review.databaseId),
        });
      }
      if (!conn.pageInfo.hasNextPage) return threads;
      if (!conn.pageInfo.endCursor || cursor === conn.pageInfo.endCursor) return null;
      cursor = conn.pageInfo.endCursor;
    }
  } catch (error) {
    core.warning(`Could not read review threads (${error.message})`);
    return null;
  }
}

async function withdrawBotChangeRequests(github, core, {
  owner, repo, pull_number, sha, olderThan, reason, requireOptOut = false,
}) {
  const target = { owner, repo, pull_number };
  const { pulls } = github.rest;
  const scopeMatches = r => isBotReview(r) && r.state === 'CHANGES_REQUESTED' &&
    (olderThan == null || r.id < olderThan);
  const stillRelevant = async () => {
    const live = (await pulls.get(target)).data;
    if (sha && live.head.sha !== sha) return false;
    if (sha && !requireOptOut && !isCurrentPR(live, sha)) return false;
    if (requireOptOut && !hasLabel(live, OPT_OUT)) return false;
    return true;
  };

  if (!(await stillRelevant())) return { withdrawn: 0, stale: true };
  const standing = (await github.paginate(pulls.listReviews, { ...target, per_page: 100 }))
    .filter(scopeMatches);
  if (!standing.length) return { withdrawn: 0, stale: false };
  let withdrawn = 0;
  for (const r of standing) {
    if (!await stillRelevant()) return { withdrawn, stale: true };
    try {
      await pulls.dismissReview({ ...target, review_id: r.id, message: reason });
      withdrawn++;
    } catch (error) {
      core.warning(`Could not dismiss bot review ${r.id} (${error.status || error.message})`);
    }
  }

  // Verify withdrawal against live reviews before allowing promotion.
  const remaining = (await github.paginate(pulls.listReviews, { ...target, per_page: 100 }))
    .filter(scopeMatches);
  if (remaining.length) {
    if (!(await stillRelevant())) return { withdrawn, stale: true };
    const ids = remaining.map(r => r.id).join(', ');
    throw new Error(`Could not confirm withdrawal of automated change request(s): ${ids}`);
  }
  return { withdrawn, stale: false };
}

async function resolveThreads(github, core, target, pending, current) {
  let resolved = 0;
  for (const { id } of pending) {
    if (!await current()) return { resolved, stale: true };
    try {
      const result = await github.graphql(RESOLVE_MUTATION, { id });
      if (result?.resolveReviewThread?.thread?.isResolved) resolved++;
    } catch (error) {
      core.warning(`Could not resolve bot thread ${id} (${error.message})`);
    }
  }
  const threads = await fetchBotThreads(github, core, target);
  if (!await current()) return { resolved, stale: true };
  if (!threads) throw new Error('Could not verify bot review threads');
  const confirmed = new Set(threads.filter(t => t.isResolved).map(t => t.id));
  const missing = pending.filter(t => !confirmed.has(t.id));
  if (missing.length) throw new Error(`Could not confirm resolution of bot threads: ${missing.map(t => t.id).join(', ')}`);
  return { resolved: pending.length, stale: false, threads };
}

async function resolveOptedOutBotThreads(github, core, { owner, repo, pull_number }) {
  const target = { owner, repo, pull_number };
  const optedOut = async () => hasLabel((await github.rest.pulls.get(target)).data, OPT_OUT);
  if (!await optedOut()) return { resolved: 0, stale: true };
  const before = await fetchBotThreads(github, core, target);
  if (!before) throw new Error('Could not read bot review threads for opt-out');
  const { resolved, stale, threads } = await resolveThreads(github, core, target, before.filter(t => !t.isResolved), optedOut);
  if (stale) return { resolved, stale };
  const remaining = threads.filter(t => !t.isResolved);
  if (remaining.length) throw new Error(`Unresolved bot threads after opt-out: ${remaining.map(t => t.id).join(', ')}`);
  const discussions = before.filter(t => !t.isResolved && t.commentCount > 1).map(t => t.rootCommentId);
  return { resolved, stale, discussions };
}

async function foldAndMinimizeReviews(github, core, target, reviews, reason = 'a newer one replaces it') {
  for (const old of reviews) {
    const body = old.body || '';
    const alreadyFolded = body.startsWith(`${PREFIX}${FOLDED_PREFIX}`);
    if (body.startsWith(PREFIX) && !alreadyFolded) {
      const rest = body.slice(PREFIX.length).replace(/^\n+/, '');
      const sha12 = String(old.commit_id || '').slice(0, 12);
      const summary = sha12
        ? `${FOLDED_PREFIX} of ${sha12}; ${reason}</summary>`
        : `${FOLDED_PREFIX}; ${reason}</summary>`;
      try {
        await github.rest.pulls.updateReview({
          ...target, review_id: old.id,
          body: defuseBotCommands(`${PREFIX}${summary}\n\n${rest}\n\n</details>`),
        });
      } catch (error) {
        core.warning(`Could not fold review ${old.id} (${error.status || error.message})`);
      }
    }
    if (!alreadyFolded && old.node_id && typeof github.graphql === 'function') {
      try {
        await github.graphql(MINIMIZE_MUTATION, { id: old.node_id });
      } catch (error) {
        core.warning(`Could not minimize review ${old.id} (${error.message})`);
      }
    }
  }
}

async function postReview(github, core, {
  owner, repo, pull_number, sha, pr, verdict, summary, findings = [],
  header = '', jobUrl = '', findingsDropped = 0, previous_findings = [], expectedDigest,
}) {
  const target = { owner, repo, pull_number };
  const { pulls } = github.rest;
  const issueComment = async (body, status = 'comment') => {
    await github.rest.issues.createComment({ owner, repo, issue_number: pull_number, body });
    return { status };
  };

  if (!VERDICTS.has(verdict) || !summary || !sha) {
    const link = jobUrl ? ` ([review job](${jobUrl}))` : '';
    return issueComment(
      `${header}**Bot review: did not finish.** No valid structured verdict was produced, so it does not count as a review. Comment \`@torchxpubot review\` to re-run it.${link}`, 'incomplete'
    );
  }
  if (!isCurrentPR(pr, sha)) {
    const link = jobUrl ? ` ([review job](${jobUrl}))` : '';
    return issueComment(
      `${header}**Bot review of ${sha.slice(0, 7)}:** The PR changed or opted out before publication. No review threads were created.${link}`,
      'stale'
    );
  }

  const clean = verdict === 'ready_for_human_review';
  const inGate = isInGatePR(pr, sha);
  const wantRequest = verdict === 'changes_requested' && inGate;
  const author = pr.user?.login || '';

  const current = async () => {
    const live = (await pulls.get(target)).data;
    return inGate ? isInGatePR(live, sha) : isCurrentPR(live, sha);
  };
  const decisions = new Map(previous_findings.map(d => [d.thread_id, d]));
  const before = await fetchBotThreads(github, core, target);
  const open = new Map((before || []).filter(t => !t.isResolved).map(t => [t.id, t]));
  const annotated = findings.map(f => {
    const thread = open.get(f.previous_thread_id);
    if (!thread) return f;
    return { ...f, discussion: `https://github.com/${owner}/${repo}/pull/${pull_number}#discussion_r${thread.rootCommentId}` };
  });
  const settled = t => ['fixed', 'accepted_explanation', 'downgraded'].includes(decisions.get(t.id)?.resolution) &&
    !findings.some(f => f.previous_thread_id === t.id && f.severity === 'major');
  const incomplete = () => issueComment(
    `${header}**Bot review: incomplete.** Could not confirm that all previous blocking findings are settled.`, 'incomplete');
  if (expectedDigest !== undefined && (!before || threadDigest([...open.values()]) !== expectedDigest ||
      [...decisions.keys()].some(id => !open.has(id)))) return incomplete();
  if (clean && (!before || findings.some(f => f.severity === 'major') ||
      [...open.values()].some(t => !settled(t)))) {
    return incomplete();
  }

  // An objection from anyone other than the PR author needs human resolution.
  const candidates = [...open.values()].filter(t => decisions.has(t.id));
  const replies = new Map();
  if (candidates.some(t => t.commentCount > 1)) {
    try {
      const discussion = await github.paginate(pulls.listReviewComments, {
        ...target, per_page: 100, sort: 'created', direction: 'asc',
      });
      for (const c of discussion) {
        if (!c.in_reply_to_id) continue;
        if (!replies.has(c.in_reply_to_id)) replies.set(c.in_reply_to_id, []);
        replies.get(c.in_reply_to_id).push(c);
      }
    } catch (error) {
      core.warning(`Could not verify replies: ${error.message}`);
      if (clean) return incomplete();
    }
  }
  const canResolve = t => {
    const comments = replies.get(t.rootCommentId) || [];
    return settled(t) && comments.length === t.commentCount - 1 &&
      comments.every(c => c.user?.login === BOT_LOGIN || (author && c.user?.login === author));
  };
  if (clean && candidates.some(t => !canResolve(t))) return incomplete();

  const bodyFor = inline => composeReviewBody({
    owner, repo, pull_number, sha, verdict, summary, findings: annotated,
    inline, header, jobUrl, inGate, author, findingsDropped,
  });

  async function retract(posted, event, postedBody, expected) {
    const reviewId = posted.id;
    if (event === 'REQUEST_CHANGES') {
      try {
        await pulls.dismissReview({
          ...target, review_id: reviewId,
          message: 'Withdrawn: PR changed or opted out before automated review publication.',
        });
      } catch (error) {
        core.warning(`Could not dismiss stale review ${reviewId}: ${error.message}`);
      }
    }
    const threads = await fetchBotThreads(github, core, target);
    const own = threads?.filter(t => t.reviewId === reviewId);
    if (!own || own.length < expected) throw new Error(`Could not verify stale review threads for ${reviewId}`);
    const result = await resolveThreads(github, core, target, own.filter(t => !t.isResolved), () => true);
    if (result.threads.some(t => t.reviewId === reviewId && !t.isResolved)) {
      throw new Error(`Unresolved threads on stale review ${reviewId}`);
    }
    if (event === 'REQUEST_CHANGES') {
      const reviews = await github.paginate(pulls.listReviews, { ...target, per_page: 100 });
      if (reviews.some(r => r.id === reviewId && r.state === 'CHANGES_REQUESTED')) {
        throw new Error(`Could not retract stale change request ${reviewId}`);
      }
    }
    await foldAndMinimizeReviews(
      github, core, target,
      [{ id: reviewId, node_id: posted.node_id, commit_id: sha, body: postedBody }],
      'withdrawn: the PR changed while it was posted'
    );
    return { status: 'retracted', reviewId };
  }

  const base = { ...target, commit_id: sha, event: wantRequest ? 'REQUEST_CHANGES' : 'COMMENT' };
  const comments = annotated.filter(inlineFinding).map(f => ({
    path: f.path, line: f.line, side: f.removed ? 'LEFT' : 'RIGHT',
    body: defuseBotCommands(marked(BLOCKING_MARK, f.message.split('\n')).join('\n')),
  }));
  const fallbackBody = bodyFor(false);
  const attempts = [{ ...base, body: fallbackBody }];
  if (comments.length) attempts.unshift({ ...base, comments, body: bodyFor(true) });
  if (wantRequest) attempts.push({ ...base, event: 'COMMENT', body: fallbackBody });
  let posted, request, fallback;
  for (request of attempts) {
    if (!await current()) return { status: 'stale' };
    try {
      posted = (await pulls.createReview(request)).data;
      break;
    } catch (error) {
      if (error.status !== 422) throw error;
      core.warning(`GitHub rejected ${request.event} review; falling back`);
    }
  }
  if (!posted) {
    if (!await current()) return { status: 'stale' };
    fallback = await github.rest.issues.createComment({
      owner, repo, issue_number: pull_number, body: fallbackBody.replace(PREFIX, ''),
    });
  }
  async function stale() {
    if (posted) return retract(posted, request.event, request.body, request.comments?.length || 0);
    if (!fallback?.data?.id) return { status: 'stale' };
    await github.rest.issues.updateComment({
      owner, repo, comment_id: fallback.data.id,
      body: `${header}**Bot review of ${sha.slice(0, 7)} withdrawn:** The PR changed or opted out during publication.`,
    });
    return { status: 'retracted' };
  }
  if (!await current()) return stale();
  const outcome = posted ? { status: 'published', reviewId: posted.id, event: request.event } : { status: 'comment' };
  if (!before) return { status: 'incomplete' };

  // Never act on a discussion that changed during publication.
  const live = await fetchBotThreads(github, core, target);
  if (!live) return { status: 'incomplete' };
  const pending = [];
  for (const t of candidates) {
    const now = live.find(other => other.id === t.id);
    const comments = replies.get(t.rootCommentId) || [];
    if (!now || now.isResolved || now.rootCommentId !== t.rootCommentId || now.commentCount !== t.commentCount ||
        comments.length !== t.commentCount - 1) continue;
    const { resolution, reason } = decisions.get(t.id);
    const body = neutralize(reason, MAX_MESSAGE);
    if (body && resolution !== 'unverified' && author && comments.at(-1)?.user?.login === author) {
      if (!await current()) return stale();
      await pulls.createReplyForReviewComment({ ...target, comment_id: t.rootCommentId, body });
    }
    if (canResolve(t)) pending.push(t);
  }
  const verified = pending.length ? await resolveThreads(github, core, target, pending, current) : { threads: live };
  if (verified.stale || !await current()) return stale();
  const remaining = verified.threads.filter(t => !t.isResolved);
  if ([...open.keys()].some(id => !verified.threads.some(t => t.id === id))) return { status: 'incomplete' };
  if (clean) {
    if (remaining.length) return { status: 'incomplete' };
    const result = await withdrawBotChangeRequests(github, core, {
      ...target, sha, olderThan: posted?.id,
      reason: `Withdrawn: automated review of ${sha.slice(0, 12)} found no blocking issues.`,
    });
    if (result.stale || !await current()) return stale();
  }
  if (posted) {
    try {
      const reviews = await github.paginate(pulls.listReviews, { ...target, per_page: 100 });
      const superseded = reviews.filter(old => old.id < posted.id && isBotReview(old) &&
        !remaining.some(t => t.reviewId === old.id) &&
        (old.state !== 'CHANGES_REQUESTED' || request.event === 'REQUEST_CHANGES'));
      await foldAndMinimizeReviews(github, core, target, superseded);
    } catch (error) {
      core.warning(`Could not clean earlier bot reviews (${error.message})`);
    }
  }
  return outcome;
}

if (require.main === module) {
  const [cmd, ...args] = process.argv.slice(2);
  if (cmd === '--prep-diff') {
    const [filesJsonPath, diffOutPath, filesOutPath] = args;
    const files = JSON.parse(fs.readFileSync(filesJsonPath, 'utf8'));
    const { diff, filesList } = formatDiffForStageB(files);
    fs.writeFileSync(diffOutPath, diff);
    fs.writeFileSync(filesOutPath, filesList);
  } else if (cmd === '--sanitize') {
    const [filesJsonPath, rawPath, outPath, stepOutcome = 'success', stageAPath] = args;
    const files = fs.existsSync(filesJsonPath) ? JSON.parse(fs.readFileSync(filesJsonPath, 'utf8')) : [];
    const raw = rawPath && fs.existsSync(rawPath) ? fs.readFileSync(rawPath, 'utf8') : '';
    const stageA = stageAPath && fs.existsSync(stageAPath) ? fs.readFileSync(stageAPath, 'utf8') : '';
    const verdict = sanitizeVerdict(raw, files, stepOutcome, stageA);
    fs.writeFileSync(outPath, JSON.stringify(verdict, null, 2) + '\n');
  } else if (cmd === '--merge-exec') {
    const [stageAPath, stageBPath, outPath] = args;
    const merged = mergeExecutions(stageAPath, stageBPath);
    fs.writeFileSync(outPath, JSON.stringify(merged) + '\n');
  } else {
    console.error('Usage: bot_post_review.js --prep-diff|--sanitize|--merge-exec ...');
    process.exit(2);
  }
}

postReview.withdrawBotChangeRequests = withdrawBotChangeRequests;
postReview.sanitizeVerdict = sanitizeVerdict;
postReview.formatDiffForStageB = formatDiffForStageB;
postReview.mergeExecutions = mergeExecutions;
postReview.fetchBotThreads = fetchBotThreads;
postReview.threadDigest = threadDigest;
postReview.resolveOptedOutBotThreads = resolveOptedOutBotThreads;
postReview.composeReviewBody = composeReviewBody;
module.exports = postReview;
