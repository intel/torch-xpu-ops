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
const MAX_HEADLINE = 150;
const NEARBY = 3;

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
          diffSide
          comments(first: 1) {
            totalCount
            nodes {
              databaseId
              author { login }
              reactions { totalCount }
              pullRequestReview { databaseId body }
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

function sanitizeVerdict(raw, files, stepOutcome = 'success') {
  const invalid = (status) => ({ status, verdict: null, summary: '', findings: [], findings_dropped: 0 });
  if (stepOutcome !== 'success') return invalid('model_error');
  let obj = raw;
  if (typeof raw === 'string') {
    if (!raw.trim()) return invalid('schema_invalid');
    try { obj = JSON.parse(raw); } catch { return invalid('schema_invalid'); }
  }
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return invalid('schema_invalid');
  const { verdict, summary: rawSummary, findings: rawFindings } = obj;
  if (!VERDICTS.has(verdict) || typeof rawSummary !== 'string' || !Array.isArray(rawFindings)) {
    return invalid('schema_invalid');
  }
  const summary = neutralize(rawSummary, MAX_SUMMARY);
  if (!summary) return invalid('schema_invalid');

  const diffByPath = new Map();
  for (const file of files || []) {
    if (!file?.filename || !file.patch) continue;
    const removed = file.status === 'removed';
    const parsed = changedLines(file.patch);
    diffByPath.set(file.filename, { removed, lines: removed ? parsed.LEFT : parsed.RIGHT });
  }

  const ordered = [...rawFindings].sort((a, b) =>
    (SEVERITY_RANK[a?.severity] ?? 9) - (SEVERITY_RANK[b?.severity] ?? 9));
  const seen = new Set();
  const findings = [];
  let dropped = 0;
  for (const item of ordered) {
    if (!item || typeof item !== 'object') { dropped++; continue; }
    const path = typeof item.path === 'string' ? item.path.trim() : '';
    const line = item.line;
    const severity = item.severity;
    const message = neutralize(item.message, MAX_MESSAGE);
    const diff = path.length <= MAX_PATH ? diffByPath.get(path) : null;
    if (!diff || !Number.isInteger(line) || line < 1 || !diff.lines.has(line) ||
        !SEVERITIES.has(severity) || !message) {
      dropped++;
      continue;
    }
    const key = JSON.stringify([path, line, message]);
    if (seen.has(key)) continue;
    seen.add(key);
    if (findings.length >= MAX_FINDINGS) { dropped++; continue; }
    const entry = { path, line, severity, message };
    if (diff.removed) entry.removed = true;
    findings.push(entry);
  }
  // Fail closed: any surviving `major` finding forces `changes_requested`.
  const finalVerdict = findings.some(f => f.severity === 'major') ? 'changes_requested' : verdict;
  return { status: 'succeeded', verdict: finalVerdict, summary, findings, findings_dropped: dropped };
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

function blockingFindings(verdict, findings) {
  const major = findings.filter(f => f.severity === 'major');
  return verdict === 'changes_requested' && !major.length ? [...findings] : major;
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

function splitHeadline(message) {
  const trimmed = (message || '').trim();
  const nl = trimmed.indexOf('\n');
  const first = nl === -1 ? trimmed : trimmed.slice(0, nl);
  const after = nl === -1 ? '' : trimmed.slice(nl + 1);
  const match = /[.!?](?=\s+[A-Z]|\s*$)/.exec(first);
  const head = match ? first.slice(0, match.index + 1) : first;
  const restFirst = match ? first.slice(match.index + 1).trim() : '';
  const rest = [restFirst, after.trim()].filter(Boolean).join('\n');
  return [head, rest];
}

function summaryLine(head) {
  let text = head.trim();
  if (!/^\W*non-blocking\b|non-blocking\s*[:)\]]/i.test(text)) {
    text = `Non-blocking: ${text}`;
  }
  const cut = text.length > MAX_HEADLINE;
  if (cut) {
    let kept = text.slice(0, MAX_HEADLINE - 1);
    if (!/\s/.test(text[kept.length] || '')) kept = kept.replace(/(?<!\S)\S+$/, '') || kept;
    text = `${kept.trimEnd()}...`;
  }
  const escaped = text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
  return [escaped.replace(/`([^`\n]+)`/g, '<code>$1</code>'), cut];
}

function commentBody(finding, blocking) {
  let lines;
  if (blocking) {
    lines = marked(BLOCKING_MARK, finding.message.split('\n'));
  } else {
    const [head, rawRest] = splitHeadline(finding.message);
    const [summary, cut] = summaryLine(head);
    const rest = cut ? finding.message.trim() : rawRest;
    lines = rest
      ? ['<details>', `<summary>${FOLDED_MARK} ${summary}</summary>`, '', ...contained(rest), '', '</details>']
      : [`<p>${FOLDED_MARK} ${summary}</p>`];
  }
  return defuseBotCommands(lines.join('\n'));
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
    lines.push(permalink(owner, repo, sha, { ...f, prNumber }), '', ...msgLines, '');
    if (f.discussion) lines.push(`An earlier comment near this line has replies: ${f.discussion}`, '');
  }
  return lines;
}

// Link findings near an earlier replied bot inline comment (within +/-NEARBY lines)
// so follow-up reviews reference that thread in the body instead of duplicating it.
function noteDiscussions(findings, restComments, ourReviewIds) {
  const repliedIds = new Set();
  for (const c of restComments) {
    if (c.in_reply_to_id) repliedIds.add(c.in_reply_to_id);
  }
  const discussed = restComments.filter(c =>
    repliedIds.has(c.id) &&
    ourReviewIds.has(c.pull_request_review_id) &&
    Number.isInteger(c.line)
  );
  return findings.map(f => {
    const side = f.removed ? 'LEFT' : 'RIGHT';
    const near = discussed.find(c =>
      c.path === f.path &&
      (c.side || 'RIGHT') === side &&
      Math.abs(c.line - f.line) <= NEARBY
    );
    const url = near?.html_url || '';
    return url.startsWith('https://github.com/') ? { ...f, discussion: url } : f;
  });
}

function composeReviewBody({
  owner, repo, pull_number, sha, verdict, summary, findings,
  inline, inlineNonBlocking = true, header = '', jobUrl = '', inGate = true, author = '', findingsDropped = 0,
}) {
  const blocking = blockingFindings(verdict, findings);
  const blockingSet = new Set(blocking);
  const nonBlocking = findings.filter(f => !blockingSet.has(f));
  const inBody = inline ? blocking.filter(f => f.discussion) : blocking;
  const folded = inline ? nonBlocking.filter(f => f.discussion || !inlineNonBlocking) : nonBlocking;
  const nInline = inline ? blocking.length - inBody.length : 0;
  const nInlineFolded = inline ? nonBlocking.length - folded.length : 0;

  let keepBody = inBody.length;
  let keepFolded = folded.length;
  while (true) {
    const lines = [MARKER];
    if (header) lines.push(header.trimEnd(), '');
    const gateNote = !inGate
      ? ' This PR is not `in progress` in the bot review gate, so labels are unchanged.'
      : verdict === 'ready_for_human_review'
      ? ' The PR moves to `ready for review`; reviewers check CI.'
      : '';
    lines.push(`**Automated review** of ${sha.slice(0, 12)}: ${VERDICT_LINE[verdict]}.${gateNote}`, '');
    lines.push(...contained(summary), '');
    if (nInline) {
      lines.push(`${BLOCKING_MARK} ${count(nInline, 'blocking finding')} ${nInline === 1 ? 'is' : 'are'} attached to the code below.`, '');
    }
    if (nInlineFolded) {
      lines.push(`${FOLDED_MARK} ${count(nInlineFolded, 'non-blocking finding')} ${nInlineFolded === 1 ? 'is' : 'are'} attached to the code below, collapsed.`, '');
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
      lines.push(`${count(findingsDropped, 'finding')} could not be anchored to the diff; see the review job.`, '');
    }
    if (verdict === 'changes_requested') {
      const mention = author ? `@${author}, address` : 'Please address';
      lines.push(`${mention} the blocking findings and push; the review re-runs while the PR is \`in progress\`.`, '');
    }
    const safeBody = defuseBotCommands(lines.join('\n').trimEnd());
    const pushBack = verdict === 'changes_requested' ? `${PUSH_BACK} ` : '';
    const jobLink = jobUrl ? ` [\`review\` job](${jobUrl}).` : '';
    const full = `${safeBody}\n\n<sub>${pushBack}This review is AI-generated. Each new automated review replaces the previous one.${jobLink}</sub>`;
    if (full.length <= MAX_BODY || keepBody + keepFolded === 0) return full;
    if (keepFolded) keepFolded--;
    else keepBody--;
  }
}

async function fetchBotThreads(github, core, { owner, repo, pull_number }) {
  if (typeof github.graphql !== 'function') return null;
  const threads = [];
  let cursor = null;
  try {
    while (true) {
      const data = await github.graphql(THREADS_QUERY, { owner, repo, number: pull_number, cursor });
      const conn = data?.repository?.pullRequest?.reviewThreads;
      if (!conn) return null;
      for (const node of conn.nodes || []) {
        const first = node?.comments?.nodes?.[0];
        if (!first || first.author?.login !== BOT_LOGIN) continue;
        const review = first.pullRequestReview;
        if (!review?.body?.includes(MARKER)) continue;
        threads.push({
          id: node.id,
          isResolved: Boolean(node.isResolved),
          commentCount: node.comments.totalCount,
          rootCommentId: first.databaseId,
          reactionCount: first.reactions?.totalCount || 0,
          reviewId: review.databaseId,
        });
      }
      if (!conn.pageInfo?.hasNextPage) return threads;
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
    if (requireOptOut && !hasLabel(live, OPT_OUT)) return false;
    return true;
  };

  if (!(await stillRelevant())) return { withdrawn: 0, stale: true };
  const standing = (await github.paginate(pulls.listReviews, { ...target, per_page: 100 }))
    .filter(scopeMatches);
  if (!standing.length) return { withdrawn: 0, stale: false };
  // Re-check before mutating so a concurrent push or label change wins.
  if (!(await stillRelevant())) return { withdrawn: 0, stale: true };

  let withdrawn = 0;
  for (const r of standing) {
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

async function cleanSupersededThreads(github, core, { owner, repo, pull_number, reviewIds }) {
  if (!reviewIds.size) return;
  const target = { owner, repo, pull_number };
  const { pulls } = github.rest;
  // Recheck both GraphQL thread state and REST comments right before cleanup.
  // Skip all deletion and resolution if discussion state cannot be verified.
  const threads = await fetchBotThreads(github, core, target);
  if (!threads) return;
  let restComments;
  try {
    restComments = await github.paginate(pulls.listReviewComments, { ...target, per_page: 100 });
  } catch (error) {
    core.warning(`Could not verify PR review comments (${error.status || error.message}); skipping cleanup`);
    return;
  }
  const byId = new Map();
  const repliedIds = new Set();
  for (const c of restComments) {
    byId.set(c.id, c);
    if (c.in_reply_to_id) repliedIds.add(c.in_reply_to_id);
  }

  for (const thread of threads) {
    if (!reviewIds.has(thread.reviewId)) continue;
    const restRoot = byId.get(thread.rootCommentId);
    if (restRoot && restRoot.user?.login !== BOT_LOGIN) continue;
    const hasReply = thread.commentCount !== 1 || repliedIds.has(thread.rootCommentId);
    const hasReaction = thread.reactionCount > 0 || (restRoot?.reactions?.total_count || 0) > 0;
    if (!hasReply && !hasReaction) {
      if (!restRoot) continue;
      try {
        await pulls.deleteReviewComment({ owner, repo, comment_id: thread.rootCommentId });
      } catch (error) {
        if (error.status !== 404) {
          core.warning(`Could not delete superseded bot comment ${thread.rootCommentId} (${error.status || error.message})`);
        }
      }
      continue;
    }
    if (!thread.isResolved) {
      try {
        await github.graphql(RESOLVE_MUTATION, { id: thread.id });
      } catch (error) {
        core.warning(`Could not resolve superseded bot thread ${thread.id} (${error.message})`);
      }
    }
  }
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
  header = '', jobUrl = '', findingsDropped = 0,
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
      `${header}**Bot review: did not finish.** No valid structured verdict was produced, so it does not count as a review. Comment \`@torchxpubot review\` to re-run it.${link}`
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

  // Attach links to nearby replied bot threads (within +/-3 lines) so we do
  // not stack a duplicate inline comment on an active discussion.
  let annotated = findings;
  if (findings.length) {
    try {
      const [earlierReviews, existingComments] = await Promise.all([
        github.paginate(pulls.listReviews, { ...target, per_page: 100 }),
        github.paginate(pulls.listReviewComments, { ...target, per_page: 100 }),
      ]);
      const ourReviewIds = new Set(earlierReviews.filter(isBotReview).map(r => r.id));
      annotated = noteDiscussions(findings, existingComments, ourReviewIds);
    } catch (error) {
      core.warning(`Could not read earlier discussion threads (${error.status || error.message})`);
    }
  }

  const blocking = blockingFindings(verdict, annotated);
  const blockingSet = new Set(blocking);
  const toInline = (fs) => fs
    .filter(f => !f.discussion)
    .map(f => ({
      path: f.path,
      line: f.line,
      side: f.removed ? 'LEFT' : 'RIGHT',
      body: commentBody(f, blockingSet.has(f)),
    }));
  const bodyFor = (inline, inlineNonBlocking = true) => composeReviewBody({
    owner, repo, pull_number, sha, verdict, summary, findings: annotated,
    inline, inlineNonBlocking, header, jobUrl, inGate, author, findingsDropped,
  });

  async function retract(posted, event, postedBody) {
    const reviewId = posted.data.id;
    let dismissError = null;
    if (event === 'REQUEST_CHANGES') {
      try {
        await pulls.dismissReview({
          ...target, review_id: reviewId,
          message: 'Withdrawn: PR changed or opted out before automated review publication.',
        });
      } catch (error) {
        dismissError = error;
      }
    }
    await cleanSupersededThreads(github, core, { ...target, reviewIds: new Set([reviewId]) });
    await foldAndMinimizeReviews(
      github, core, target,
      [{ id: reviewId, node_id: posted.data.node_id, commit_id: sha, body: postedBody }],
      'withdrawn: the PR changed while it was posted'
    );
    if (dismissError) {
      throw new Error(`Could not retract stale change request ${reviewId}: ${dismissError.message}`);
    }
    return { status: 'retracted', reviewId };
  }

  async function publish(request) {
    const liveBefore = (await pulls.get(target)).data;
    if (!isCurrentPR(liveBefore, sha) || (request.event === 'REQUEST_CHANGES' && !isInGatePR(liveBefore, sha))) {
      const link = jobUrl ? ` ([review job](${jobUrl}))` : '';
      return issueComment(
        `${header}**Bot review of ${sha.slice(0, 7)}:** The PR changed or opted out before publication. No review threads were created.${link}`,
        'stale'
      );
    }

    const posted = await pulls.createReview(request);
    const liveAfter = (await pulls.get(target)).data;
    if (!isCurrentPR(liveAfter, sha) || (request.event === 'REQUEST_CHANGES' && !isInGatePR(liveAfter, sha))) {
      return retract(posted, request.event, request.body);
    }

    // On a clean review, dismiss and verify withdrawal of earlier bot change
    // requests BEFORE hiding earlier reviews or allowing promotion.
    if (clean) {
      const result = await withdrawBotChangeRequests(github, core, {
        ...target, sha, olderThan: posted.data.id,
        reason: `Withdrawn: automated review of ${sha.slice(0, 12)} found no blocking issues.`,
      });
      if (result.stale) return { status: 'stale', reviewId: posted.data.id };
    }

    // Folding, thread cleanup, and minimizing are best effort after replacement.
    try {
      const reviews = await github.paginate(pulls.listReviews, { ...target, per_page: 100 });
      const superseded = reviews.filter(old =>
        old.id < posted.data.id && isBotReview(old) &&
        (old.state !== 'CHANGES_REQUESTED' || request.event === 'REQUEST_CHANGES')
      );
      await cleanSupersededThreads(github, core, {
        ...target, reviewIds: new Set(superseded.map(r => r.id)),
      });
      await foldAndMinimizeReviews(github, core, target, superseded);
    } catch (error) {
      core.warning(`Could not clean earlier bot reviews (${error.status || error.message})`);
    }
    return { status: 'published', reviewId: posted.data.id, event: request.event };
  }

  const base = { ...target, commit_id: sha, event: wantRequest ? 'REQUEST_CHANGES' : 'COMMENT' };
  const allInline = toInline(annotated);
  const blockingInline = toInline(blocking);
  const attempts = [];
  if (allInline.length) attempts.push([allInline, true]);
  if (blockingInline.length && blockingInline.length < allInline.length) attempts.push([blockingInline, false]);

  for (const [comments, withNonBlocking] of attempts) {
    try {
      return await publish({ ...base, body: bodyFor(true, withNonBlocking), comments });
    } catch (error) {
      if (error.status !== 422) throw error;
      core.warning(`GitHub rejected ${comments.length} inline comments; retrying with fewer or no anchors`);
    }
  }

  const fallbackBody = bodyFor(false);
  for (const event of wantRequest ? ['REQUEST_CHANGES', 'COMMENT'] : ['COMMENT']) {
    try {
      return await publish({ ...base, event, body: fallbackBody });
    } catch (error) {
      if (error.status !== 422) throw error;
      core.warning(`GitHub rejected ${event} review; falling back`);
    }
  }

  const res = await issueComment(fallbackBody.replace(PREFIX, ''));
  if (clean) {
    const result = await withdrawBotChangeRequests(github, core, {
      ...target, sha,
      reason: `Withdrawn: automated review of ${sha.slice(0, 12)} found no blocking issues.`,
    });
    if (result.stale) return { status: 'stale' };
  }
  return res;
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
    const [filesJsonPath, rawPath, outPath, stepOutcome = 'success'] = args;
    const files = fs.existsSync(filesJsonPath) ? JSON.parse(fs.readFileSync(filesJsonPath, 'utf8')) : [];
    const raw = rawPath && fs.existsSync(rawPath) ? fs.readFileSync(rawPath, 'utf8') : '';
    const verdict = sanitizeVerdict(raw, files, stepOutcome);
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
postReview.noteDiscussions = noteDiscussions;
postReview.commentBody = commentBody;
postReview.composeReviewBody = composeReviewBody;
module.exports = postReview;
