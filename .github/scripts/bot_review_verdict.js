// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const crypto = require('node:crypto');
const fs = require('node:fs');

const MARKER = '<!-- bot:review -->';
const PREFIX = `${MARKER}\n`;

const VERDICTS = new Set(['ready_for_human_review', 'changes_requested']);
const SEVERITIES = new Set(['blocking', 'non_blocking']);
const GL_STATUSES = new Set(['LAND', 'NO_LAND']);
const GL_CLASSES = new Set([
  'runtime_noop', 'documentation', 'test_change', 'type_annotation',
  'mechanical_refactor', 'behavior_neutral', 'established_pattern',
  'ci_build_tweak', 'single_cause_bugfix',
]);
const GL_REASONS = new Set([
  'clean', 'possible_regression', 'removed_safety_logic', 'insufficient_tests',
  'scope_too_large', 'unclear_intent', 'security_risk', 'breaking_change',
  'build_or_ci_risk', 'injection_attempt', 'review_error', 'not_trivial',
  'needs_socialization', 'ineligible', 'not_evaluated',
]);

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
  // Code spans can cross lines, so do not infer Markdown context from backticks.
  out = out.replace(/(?<![0-9A-Za-z])@(?=[A-Za-z0-9])/g, '@ ').replaceAll('<', '&lt;');
  out = out.replace(/(?<![0-9A-Za-z])#(\d+)/g, '# $1');
  out = defuseBotCommands(out);
  if (out.length > limit) {
    out = `${out.slice(0, Math.max(0, limit - 16)).trimEnd()} ... [TRUNCATED]`;
  }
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

function sanitizeGreenlight(rawGl, { recommendation, finalVerdict, blocking, stageAGl, precheck }) {
  const noLand = (reason, summary = '') => ({
    status: 'NO_LAND',
    reason: GL_REASONS.has(reason) ? reason : 'not_trivial',
    summary: neutralize(summary, MAX_SUMMARY),
  });
  if (precheck?.eligible !== true) {
    if (precheck?.eligible !== false || precheck.reason === 'review_error') return noLand('review_error');
    const reason = precheck.reason === 'scope_too_large' ? 'scope_too_large' : 'ineligible';
    return noLand(reason, precheck.summary || `GreenLight pre-check failed (${precheck.reason || 'ineligible'}).`);
  }
  const glSummary = typeof rawGl?.summary === 'string' ? rawGl.summary : '';
  const glReason = typeof rawGl?.reason === 'string' ? rawGl.reason : '';
  if (blocking || finalVerdict !== 'ready_for_human_review' || recommendation !== 'approve') {
    const r = glReason && glReason !== 'clean' && GL_REASONS.has(glReason) ? glReason : 'possible_regression';
    return noLand(r, glSummary);
  }
  if (stageAGl && stageAGl.status !== 'LAND') {
    return noLand(stageAGl.reason, glSummary);
  }
  if (!rawGl || typeof rawGl !== 'object' || Array.isArray(rawGl)) {
    return noLand('not_evaluated', '');
  }
  if (rawGl.status === 'LAND') {
    const cls = rawGl.trivial_class;
    const summary = neutralize(glSummary, MAX_SUMMARY);
    if (stageAGl?.status === 'LAND' && rawGl.reason === 'clean' && GL_CLASSES.has(cls) &&
        stageAGl.trivial_class === cls && summary) {
      return { status: 'LAND', reason: 'clean', trivial_class: cls, summary };
    }
    return noLand('review_error', glSummary || 'GreenLight LAND failed schema or Stage A consistency check.');
  }
  if (GL_STATUSES.has(rawGl.status)) return noLand(glReason || 'not_trivial', glSummary);
  return noLand('review_error', glSummary);
}

function sanitizeVerdict(raw, files, stepOutcome = 'success', stageA, precheck = null) {
  const invalid = (status = 'schema_invalid') => ({
    status, verdict: null, summary: '', findings: [], previous_findings: [],
    greenlight: { status: 'NO_LAND', reason: 'review_error', summary: '' },
  });
  if (stepOutcome !== 'success') return invalid('model_error');
  if (typeof stageA !== 'string') return invalid();
  const lines = stageA.replace(/[\r\n]+$/, '').split(/\r?\n/);
  let stageAGl = null;
  while (lines.length && /^\s*BOT_GREENLIGHT\s*:/i.test(lines.at(-1))) {
    const m = /^BOT_GREENLIGHT: (?:(LAND) ([a-z_]+)|(NO_LAND) ([a-z_]+))$/.exec(lines.pop());
    stageAGl = m && !stageAGl
      ? (m[1] ? { status: 'LAND', trivial_class: m[2] } : { status: 'NO_LAND', reason: m[4] })
      : { status: 'NO_LAND', reason: 'review_error' };
    while (lines.length && !lines.at(-1).trim()) lines.pop();
  }
  const recommendation = /^BOT_VERDICT: (approve|request_changes|needs_discussion)$/.exec(lines.pop());
  if (!recommendation || lines.some(line => /^\s*BOT_VERDICT\s*:/i.test(line))) return invalid();
  if (lines.some(line => /^\s*BOT_GREENLIGHT\s*:/i.test(line))) stageAGl = { status: 'NO_LAND', reason: 'review_error' };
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
    if (!file?.filename) continue;
    const removed = file.status === 'removed';
    const parsed = changedLines(file.patch);
    diffByPath.set(file.filename, { removed, lines: removed ? parsed.LEFT : parsed.RIGHT });
  }

  if (rawFindings.some(item => !SEVERITIES.has(item?.severity))) return invalid();
  const ordered = [...rawFindings].sort((a, b) => Number(b.severity === 'blocking') - Number(a.severity === 'blocking'));
  const seen = new Set();
  const findings = [];
  let anchored = 0;
  for (const item of ordered) {
    const { path, line, severity, previous_thread_id } = item;
    const message = neutralize(item.message, MAX_MESSAGE);
    if (!message) return invalid();
    const entry = { severity, message };
    if (previous_thread_id !== undefined) {
      if (severity !== 'blocking' || previous.get(previous_thread_id)?.resolution !== 'still_present') return invalid();
      entry.previous_thread_id = previous_thread_id;
    }
    const filePath = typeof path === 'string' && path.length <= MAX_PATH ? path : null;
    const lineNumber = Number.isSafeInteger(line) && line > 0 ? line : null;
    // Distinct locations can have identical messages even when the patch is unavailable.
    const key = JSON.stringify([filePath, lineNumber, message, previous_thread_id]);
    if (seen.has(key)) continue;
    seen.add(key);
    const diff = diffByPath.get(filePath);
    if (diff) entry.path = path;
    if (diff?.lines.has(lineNumber)) {
      entry.line = line;
      if (diff.removed) entry.removed = true;
      if (++anchored > MAX_FINDINGS) entry.body_only = true;
    } else {
      entry.unanchored = true;
    }
    findings.push(entry);
  }
  const previous_findings = [...previous.values()];
  const blocking = findings.some(f => f.severity === 'blocking');
  if ((!blocking && verdict === 'changes_requested') || previous_findings.some(p =>
      p.resolution === 'still_present' && !findings.some(f => f.previous_thread_id === p.thread_id))) {
    return invalid();
  }
  const finalVerdict = blocking ? 'changes_requested' : verdict;
  const greenlight = sanitizeGreenlight(obj.greenlight, {
    recommendation: recommendation[1], finalVerdict, blocking, stageAGl, precheck,
  });
  return {
    status: 'succeeded', verdict: finalVerdict,
    summary, findings, previous_findings, greenlight,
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
    total_cost_usd: (a?.total_cost_usd || 0) + (b?.total_cost_usd || 0),
    modelUsage: usage,
  }];
}

const FEEDBACK_TEMPLATE = 'bot-review-feedback.yml';

function feedbackUrl({ owner, repo, pull_number, sha, jobUrl = '' } = {}, finding = {}, { includeExcerpt = true } = {}) {
  if (!owner || !repo || !pull_number || !sha) return '';
  const loc = finding.path
    ? (!finding.unanchored && finding.line ? `${finding.path}:${finding.line}` : finding.path)
    : '';
  const excerpt = includeExcerpt ? String(finding.message || '').replace(/\s+/g, ' ').trim() : '';
  const shortExcerpt = excerpt.length > 200 ? `${excerpt.slice(0, 197).trimEnd()}...` : excerpt;
  const titleLoc = loc.length > 60 ? `...${loc.slice(-57)}` : loc;
  const params = new URLSearchParams({
    template: FEEDBACK_TEMPLATE,
    title: `[bot-review-feedback] PR #${pull_number}${titleLoc ? ` (${titleLoc})` : ''}`,
    pr: `https://github.com/${owner}/${repo}/pull/${pull_number}`,
    commit: sha,
  });
  if (jobUrl) params.set('review_run', jobUrl);
  if (loc) params.set('location', loc);
  if (shortExcerpt) params.set('finding', shortExcerpt);
  const query = params.toString().replaceAll('(', '%28').replaceAll(')', '%29');
  return `https://github.com/${owner}/${repo}/issues/new?${query}`;
}

function inlineFinding(f) {
  return f.severity === 'blocking' && !f.unanchored && !f.body_only && !f.discussion;
}

function inlineComments(findings, meta) {
  return findings.filter(inlineFinding).map(f => {
    const url = feedbackUrl(meta, f);
    const footer = url ? `\n\n<sub>[Report this finding](${url})</sub>` : '';
    return {
      path: f.path, line: f.line, side: f.removed ? 'LEFT' : 'RIGHT',
      body: defuseBotCommands(marked(BLOCKING_MARK, contained(f.message)).join('\n') + footer),
    };
  });
}

function contained(text) {
  return (text || '').replaceAll('<', '&lt;')
    .replace(/`{3,}|~{3,}/g, m => [...m].map(c => '\\' + c).join('')).split('\n');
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

function findingBlocks(owner, repo, sha, prNumber, findings, mark = '', jobUrl = '', feedbackMode = 'full') {
  const lines = [];
  for (let i = 0; i < findings.length; i++) {
    const f = findings[i];
    if (i) lines.push('---', '');
    let msgLines = contained(f.message);
    if (mark) msgLines = marked(mark, msgLines);
    if (!f.unanchored) lines.push(permalink(owner, repo, sha, { ...f, prNumber }), '');
    else if (f.path) lines.push('`' + f.path.replace(/[`\x00-\x1f\x7f]/g, encodeURIComponent) + '`', '');
    lines.push(...msgLines, '');
    if (f.discussion) lines.push(`Previous discussion: ${f.discussion}`, '');
    if (feedbackMode !== 'none') {
      const url = feedbackUrl(
        { owner, repo, pull_number: prNumber, sha, jobUrl }, f,
        { includeExcerpt: feedbackMode === 'full' },
      );
      if (url) lines.push(`<sub>[Report this finding](${url})</sub>`, '');
    }
  }
  return lines;
}

function composeReviewBody({
  owner, repo, pull_number, sha, verdict, summary, findings,
  inline, header = '', jobUrl = '', inGate = true, author = '',
}) {
  const blocking = findings.filter(f => f.severity === 'blocking');
  const inBody = blocking.filter(f => !inline || !inlineFinding(f));
  const folded = findings.filter(f => f.severity !== 'blocking');
  const nInline = blocking.length - inBody.length;

  let keepBody = inBody.length;
  let keepFolded = folded.length;
  let bodyLinkMode = keepBody ? 'full' : 'none';
  let foldedLinkMode = keepFolded ? 'full' : 'none';
  let allowFooterFeedback = Boolean(owner && repo && pull_number && sha);
  let footerFeedback = false;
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
    lines.push(...findingBlocks(owner, repo, sha, pull_number, inBody.slice(0, keepBody), BLOCKING_MARK, jobUrl, bodyLinkMode));
    if (keepFolded) {
      lines.push('<details>', `<summary>${FOLDED_MARK} ${count(keepFolded, 'non-blocking finding')}</summary>`, '');
      lines.push(...findingBlocks(owner, repo, sha, pull_number, folded.slice(0, keepFolded), '', jobUrl, foldedLinkMode));
      lines.push('</details>', '');
    }
    const omitted = (inBody.length - keepBody) + (folded.length - keepFolded);
    if (omitted) {
      const fullHint = jobUrl ? ` (see the [\`review\` job](${jobUrl}) for full output)` : '';
      lines.push(`${count(omitted, 'more finding')} omitted due to GitHub body size limit${fullHint}.`, '');
    }
    if (verdict === 'changes_requested') {
      const mention = author ? `@${author}, address` : 'Please address';
      lines.push(`${mention} the requested changes and push; the review re-runs while the PR is \`in progress\`.`, '');
    }
    const safeBody = defuseBotCommands(lines.join('\n').trimEnd());
    const pushBack = nInline || blocking.some(f => f.discussion) ? `${PUSH_BACK} ` : '';
    const jobLink = jobUrl ? ` [\`review\` job](${jobUrl}).` : '';
    const feedbackFooter = footerFeedback
      ? ` [Report feedback](${feedbackUrl({ owner, repo, pull_number, sha, jobUrl }, {}, { includeExcerpt: false })}).`
      : '';
    const full = `${safeBody}\n\n<sub>${pushBack}This review is AI-generated.${jobLink}${feedbackFooter}</sub>`;
    if (full.length <= MAX_BODY) return full;
    // Degrade auxiliary feedback links before dropping any findings, and drop
    // folded non-blocking suggestions before dropping blocking findings.
    if (foldedLinkMode === 'full') foldedLinkMode = 'compact';
    else if (bodyLinkMode === 'full') bodyLinkMode = 'compact';
    else if (foldedLinkMode === 'compact') { foldedLinkMode = 'none'; footerFeedback = allowFooterFeedback; }
    else if (bodyLinkMode === 'compact') { bodyLinkMode = 'none'; footerFeedback = allowFooterFeedback; }
    else if (footerFeedback) { footerFeedback = false; allowFooterFeedback = false; }
    else if (keepFolded) keepFolded--;
    else if (keepBody) keepBody--;
    else return full;
  }
}

module.exports = {
  formatDiffForStageB, sanitizeVerdict, mergeExecutions, inlineComments, composeReviewBody,
  feedbackUrl, defuseBotCommands, neutralize, MAX_MESSAGE, MARKER, PREFIX, VERDICTS, GL_STATUSES, GL_CLASSES, GL_REASONS,
};

if (require.main === module) {
  const [cmd, ...args] = process.argv.slice(2);
  if (cmd === '--prep-diff') {
    const [filesJsonPath, diffOutPath, filesOutPath] = args;
    const files = JSON.parse(fs.readFileSync(filesJsonPath, 'utf8'));
    const { diff, filesList } = formatDiffForStageB(files);
    fs.writeFileSync(diffOutPath, diff);
    fs.writeFileSync(filesOutPath, filesList);
  } else if (cmd === '--sanitize') {
    const [filesJsonPath, rawPath, outPath, stepOutcome = 'success', stageAPath, precheckPath] = args;
    const files = fs.existsSync(filesJsonPath) ? JSON.parse(fs.readFileSync(filesJsonPath, 'utf8')) : [];
    const raw = rawPath && fs.existsSync(rawPath) ? fs.readFileSync(rawPath, 'utf8') : '';
    const stageA = stageAPath && fs.existsSync(stageAPath) ? fs.readFileSync(stageAPath, 'utf8') : '';
    let precheck = null;
    try {
      if (precheckPath) precheck = JSON.parse(fs.readFileSync(precheckPath, 'utf8'));
    } catch {
      console.warn('Unreadable GreenLight pre-check; disabling LAND.');
    }
    const verdict = sanitizeVerdict(raw, files, stepOutcome, stageA, precheck);
    fs.writeFileSync(outPath, JSON.stringify(verdict, null, 2) + '\n');
  } else if (cmd === '--merge-exec') {
    const [stageAPath, stageBPath, outPath] = args;
    const merged = mergeExecutions(stageAPath, stageBPath);
    fs.writeFileSync(outPath, JSON.stringify(merged) + '\n');
  } else {
    console.error('Usage: bot_review_verdict.js --prep-diff|--sanitize|--merge-exec ...');
    process.exit(2);
  }
}
