// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const BOT_REVIEW_CONTEXT = 'bot-review';
const BOT_LOGIN = 'torchxpubot';
const BOT_REVIEW_MARKER = '<!-- bot:review -->';
const OPT_OUT_LABEL = 'no automated review';
const IN_PROGRESS_LABEL = 'in progress';

const APPROVER_ROLES = new Set(['write', 'maintain', 'admin']);
const BLOCKER_ROLES = new Set(['triage', 'write', 'maintain', 'admin']);

// Fail-closed sensitive-path floor; `.github/merge_rules.yaml` `sensitive_paths`
// can only extend this list, never weaken it.
const DEFAULT_SENSITIVE = [
  '**/.github/**', '**/.claude/**', '**/.ci/**', 'src/**', 'cmake/**', 'tools/**', '**/CMakeLists.txt',
  '**/CLAUDE.md', '**/AGENTS.md', '**/REVIEW.md', '**/SKILL.md',
  '**/SECURITY.md', '**/CONTRIBUTING.md', '**/CODE_OF_CONDUCT.md', '**/CODEOWNERS',
];

function stripQuotes(s) {
  return s.length >= 2 && ((s[0] === '"' && s.at(-1) === '"') || (s[0] === "'" && s.at(-1) === "'"))
    ? s.slice(1, -1) : s;
}

// Parse the flat YAML subset used by `.github/merge_rules.yaml`:
// top-level `key: scalar` and `key:\n  - item` lists with `#` comments.
function parseMergeRules(text) {
  const lists = {};
  const scalars = {};
  let current = null;
  for (const raw of (text || '').split('\n')) {
    const line = raw.split('#', 1)[0].trim();
    if (!line) continue;
    if (line.startsWith('- ')) {
      if (current) (lists[current] ??= []).push(stripQuotes(line.slice(2).trim()));
      continue;
    }
    const colon = line.indexOf(':');
    if (colon < 1) { current = null; continue; }
    const key = line.slice(0, colon).trim();
    const val = line.slice(colon + 1).trim();
    if (val) { scalars[key] = stripQuotes(val); current = null; }
    else { lists[key] ??= []; current = key; }
  }
  const intOf = (k, fallback, min) => {
    const n = /^\d+$/.test(scalars[k] || '') ? Number(scalars[k]) : fallback;
    return Number.isSafeInteger(n) && n >= min ? n : fallback;
  };
  const defaultReq = intOf('default_required_approvals', 2, 2);
  // Fail closed: omitted or malformed low_complexity_required_approvals stays at defaultReq.
  const lowReq = Math.min(defaultReq, intOf('low_complexity_required_approvals', defaultReq, 1));
  const sensitive = [...new Set([...DEFAULT_SENSITIVE, ...(lists.sensitive_paths || [])])];
  return {
    forceMergeAllowlist: new Set((lists.force_merge_allowlist || []).map(u => u.toLowerCase())),
    defaultRequiredApprovals: defaultReq,
    lowComplexityRequiredApprovals: lowReq,
    lowComplexityMaxLoc: intOf('low_complexity_max_loc', 200, 0),
    lowComplexityPaths: lists.low_complexity_paths || [],
    sensitivePaths: sensitive,
  };
}

function globToRegExp(pattern) {
  let re = '^';
  for (let i = 0; i < pattern.length; i++) {
    if (pattern.startsWith('/**/', i)) { re += '/(?:[^/]+/)*'; i += 3; }
    else if (pattern.startsWith('**/', i)) { re += '(?:[^/]+/)*'; i += 2; }
    else if (pattern.startsWith('/**', i)) { re += '/.*'; i += 2; }
    else if (pattern.startsWith('**', i)) { re += '.*'; i += 1; }
    else if (pattern[i] === '*') re += '[^/]*';
    else if (pattern[i] === '?') re += '[^/]';
    else re += pattern[i].replace(/[.+^${}()|[\]\\]/g, '\\$&');
  }
  return new RegExp(`${re}$`);
}

function matchesAny(filePath, regexes) {
  const norm = String(filePath || '').replace(/^\.\//, '');
  if (!norm || norm.startsWith('/') || norm.includes('\\') || norm.split('/').includes('..')) return false;
  return regexes.some(re => re.test(norm));
}

function classifyComplexity(files, expectedCount, rules) {
  if (!Array.isArray(files) || !files.length) return { tier: 'default', totalLoc: 0 };
  if (expectedCount != null && files.length !== expectedCount) return { tier: 'default', totalLoc: 0 };
  if (!rules.lowComplexityPaths.length || rules.lowComplexityMaxLoc <= 0) return { tier: 'default', totalLoc: 0 };
  const allow = rules.lowComplexityPaths.map(globToRegExp);
  const deny = rules.sensitivePaths.map(globToRegExp);
  let totalLoc = 0;
  for (const f of files) {
    if (!f?.filename) return { tier: 'default', totalLoc };
    const touched = [f.filename, f.previous_filename].filter(Boolean);
    for (const p of touched) {
      if (matchesAny(p, deny) || !matchesAny(p, allow)) return { tier: 'default', totalLoc };
    }
    const delta = Number.isFinite(f.additions) && Number.isFinite(f.deletions) ? f.additions + f.deletions : Number.NaN;
    if (!Number.isFinite(delta) || delta < 0) return { tier: 'default', totalLoc };
    totalLoc += delta;
    if (totalLoc > rules.lowComplexityMaxLoc) return { tier: 'default', totalLoc };
  }
  return { tier: 'low', totalLoc };
}

function isBotUser(user) {
  const login = (user?.login || '').toLowerCase();
  return !login || login === BOT_LOGIN || user?.type === 'Bot' || login.endsWith('[bot]');
}

function isBotReview(review) {
  return review?.user?.login === BOT_LOGIN && (review?.body || '').includes(BOT_REVIEW_MARKER);
}

function hasLabel(pr, name) {
  return (pr?.labels || []).some(l => (typeof l === 'string' ? l : l?.name) === name);
}

function roleMatches(perm, roles) {
  if (typeof perm === 'string') return roles.has(perm);
  return roles.has(perm?.role_name) || roles.has(perm?.permission);
}

function canApprove(perm) {
  return roleMatches(perm, APPROVER_ROLES);
}

function canBlockChangesRequested(perm) {
  return perm === 'unknown' || roleMatches(perm, BLOCKER_ROLES);
}

// Low-complexity tiering requires an active, structured `torchxpubot` approval
// and passing `bot-review` status on the current head SHA; opt-out (`skip`),
// demotion back to `in progress`, dismissed bot approvals, drafts, and
// bot-authored PRs never qualify.
function hasValidBotApproval(pr, reviews, statuses) {
  const sha = pr?.head?.sha;
  if (!sha || pr?.state !== 'open' || pr?.draft || isBotUser(pr?.user)) return false;
  if (hasLabel(pr, OPT_OUT_LABEL) || hasLabel(pr, IN_PROGRESS_LABEL)) return false;
  const botReviews = (reviews || []).filter(isBotReview);
  if (botReviews.some(r => r.state === 'CHANGES_REQUESTED')) return false;
  const latest = botReviews.at(-1);
  if (!latest || latest.commit_id !== sha || latest.state !== 'APPROVED') return false;
  // Expects getCombinedStatusForRef().statuses (latest per context) or
  // listCommitStatusesForRef() (newest-first): inspect only the newest entry
  // so a later failure overrides an earlier success.
  const botStatus = (statuses || []).find(s => s.context === BOT_REVIEW_CONTEXT);
  return botStatus?.state === 'success' && (!botStatus.creator || botStatus.creator.login === BOT_LOGIN);
}

module.exports = {
  BOT_REVIEW_CONTEXT, BOT_REVIEW_MARKER, OPT_OUT_LABEL, IN_PROGRESS_LABEL,
  parseMergeRules, globToRegExp, classifyComplexity,
  isBotUser, isBotReview, hasLabel, canApprove, canBlockChangesRequested, hasValidBotApproval,
};
