// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const BOT_REVIEW_CONTEXT = 'bot-review';
const BOT_LOGIN = 'torchxpubot';
const BOT_REVIEW_MARKER = '<!-- bot:review -->';
const OPT_OUT_LABEL = 'no automated review';
const IN_PROGRESS_LABEL = 'in progress';

const GL_LABELS = Object.freeze({
  approved: 'GL/approved',
  human: 'GL/human',
  superseded: 'GL/superseded',
});
const GL_MODES = new Set(['shadow', 'phase1', 'phase2']);

const APPROVER_ROLES = new Set(['write', 'maintain', 'admin']);
const BLOCKER_ROLES = new Set(['triage', 'write', 'maintain', 'admin']);
const AUTHOR_ROLE_TIERS = Object.freeze({
  write: new Set(['write', 'maintain', 'admin']),
  maintain: new Set(['maintain', 'admin']),
  admin: new Set(['admin']),
});

// Fail-closed sensitive-path floor; `.github/merge_rules.yaml` `sensitive_paths`
// can only extend this list, never weaken it.
const DEFAULT_SENSITIVE = [
  '**/.github/**', '**/.claude/**', '**/.agents/**', '**/.ci/**',
  'cmake/**', 'tools/**', '**/CMakeLists.txt',
  '**/CLAUDE.md', '**/AGENTS.md', '**/REVIEW.md', '**/SKILL.md',
  '**/SECURITY.md', '**/CONTRIBUTING.md', '**/CODE_OF_CONDUCT.md',
  '**/CODEOWNERS', '**/OWNERSHIP.yaml',
];

function greenlightMarker(sha) {
  return `<!-- bot:greenlight:LAND:${sha} -->`;
}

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
  const rawMode = (scalars.greenlight_mode || '').toLowerCase();
  // Fail closed: omitted or unknown mode stays in `shadow` (full human approvals).
  const greenlightMode = GL_MODES.has(rawMode) ? rawMode : 'shadow';
  const rawMinRole = (scalars.greenlight_author_min_role || '').toLowerCase();
  const greenlightAuthorMinRole = Object.hasOwn(AUTHOR_ROLE_TIERS, rawMinRole) ? rawMinRole : 'write';
  const sensitive = [...new Set([...DEFAULT_SENSITIVE, ...(lists.sensitive_paths || [])])];
  return {
    forceMergeAllowlist: new Set((lists.force_merge_allowlist || []).map(u => u.toLowerCase())),
    defaultRequiredApprovals: defaultReq,
    greenlightMode,
    greenlightMaxLoc: intOf('greenlight_max_loc', 2000, 0),
    greenlightMaxBytes: intOf('greenlight_max_bytes', 500000, 0),
    greenlightMaxFiles: intOf('greenlight_max_files', 200, 0),
    greenlightAuthorMinRole,
    sensitivePaths: sensitive,
  };
}

function greenlightRequiredApprovals(rules) {
  if (rules.greenlightMode === 'phase2') return 0;
  if (rules.greenlightMode === 'phase1') return Math.min(1, rules.defaultRequiredApprovals);
  return rules.defaultRequiredApprovals;
}

function globToRegExp(pattern, { caseInsensitive = false } = {}) {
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
  return new RegExp(`${re}$`, caseInsensitive ? 'i' : '');
}

function normalizePath(filePath) {
  const norm = String(filePath || '').replace(/^\.\//, '');
  if (!norm || norm.startsWith('/') || norm.includes('\\') || norm.split('/').includes('..')) return '';
  return norm;
}

function matchesAny(filePath, regexes) {
  const norm = normalizePath(filePath);
  return Boolean(norm) && regexes.some(re => re.test(norm));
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

function isRevertLabelName(name) {
  const s = String(name || '');
  return /^reverted$/i.test(s) || /^MergedX\d+$/i.test(s);
}

function hasRevertedLabel(pr) {
  return (pr?.labels || []).some(l => isRevertLabelName(typeof l === 'string' ? l : l?.name));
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

function authorEligibleForGreenlight(user, perm, minRole = 'write') {
  if (isBotUser(user)) return false;
  if (user?.type !== 'User') return false;
  return roleMatches(perm, AUTHOR_ROLE_TIERS[minRole] || APPROVER_ROLES);
}

// A file count alone cannot distinguish a complete text patch from a truncated one.
function completePatch(file) {
  if (typeof file.patch !== 'string' || !file.patch || file.patch.includes('\0')) return false;
  let oldLeft = 0, newLeft = 0, added = 0, removed = 0;
  for (const line of file.patch.replace(/\n$/, '').split('\n')) {
    const hunk = /^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@/.exec(line);
    if (hunk) {
      if (oldLeft || newLeft) return false;
      oldLeft = Number(hunk[1] ?? 1);
      newLeft = Number(hunk[2] ?? 1);
    } else if (line.startsWith('+')) { added++; newLeft--; }
    else if (line.startsWith('-')) { removed++; oldLeft--; }
    else if (line.startsWith(' ')) { oldLeft--; newLeft--; }
    else if (line !== '\\ No newline at end of file') return false;
    if (oldLeft < 0 || newLeft < 0) return false;
  }
  return oldLeft === 0 && newLeft === 0 && added + removed > 0 &&
    added === file.additions && removed === file.deletions;
}

// Deterministic GreenLight pre-checks (run before AI evaluation and re-verified
// at publication and merge time). Fails closed on any unreadable/truncated input.
function checkGreenlightEligibility(pr, authorPerm, files, expectedCount, rules) {
  const fail = (reason, extra = {}) => ({ eligible: false, reason, totalLoc: 0, fileCount: 0, ...extra });
  if (!pr || pr.state !== 'open') return fail('pr_not_open');
  if (pr.draft) return fail('draft_pr');
  if (!authorEligibleForGreenlight(pr.user, authorPerm, rules.greenlightAuthorMinRole)) {
    return fail('untrusted_author');
  }
  if (hasRevertedLabel(pr)) return fail('reverted_pr');
  if (hasLabel(pr, OPT_OUT_LABEL)) return fail('opted_out');
  if (!Array.isArray(files) || !files.length) return fail('no_files');
  if (files.length !== expectedCount) return fail('truncated_files', { fileCount: files.length });
  if (rules.greenlightMaxFiles <= 0 || files.length > rules.greenlightMaxFiles) {
    return fail('scope_too_large', { fileCount: files.length });
  }
  if (rules.greenlightMaxLoc <= 0) return fail('scope_too_large', { fileCount: files.length });
  // Case-insensitive deny regexes fail closed on case-insensitive checkouts too.
  const deny = rules.sensitivePaths.map(p => globToRegExp(p, { caseInsensitive: true }));
  const seen = new Set();
  let totalLoc = 0;
  for (const f of files) {
    if (!f?.filename || seen.has(f.filename) || (f.status === 'renamed' && !f.previous_filename)) {
      return fail('invalid_file', { totalLoc, fileCount: files.length });
    }
    seen.add(f.filename);
    const touched = [f.filename, f.previous_filename].filter(Boolean);
    for (const p of touched) {
      if (!normalizePath(p) || matchesAny(p, deny)) {
        return fail('sensitive_path', { totalLoc, fileCount: files.length, path: p });
      }
    }
    const delta = Number.isFinite(f.additions) && Number.isFinite(f.deletions) ? f.additions + f.deletions : Number.NaN;
    if (!Number.isFinite(delta) || delta < 0) return fail('invalid_loc', { totalLoc, fileCount: files.length });
    totalLoc += delta;
    if (totalLoc > rules.greenlightMaxLoc) {
      return fail('scope_too_large', { totalLoc, fileCount: files.length });
    }
    if (!completePatch(f)) return fail('incomplete_patch', { totalLoc, fileCount: files.length });
  }
  const { diff } = require('./bot_review_verdict').formatDiffForStageB(files);
  const bytes = Buffer.byteLength(diff);
  const size = { totalLoc, fileCount: files.length, bytes };
  if (bytes > rules.greenlightMaxBytes) return fail('scope_too_large', size);
  return { eligible: true, reason: 'eligible', ...size };
}

// Land-time verification of a GreenLight approval. `GL/*` labels are display-only
// and deliberately ignored here: only an active `torchxpubot` APPROVED review
// carrying the exact `head.sha` LAND marker plus passing `bot-review` status counts.
function hasValidGreenlightApproval(pr, reviews, statuses, mode) {
  if (!GL_MODES.has(mode) || mode === 'shadow') return false;
  const sha = pr?.head?.sha;
  if (!sha || pr?.state !== 'open' || pr?.draft || isBotUser(pr?.user)) return false;
  if (hasLabel(pr, OPT_OUT_LABEL) || hasLabel(pr, IN_PROGRESS_LABEL) || hasRevertedLabel(pr)) return false;
  const botReviews = (reviews || []).filter(isBotReview);
  const latest = botReviews.at(-1);
  if (!latest || latest.commit_id !== sha || latest.state !== 'APPROVED') return false;
  if (!(latest.body || '').includes(greenlightMarker(sha))) return false;
  // A successful issue-comment fallback must not revive an earlier approval on the same SHA.
  const botStatus = (statuses || []).find(s => s.context === BOT_REVIEW_CONTEXT);
  return botStatus?.state === 'success' && botStatus.creator?.login === BOT_LOGIN &&
    Number.isSafeInteger(latest.id) && botStatus.description?.endsWith(` GL ${mode} review ${latest.id}`) === true;
}

async function loadRules(github, { owner, repo, ref }) {
  try {
    const { data } = await github.rest.repos.getContent({ owner, repo, path: '.github/merge_rules.yaml', ref });
    return parseMergeRules(Buffer.from(data.content, 'base64').toString('utf8'));
  } catch (error) {
    if (error.status !== 404) throw error;
    return parseMergeRules('greenlight_max_files: 0');
  }
}

function makePermissionCache(github, core, { owner, repo }) {
  const cache = new Map();
  // Fail closed: unknown permission cannot approve or qualify for GL, still blocks on CHANGES_REQUESTED.
  return async (username) => {
    const key = username.toLowerCase();
    if (!cache.has(key)) {
      cache.set(key, await github.rest.repos.getCollaboratorPermissionLevel({ owner, repo, username }).then(
        r => ({ permission: r.data.permission, role_name: r.data.role_name }),
        e => { core.warning(`permission lookup for ${username} failed: ${e.message}`); return 'unknown'; },
      ));
    }
    return cache.get(key);
  };
}

// Reverted PRs are permanently excluded from GreenLight even if the `Reverted` label is removed.
async function hasRevertHistory(github, core, { owner, repo, prNumber, pr }) {
  if (hasRevertedLabel(pr)) return true;
  if (typeof github?.rest?.issues?.listEvents !== 'function') return true;
  try {
    const events = await github.paginate(github.rest.issues.listEvents, {
      owner, repo, issue_number: prNumber, per_page: 100,
    });
    return events.some(e => e.event === 'labeled' && isRevertLabelName(e.label?.name));
  } catch (error) {
    core.warning(`could not read issue events for #${prNumber}, failing closed for GreenLight: ${error.message}`);
    return true;
  }
}

async function liveGreenlightCheck(github, core, { owner, repo, prNumber, pr, rules, permissionOf, files, ref }) {
  try {
    rules ??= await loadRules(github, { owner, repo, ref });
    if (!Number.isInteger(pr.changed_files)) return { eligible: false, reason: 'review_error' };
    if (pr.changed_files > rules.greenlightMaxFiles) return { eligible: false, reason: 'scope_too_large' };
    const permOf = permissionOf || makePermissionCache(github, core, { owner, repo });
    const perm = pr.user?.login ? await permOf(pr.user.login) : 'unknown';
    if (authorEligibleForGreenlight(pr.user, perm, rules.greenlightAuthorMinRole)) {
      files ??= await github.paginate(github.rest.pulls.listFiles, { owner, repo, pull_number: prNumber, per_page: 100 });
    }
    const result = checkGreenlightEligibility(pr, perm, files, pr.changed_files, rules);
    if (result.eligible && await hasRevertHistory(github, core, { owner, repo, prNumber, pr })) {
      return { ...result, eligible: false, reason: 'reverted_pr' };
    }
    return result;
  } catch (error) {
    core.warning(`GreenLight unavailable for #${prNumber}: ${error.message}`);
    return { eligible: false, reason: 'review_error' };
  }
}

// The mode comes from the trusted pre-check job output, not from the model verdict.
async function greenlightPublication(github, core, { owner, repo, prNumber, pr, ref, reviewMode, verdict }) {
  let rules;
  try {
    rules = await loadRules(github, { owner, repo, ref });
  } catch (error) {
    core.warning(`GreenLight rules unavailable: ${error.message}`);
    return { reason: 'review_error' };
  }
  const mode = rules.greenlightMode;
  const base = { mode, ordinary: rules.defaultRequiredApprovals };
  if (reviewMode !== mode) return { ...base, reason: 'mode_changed' };
  if (verdict?.status !== 'LAND') return { ...base, reason: verdict?.reason || 'not_evaluated' };
  const pre = await liveGreenlightCheck(github, core, { owner, repo, prNumber, pr, rules });
  if (!pre.eligible) return { ...base, reason: pre.reason };
  return { ...base, reason: 'clean', land: mode !== 'shadow', required: greenlightRequiredApprovals(rules) };
}

async function allThreadsResolved(github, core, owner, repo, number) {
  let cursor = null;
  try {
    do {
      const { repository } = await github.graphql(`query($owner: String!, $repo: String!, $number: Int!, $cursor: String) {
        repository(owner: $owner, name: $repo) { pullRequest(number: $number) {
          reviewThreads(first: 100, after: $cursor) { nodes { isResolved } pageInfo { hasNextPage endCursor } }
        } }
      }`, { owner, repo, number, cursor });
      const { nodes, pageInfo } = repository.pullRequest.reviewThreads;
      if (nodes.some(t => t.isResolved !== true)) return false;
      if (pageInfo.hasNextPage === false) return true;
      if (pageInfo.hasNextPage !== true || !pageInfo.endCursor || cursor === pageInfo.endCursor) return false;
      cursor = pageInfo.endCursor;
    } while (cursor);
  } catch (error) {
    core.warning(`Could not verify review threads for #${number}: ${error.message}`);
  }
  return false;
}

async function evaluatePullRequest(github, core, {
  owner, repo, prNumber, pr, rules, force = false, actor = '', permissionOf,
}) {
  const target = { owner, repo, pull_number: prNumber };
  const livePr = pr || (await github.rest.pulls.get(target)).data;
  const author = (livePr.user?.login || '').toLowerCase();
  const permOf = permissionOf || makePermissionCache(github, core, { owner, repo });
  const reviews = await github.paginate(github.rest.pulls.listReviews, { ...target, per_page: 100 });
  const latestByUser = new Map();
  for (const r of reviews) {
    if (r.state === 'COMMENTED' || r.state === 'PENDING' || !r.user?.login) continue;
    latestByUser.set(r.user.login.toLowerCase(), r);
  }
  const changesRequested = [];
  const approvals = [];
  for (const r of latestByUser.values()) {
    const login = r.user.login;
    const perm = await permOf(login);
    if (r.state === 'CHANGES_REQUESTED' && canBlockChangesRequested(perm)) {
      changesRequested.push(login);
    } else if (r.state === 'APPROVED' && canApprove(perm) && !isBotUser(r.user) && login.toLowerCase() !== author) {
      approvals.push(login);
    }
  }
  let greenlight = await liveGreenlightCheck(github, core, {
    owner, repo, prNumber, pr: livePr, rules, permissionOf: permOf,
  });
  let statuses = [];
  if (rules.greenlightMode !== 'shadow' && greenlight.eligible && !hasLabel(livePr, IN_PROGRESS_LABEL) && livePr.head?.sha) {
    try {
      // Combined statuses can omit creator. Individual statuses are newest first.
      for await (const { data } of github.paginate.iterator(github.rest.repos.listCommitStatusesForRef, {
        owner, repo, ref: livePr.head.sha, per_page: 100,
      })) {
        if (data.some(s => s.context === BOT_REVIEW_CONTEXT)) { statuses = data; break; }
      }
    } catch (error) {
      core.warning(`could not read commit status for #${prNumber}: ${error.message}`);
    }
  }
  let greenlightApproved = greenlight.eligible && !changesRequested.length &&
    hasValidGreenlightApproval(livePr, reviews, statuses, rules.greenlightMode);
  if (greenlightApproved && rules.greenlightMode === 'phase2' && !await allThreadsResolved(github, core, owner, repo, prNumber)) {
    greenlight = { ...greenlight, eligible: false, reason: 'threads_not_resolved' };
    greenlightApproved = false;
  }
  const required = greenlightApproved ? greenlightRequiredApprovals(rules) : rules.defaultRequiredApprovals;
  // Preserves existing emergency `merge -f` exception (#6883), independent of GreenLight.
  const forceSatisfied = Boolean(
    force && rules.forceMergeAllowlist.has(actor.toLowerCase()) &&
      approvals.some(u => rules.forceMergeAllowlist.has(u.toLowerCase())),
  );
  const authorized = livePr.state === 'open' && !livePr.draft &&
    changesRequested.length === 0 && (approvals.length >= required || forceSatisfied);
  if (typeof core?.info === 'function') {
    core.info(
      `#${prNumber} merge-auth: glMode=${rules.greenlightMode} glEligible=${greenlight.eligible}(${greenlight.reason}) ` +
      `glApproved=${greenlightApproved} approvals=${approvals.length}/${required} changesRequested=${changesRequested.length}`,
    );
  }
  return {
    pr: livePr, approvals, changesRequested, required, greenlight, greenlightApproved,
    forceSatisfied, authorized,
  };
}

async function evaluateStack(github, core, { owner, repo, stack, force = false, actor = '', defaultBranch = 'main' }) {
  const rules = await loadRules(github, { owner, repo, ref: defaultBranch });
  const permissionOf = makePermissionCache(github, core, { owner, repo });
  const approvedBy = {};
  const blocked = [];
  const missing = [];
  const stale = [];
  for (const [n, expectedSha] of stack) {
    const res = await evaluatePullRequest(github, core, {
      owner, repo, prNumber: n, rules, force, actor, permissionOf,
    });
    if (res.pr.state !== 'open') {
      stale.push(`#${n} is ${res.pr.state}`);
    } else if (res.pr.draft) {
      stale.push(`#${n} is a draft`);
    } else if (!expectedSha || res.pr.head?.sha !== expectedSha) {
      const exp = String(expectedSha || 'missing').slice(0, 7);
      const got = String(res.pr.head?.sha || 'missing').slice(0, 7);
      stale.push(`#${n} head changed (${exp} -> ${got})`);
    }
    approvedBy[n] = res.approvals;
    if (res.changesRequested.length) {
      const who = res.changesRequested.map(u => `@${u}`).join(', ');
      blocked.push(stack.length > 1 ? `#${n}: ${who}` : who);
    }
    if (res.approvals.length < res.required && !res.forceSatisfied) {
      missing.push(stack.length > 1 ? `#${n}: ${res.approvals.length}/${res.required}` : `${res.approvals.length}/${res.required}`);
    }
  }
  const errors = [];
  if (stale.length) {
    errors.push(`Merge aborted because PR state changed during authorization (${stale.join('; ')}). Please rerun the merge command.`);
  }
  if (blocked.length) {
    errors.push(`Merge blocked by unresolved change requests (${blocked.join('; ')}). Resolve or dismiss them before merging.`);
  }
  if (missing.length) {
    const forceHint = force
      ? ' (or 1 for `merge -f` when both the triggering user and an approver are in `force_merge_allowlist`)' : '';
    const glReq = greenlightRequiredApprovals(rules);
    const tierRule = glReq < rules.defaultRequiredApprovals
      ? `ordinary PRs need ${rules.defaultRequiredApprovals}, GreenLight-approved PRs (${rules.greenlightMode}) need ${glReq}.`
      : `at least ${rules.defaultRequiredApprovals} eligible human maintainer approvals are required.`;
    errors.push(
      `Not enough approvals (${missing.join(', ')}). Eligible human maintainer approvals (excluding bots and PR author) are required${forceHint}; ${tierRule}`,
    );
  }
  return { approvedBy, blocked, missing, stale, errors };
}

// Best-effort display-only sync for `GL/approved`, `GL/human`, `GL/superseded`.
async function syncGreenlightLabels(github, core, { owner, repo, pull_number, targetLabel, expectedSha, trigger }) {
  const all = Object.values(GL_LABELS);
  const issue = { owner, repo, issue_number: pull_number };
  try {
    const pr = (await github.rest.pulls.get({ owner, repo, pull_number })).data;
    if (pr.state !== 'open' || !expectedSha || pr.head?.sha !== expectedSha) return;
    const current = new Set((pr.labels || []).map(l => l.name));
    if (trigger) {
      if (!current.has(GL_LABELS.approved)) return;
      if (trigger === 'synchronize') {
        const reviews = await github.paginate(github.rest.pulls.listReviews, { owner, repo, pull_number, per_page: 100 });
        const latest = reviews.findLast(isBotReview);
        if (latest?.commit_id === expectedSha && latest.state === 'APPROVED' && latest.body.includes(greenlightMarker(expectedSha))) return;
      } else if (!current.has(trigger)) return;
    }
    if (targetLabel === GL_LABELS.approved && (pr.draft || hasRevertedLabel(pr) || current.has(OPT_OUT_LABEL))) return;
    for (const label of all) {
      if (label !== targetLabel && current.has(label)) {
        await github.rest.issues.removeLabel({ ...issue, name: label }).catch(e => {
          if (e.status !== 404) core.warning(`could not remove ${label} on #${pull_number}: ${e.message}`);
        });
      }
    }
    if (targetLabel && !current.has(targetLabel)) {
      await github.rest.issues.addLabels({ ...issue, labels: [targetLabel] });
    }
  } catch (error) {
    core.warning(`could not sync GreenLight labels on #${pull_number}: ${error.message}`);
  }
}

module.exports = {
  greenlightPublication,
  BOT_REVIEW_CONTEXT, BOT_REVIEW_MARKER, OPT_OUT_LABEL, IN_PROGRESS_LABEL,
  GL_LABELS, GL_MODES, greenlightMarker, parseMergeRules, greenlightRequiredApprovals,
  globToRegExp, isBotUser, isBotReview, hasLabel, isRevertLabelName, hasRevertedLabel,
  canApprove, canBlockChangesRequested, authorEligibleForGreenlight,
  checkGreenlightEligibility, hasValidGreenlightApproval,
  loadRules, hasRevertHistory, liveGreenlightCheck, evaluatePullRequest, evaluateStack, syncGreenlightLabels,
};
