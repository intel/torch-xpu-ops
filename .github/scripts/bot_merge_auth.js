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

async function loadRules(github, { owner, repo, ref }) {
  try {
    const { data } = await github.rest.repos.getContent({ owner, repo, path: '.github/merge_rules.yaml', ref });
    return parseMergeRules(Buffer.from(data.content, 'base64').toString('utf8'));
  } catch (error) {
    if (error.status !== 404) throw error;
    return parseMergeRules('');
  }
}

function makePermissionCache(github, core, { owner, repo }) {
  const cache = new Map();
  // Fail closed: unknown permission cannot approve, still blocks on CHANGES_REQUESTED.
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
  let complexity = { tier: 'default', totalLoc: 0 };
  try {
    const files = await github.paginate(github.rest.pulls.listFiles, { ...target, per_page: 100 });
    complexity = classifyComplexity(files, livePr.changed_files, rules);
  } catch (error) {
    core.warning(`could not list files for #${prNumber}, using default tier: ${error.message}`);
  }
  let statuses = [];
  if (complexity.tier === 'low' && livePr.state === 'open' && !livePr.draft && !isBotUser(livePr.user) &&
      !hasLabel(livePr, OPT_OUT_LABEL) && !hasLabel(livePr, IN_PROGRESS_LABEL) && livePr.head?.sha) {
    try {
      const { data } = await github.rest.repos.getCombinedStatusForRef({ owner, repo, ref: livePr.head.sha });
      statuses = data.statuses || [];
    } catch (error) {
      core.warning(`could not read commit status for #${prNumber}: ${error.message}`);
    }
  }
  const botReviewClean = complexity.tier === 'low' && hasValidBotApproval(livePr, reviews, statuses);
  const required = complexity.tier === 'low' && botReviewClean
    ? rules.lowComplexityRequiredApprovals : rules.defaultRequiredApprovals;
  // Preserves existing emergency `merge -f` exception (#6883), separate from
  // low-complexity tiering and still blocked by any unresolved change request.
  const forceSatisfied = Boolean(
    force && rules.forceMergeAllowlist.has(actor.toLowerCase()) &&
      approvals.some(u => rules.forceMergeAllowlist.has(u.toLowerCase())),
  );
  const authorized = livePr.state === 'open' && !livePr.draft &&
    changesRequested.length === 0 && (approvals.length >= required || forceSatisfied);
  if (typeof core?.info === 'function') {
    core.info(
      `#${prNumber} merge-auth: tier=${complexity.tier} loc=${complexity.totalLoc} ` +
      `botReviewClean=${botReviewClean} approvals=${approvals.length}/${required} ` +
      `changesRequested=${changesRequested.length}`,
    );
  }
  return {
    pr: livePr, approvals, changesRequested, required, complexity, botReviewClean,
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
    const tierRule = rules.lowComplexityRequiredApprovals < rules.defaultRequiredApprovals
      ? `ordinary PRs need ${rules.defaultRequiredApprovals}, low-complexity PRs in \`.github/merge_rules.yaml\` need ${rules.lowComplexityRequiredApprovals} with a valid passing \`bot-review\`.`
      : `at least ${rules.defaultRequiredApprovals} eligible human maintainer approvals are required.`;
    errors.push(
      `Not enough approvals (${missing.join(', ')}). Eligible human maintainer approvals (excluding bots and PR author) are required${forceHint}; ${tierRule}`,
    );
  }
  return { approvedBy, blocked, missing, stale, errors };
}

module.exports = {
  BOT_REVIEW_CONTEXT, BOT_REVIEW_MARKER, OPT_OUT_LABEL, IN_PROGRESS_LABEL,
  parseMergeRules, globToRegExp, classifyComplexity,
  isBotUser, isBotReview, hasLabel, canApprove, canBlockChangesRequested, hasValidBotApproval,
  loadRules, evaluatePullRequest, evaluateStack,
};
