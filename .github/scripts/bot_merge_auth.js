// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const STATUS_CONTEXT = 'merge-authorization';
const BOT_REVIEW_CONTEXT = 'bot-review';
const BOT_LOGIN = 'torchxpubot';
const WRITE_ROLES = new Set(['write', 'maintain', 'admin']);
const DEFAULT_SENSITIVE = [
  '.github/**', '.claude/**', '.ci/**', 'src/**', 'cmake/**', 'tools/**', '**/CMakeLists.txt',
];

function stripQuotes(s) {
  return s.length >= 2 && ((s[0] === '"' && s.at(-1) === '"') || (s[0] === "'" && s.at(-1) === "'"))
    ? s.slice(1, -1) : s;
}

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
  const lowReq = Math.min(defaultReq, intOf('low_complexity_required_approvals', 1, 1));
  return {
    forceMergeAllowlist: new Set((lists.force_merge_allowlist || []).map(u => u.toLowerCase())),
    defaultRequiredApprovals: defaultReq,
    lowComplexityRequiredApprovals: lowReq,
    lowComplexityMaxLoc: intOf('low_complexity_max_loc', 200, 0),
    lowComplexityPaths: lists.low_complexity_paths || [],
    sensitivePaths: lists.sensitive_paths?.length ? lists.sensitive_paths : DEFAULT_SENSITIVE,
  };
}

function globToRegExp(pattern) {
  let re = '^';
  for (let i = 0; i < pattern.length; i++) {
    if (pattern.startsWith('**/', i)) { re += '(?:[^/]+/)*'; i += 2; }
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
  if (!norm || norm.startsWith('/') || norm.split('/').includes('..')) return false;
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

function isMaintainer(perm) {
  if (typeof perm === 'string') return WRITE_ROLES.has(perm);
  return WRITE_ROLES.has(perm?.role_name) || WRITE_ROLES.has(perm?.permission);
}

function formatDescription({ authorized, changesRequested, approvals, required, complexity, botReviewClean }) {
  const list = users => users.map(u => `@${u}`).join(', ');
  let text;
  if (changesRequested.length) {
    text = `Blocked by unresolved change request(s): ${list(changesRequested)}`;
  } else if (authorized) {
    const tag = complexity.tier === 'low' && botReviewClean ? ' (low-complexity + clean bot-review)' : '';
    text = `Authorized${tag}: ${approvals.length}/${required} human approval${required === 1 ? '' : 's'} (${list(approvals)})`;
  } else if (complexity.tier === 'low' && botReviewClean) {
    text = `Low-complexity PR + clean bot-review: needs ${required} human approval (${approvals.length}/${required})`;
  } else if (complexity.tier === 'low') {
    const who = approvals.length ? `: ${list(approvals)}` : '';
    text = `Needs ${required} human approvals (${approvals.length}/${required}${who}), or 1 after bot-review passes`;
  } else {
    const who = approvals.length ? `: ${list(approvals)}` : '';
    text = `Needs ${required} human approvals (${approvals.length}/${required}${who}); bot/author votes excluded`;
  }
  return text.length > 140 ? `${text.slice(0, 137)}...` : text;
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
    if (r.state === 'CHANGES_REQUESTED' && (isMaintainer(perm) || perm === 'unknown')) {
      changesRequested.push(login);
    } else if (r.state === 'APPROVED' && isMaintainer(perm) && !isBotUser(r.user) && login.toLowerCase() !== author) {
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
  let botReviewClean = false;
  if (complexity.tier === 'low' && livePr.head?.sha) {
    try {
      const { data } = await github.rest.repos.getCombinedStatusForRef({ owner, repo, ref: livePr.head.sha });
      botReviewClean = (data.statuses || []).some(s => s.context === BOT_REVIEW_CONTEXT && s.state === 'success');
    } catch (error) {
      core.warning(`could not read commit status for #${prNumber}: ${error.message}`);
    }
  }
  const required = complexity.tier === 'low' && botReviewClean
    ? rules.lowComplexityRequiredApprovals : rules.defaultRequiredApprovals;
  const forceSatisfied = Boolean(
    force && rules.forceMergeAllowlist.has(actor.toLowerCase()) &&
      approvals.some(u => rules.forceMergeAllowlist.has(u.toLowerCase())),
  );
  const authorized = changesRequested.length === 0 && (approvals.length >= required || forceSatisfied);
  const description = formatDescription({ authorized, changesRequested, approvals, required, complexity, botReviewClean });
  return {
    pr: livePr, approvals, changesRequested, required, complexity, botReviewClean,
    forceSatisfied, authorized, description,
  };
}

async function evaluateStack(github, core, { owner, repo, stack, force = false, actor = '', defaultBranch = 'main' }) {
  const rules = await loadRules(github, { owner, repo, ref: defaultBranch });
  const permissionOf = makePermissionCache(github, core, { owner, repo });
  const approvedBy = {};
  const blocked = [];
  const missing = [];
  for (const [n] of stack) {
    const res = await evaluatePullRequest(github, core, {
      owner, repo, prNumber: n, rules, force, actor, permissionOf,
    });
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
  if (blocked.length) {
    errors.push(`Merge blocked by unresolved change requests (${blocked.join('; ')}). Resolve or dismiss them before merging.`);
  }
  if (missing.length) {
    const forceHint = force
      ? ' (or 1 for `merge -f` when both the triggering user and an approver are in `force_merge_allowlist`)' : '';
    errors.push(
      `Not enough approvals (${missing.join(', ')}). Eligible human maintainer approvals (excluding bots and PR author) are required${forceHint}; ` +
      'ordinary PRs need 2, low-complexity PRs in `.github/merge_rules.yaml` need 1 with a passing `bot-review`.',
    );
  }
  return { approvedBy, blocked, missing, errors };
}

async function postMergeAuthorizationStatus(github, core, { owner, repo, prNumber, defaultBranch = 'main', targetUrl = '' }) {
  const pr = (await github.rest.pulls.get({ owner, repo, pull_number: prNumber })).data;
  if (pr.state !== 'open') return { skipped: true };
  const sha = pr.head.sha;
  const rules = await loadRules(github, { owner, repo, ref: defaultBranch });
  const res = await evaluatePullRequest(github, core, { owner, repo, prNumber, pr, rules });
  const live = (await github.rest.pulls.get({ owner, repo, pull_number: prNumber })).data;
  if (live.state !== 'open' || live.head.sha !== sha) return { skipped: true };
  await github.rest.repos.createCommitStatus({
    owner, repo, sha, context: STATUS_CONTEXT,
    state: res.authorized ? 'success' : 'failure',
    description: res.description,
    ...(targetUrl ? { target_url: targetUrl } : {}),
  });
  return res;
}

module.exports = {
  STATUS_CONTEXT, BOT_REVIEW_CONTEXT, parseMergeRules, globToRegExp,
  classifyComplexity, isBotUser, isMaintainer, formatDescription,
  loadRules, evaluatePullRequest, evaluateStack, postMergeAuthorizationStatus,
};
