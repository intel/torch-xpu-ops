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

module.exports = {
  STATUS_CONTEXT, BOT_REVIEW_CONTEXT, parseMergeRules, globToRegExp,
  classifyComplexity, isBotUser, isMaintainer, formatDescription,
};
