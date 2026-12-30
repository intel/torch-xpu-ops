// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { test } = require('node:test');

const {
  STATUS_CONTEXT, parseMergeRules, classifyComplexity, isBotUser, isMaintainer,
  formatDescription, evaluatePullRequest, evaluateStack, postMergeAuthorizationStatus,
} = require('./bot_merge_auth');

const rulesYaml = fs.readFileSync(`${__dirname}/../merge_rules.yaml`, 'utf8');
const repo = { owner: 'intel', repo: 'torch-xpu-ops' };
const sha = 'a'.repeat(40);

function makeGithub({
  prs = {}, reviewsByPr = {}, filesByPr = {}, statusesBySha = {}, roles = {}, rules = rulesYaml,
} = {}) {
  const writes = [];
  return {
    writes,
    paginate: async (fn, params) => fn(params),
    rest: {
      pulls: {
        get: async ({ pull_number }) => {
          const entry = prs[pull_number];
          return { data: typeof entry === 'function' ? entry() : entry };
        },
        listReviews: async ({ pull_number }) => reviewsByPr[pull_number] || [],
        listFiles: async ({ pull_number }) => {
          const f = filesByPr[pull_number];
          if (f instanceof Error) throw f;
          return f || [];
        },
      },
      repos: {
        getContent: async ({ path: p, ref }) => {
          writes.push(['getContent', p, ref]);
          if (rules === null) throw Object.assign(new Error('404'), { status: 404 });
          return { data: { content: Buffer.from(rules, 'utf8').toString('base64') } };
        },
        getCollaboratorPermissionLevel: async ({ username }) => {
          const r = roles[username];
          if (r instanceof Error) throw r;
          if (typeof r === 'string') return { data: { role_name: r, permission: r === 'maintain' ? 'write' : r } };
          return { data: r || { role_name: 'read', permission: 'read' } };
        },
        getCombinedStatusForRef: async ({ ref }) => ({ data: { statuses: statusesBySha[ref] || [] } }),
        createCommitStatus: async req => { writes.push(['status', req]); return { data: { id: 1 } }; },
      },
      issues: { createComment: async ({ issue_number, body }) => writes.push(['comment', issue_number, body]) },
    },
  };
}

test('parseMergeRules parses repo merge_rules.yaml and enforces safe defaults', () => {
  const rules = parseMergeRules(rulesYaml);
  assert.equal(rules.defaultRequiredApprovals, 2);
  assert.equal(rules.lowComplexityRequiredApprovals, 1);
  assert.equal(rules.lowComplexityMaxLoc, 200);
  assert.ok(rules.forceMergeAllowlist.has('eikanwang'));
  assert.ok(rules.lowComplexityPaths.includes('*.md'));
  assert.ok(rules.lowComplexityPaths.includes('test/xpu/skip_list_*.py'));
  assert.ok(rules.sensitivePaths.includes('src/**'));

  // Malformed/lowered default_required_approvals fails closed to 2.
  const bad = parseMergeRules('default_required_approvals: 1\nlow_complexity_max_loc: -5\n');
  assert.equal(bad.defaultRequiredApprovals, 2);
  assert.equal(bad.lowComplexityMaxLoc, 200);
  assert.deepEqual(bad.lowComplexityPaths, []);
});

test('classifyComplexity allows only bounded low-risk paths and fails closed on renames, sensitive paths and truncation', () => {
  const rules = parseMergeRules(rulesYaml);
  const f = (filename, additions = 5, deletions = 2, extra = {}) => ({ filename, additions, deletions, ...extra });

  assert.equal(classifyComplexity([f('README.md'), f('docs/guide.md')], 2, rules).tier, 'low');
  assert.equal(classifyComplexity([f('test/xpu/skip_list_common.py', 100, 100)], 1, rules).tier, 'low');
  assert.equal(classifyComplexity([f('test/xpu/extended/skip_list_win_bmg.py', 1, 1)], 1, rules).tier, 'low');

  for (const [label, files, expected] of [
    ['cpp kernel', [f('src/ATen/native/xpu/Foo.cpp')], 1],
    ['workflow', [f('.github/workflows/bot.yml')], 1],
    ['github md', [f('.github/torchxpubot.md')], 1],
    ['skill md', [f('.claude/skills/pr-review/SKILL.md')], 1],
    ['cmake', [f('test/sycl/CMakeLists.txt')], 1],
    ['non-skiplist test', [f('test/xpu/run_test_with_skip.py')], 1],
    ['rename out of src', [f('docs/foo.md', 1, 1, { previous_filename: 'src/foo.cpp' })], 1],
    ['loc > 200', [f('README.md', 150, 51)], 1],
    ['truncated file list', [f('README.md')], 2],
    ['empty files', [], 0],
    ['path traversal', [f('docs/../src/foo.cpp')], 1],
  ]) {
    assert.equal(classifyComplexity(files, expected, rules).tier, 'default', label);
  }
});

test('isBotUser, isMaintainer, and formatDescription classify actors and clamp descriptions', () => {
  assert.ok(isBotUser({ login: 'torchxpubot' }) && isBotUser({ login: 'dep[bot]' }) && isBotUser({ login: 'ci', type: 'Bot' }));
  assert.ok(!isBotUser({ login: 'alice', type: 'User' }));
  assert.ok(isMaintainer('write') && isMaintainer({ role_name: 'maintain' }) && isMaintainer({ permission: 'admin' }));
  assert.ok(!isMaintainer('triage') && !isMaintainer('read') && !isMaintainer('unknown'));

  const long = formatDescription({
    authorized: false, changesRequested: Array.from({ length: 20 }, (_, i) => `reviewer${i}`),
    approvals: [], required: 2, complexity: { tier: 'default' }, botReviewClean: false,
  });
  assert.ok(long.length <= 140 && long.endsWith('...'));
});

test('ordinary PR rejects bot + 1 human approval and passes with 2 eligible human approvals', async () => {
  const pr = { number: 42, state: 'open', user: { login: 'author' }, head: { sha }, changed_files: 1 };
  const files = [{ filename: 'src/ATen/native/xpu/Foo.cpp', additions: 10, deletions: 2 }];
  const roles = { torchxpubot: 'write', alice: 'write', bob: 'maintain', author: 'admin', triager: 'triage', 'dep[bot]': 'write' };
  const rules = parseMergeRules(rulesYaml);
  const core = { warning() {} };

  const res1 = await evaluatePullRequest(makeGithub({
    prs: { 42: pr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [
      { user: { login: 'torchxpubot', type: 'User' }, state: 'APPROVED' },
      { user: { login: 'dep[bot]', type: 'Bot' }, state: 'APPROVED' },
      { user: { login: 'author', type: 'User' }, state: 'APPROVED' },
      { user: { login: 'triager', type: 'User' }, state: 'APPROVED' },
      { user: { login: 'alice', type: 'User' }, state: 'APPROVED' },
    ] },
  }), core, { ...repo, prNumber: 42, rules });
  assert.equal(res1.authorized, false);
  assert.deepEqual(res1.approvals, ['alice']);
  assert.equal(res1.required, 2);

  const res2 = await evaluatePullRequest(makeGithub({
    prs: { 42: pr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [
      { user: { login: 'torchxpubot' }, state: 'APPROVED' },
      { user: { login: 'alice' }, state: 'APPROVED' },
      { user: { login: 'bob' }, state: 'APPROVED' },
    ] },
  }), core, { ...repo, prNumber: 42, rules });
  assert.equal(res2.authorized, true);
  assert.deepEqual(res2.approvals, ['alice', 'bob']);
});

test('low-complexity PR needs 1 human approval with clean bot-review on head, else 2 human approvals', async () => {
  const pr = { number: 42, state: 'open', user: { login: 'author' }, head: { sha }, changed_files: 1 };
  const files = [{ filename: 'test/xpu/skip_list_common.py', additions: 4, deletions: 2 }];
  const roles = { alice: 'write', bob: 'admin' };
  const rules = parseMergeRules(rulesYaml);
  const core = { warning() {} };

  const clean = await evaluatePullRequest(makeGithub({
    prs: { 42: pr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [{ user: { login: 'alice' }, state: 'APPROVED' }] },
    statusesBySha: { [sha]: [{ context: 'bot-review', state: 'success' }] },
  }), core, { ...repo, prNumber: 42, rules });
  assert.equal(clean.authorized, true);
  assert.equal(clean.required, 1);

  const noBot = await evaluatePullRequest(makeGithub({
    prs: { 42: pr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [{ user: { login: 'alice' }, state: 'APPROVED' }] },
    statusesBySha: { [sha]: [{ context: 'bot-review', state: 'failure' }] },
  }), core, { ...repo, prNumber: 42, rules });
  assert.equal(noBot.authorized, false);
  assert.equal(noBot.required, 2);

  const twoHumans = await evaluatePullRequest(makeGithub({
    prs: { 42: pr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [{ user: { login: 'alice' }, state: 'APPROVED' }, { user: { login: 'bob' }, state: 'APPROVED' }] },
  }), core, { ...repo, prNumber: 42, rules });
  assert.equal(twoHumans.authorized, true);
});

test('change requests, dismissals, permission failures, stacks, and stale-head status writes fail closed', async () => {
  const sha2 = 'b'.repeat(40);
  const prs = {
    10: { number: 10, state: 'open', user: { login: 'dev' }, head: { sha }, changed_files: 1 },
    11: { number: 11, state: 'open', user: { login: 'dev' }, head: { sha: sha2 }, changed_files: 1 },
  };
  const filesByPr = {
    10: [{ filename: 'src/foo.cpp', additions: 5, deletions: 1 }],
    11: [{ filename: 'README.md', additions: 2, deletions: 0 }],
  };
  const rules = parseMergeRules(rulesYaml);
  const warnings = [];
  const core = { warning: m => warnings.push(m) };

  const fc = await evaluatePullRequest(makeGithub({
    prs, filesByPr,
    roles: { alice: 'write', bob: new Error('500'), carol: new Error('500'), outsider: 'read' },
    reviewsByPr: { 11: [
      { user: { login: 'alice' }, state: 'APPROVED' },
      { user: { login: 'alice' }, state: 'DISMISSED' },
      { user: { login: 'bob' }, state: 'APPROVED' },
      { user: { login: 'carol' }, state: 'CHANGES_REQUESTED' },
      { user: { login: 'outsider' }, state: 'CHANGES_REQUESTED' },
    ] },
  }), core, { ...repo, prNumber: 11, rules });
  assert.equal(fc.authorized, false);
  assert.deepEqual(fc.approvals, []);
  assert.deepEqual(fc.changesRequested, ['carol']);
  assert.ok(warnings.length >= 2);

  const stackOpts = {
    prs, filesByPr,
    roles: { EikanWang: 'admin', alice: 'write', torchxpubot: 'write' },
    reviewsByPr: {
      10: [{ user: { login: 'EikanWang' }, state: 'APPROVED' }, { user: { login: 'torchxpubot' }, state: 'APPROVED' }],
      11: [{ user: { login: 'alice' }, state: 'APPROVED' }],
    },
    statusesBySha: { [sha2]: [{ context: 'bot-review', state: 'success' }] },
  };
  const normal = await evaluateStack(makeGithub(stackOpts), core, { ...repo, stack: [[10, sha], [11, sha2]], force: false, actor: 'EikanWang' });
  assert.deepEqual(normal.missing, ['#10: 1/2']);
  const forced = await evaluateStack(makeGithub(stackOpts), core, { ...repo, stack: [[10, sha], [11, sha2]], force: true, actor: 'eikanwang' });
  assert.deepEqual(forced.errors, []);

  // postMergeAuthorizationStatus writes status and skips if HEAD moved mid-evaluation.
  const okGh = makeGithub(stackOpts);
  await postMergeAuthorizationStatus(okGh, core, { ...repo, prNumber: 10 });
  const st = okGh.writes.find(([k]) => k === 'status');
  assert.equal(st[1].context, STATUS_CONTEXT);
  assert.equal(st[1].state, 'failure');

  let calls = 0;
  const staleGh = makeGithub({ ...stackOpts, prs: { 11: () => ({ ...prs[11], head: { sha: calls++ === 0 ? sha2 : 'c'.repeat(40) } }) } });
  assert.equal((await postMergeAuthorizationStatus(staleGh, core, { ...repo, prNumber: 11 })).skipped, true);
  assert.ok(!staleGh.writes.some(([k]) => k === 'status'));
});

test('merge_authorization workflows and bot.yml Check Reviews share bot_merge_auth.js', async () => {
  const workspace = path.resolve(__dirname, '../..');
  const mergeAuthWf = fs.readFileSync(`${__dirname}/../workflows/merge_authorization.yml`, 'utf8');
  const captureWf = fs.readFileSync(`${__dirname}/../workflows/merge_authorization_capture.yml`, 'utf8');
  const botWf = fs.readFileSync(`${__dirname}/../workflows/bot.yml`, 'utf8');
  const runStep = (yaml, marker) => {
    const script = yaml.split(marker)[1].split('script: |\n')[1].split(/\n(?= {0,10}\S)/)[0];
    return new ((async () => {}).constructor)('context', 'github', 'core', 'process', 'require', script);
  };
  assert.match(captureWf, /pull_request_review:\s+types: \[submitted, dismissed\]/);
  assert.match(captureWf, /permissions: \{\}/);
  assert.match(mergeAuthWf, /pull_request_target:\s+types: \[opened, synchronize, reopened, ready_for_review, converted_to_draft, edited\]/);
  assert.match(mergeAuthWf, /workflows: \["merge-authorization capture"\]/);
  assert.match(mergeAuthWf, /statuses: write/);
  assert.doesNotMatch(mergeAuthWf, /MERGE_TOKEN/);
  assert.match(botWf, /\['bot-review', 'merge-authorization'\]\.includes\(s\.context\)/);
  assert.match(botWf, /workflow_id: 'merge_authorization\.yml'/);

  const pr = { number: 42, state: 'open', user: { login: 'author' }, head: { sha }, changed_files: 1 };
  const gh = makeGithub({
    prs: { 42: pr }, filesByPr: { 42: [{ filename: 'src/a.cpp', additions: 3, deletions: 1 }] },
    roles: { alice: 'write', torchxpubot: 'write' },
    reviewsByPr: { 42: [{ user: { login: 'torchxpubot' }, state: 'APPROVED' }, { user: { login: 'alice' }, state: 'APPROVED' }] },
  });
  await runStep(mergeAuthWf, '- name: Evaluate merge authorization')(
    { repo, eventName: 'workflow_run', runId: 555, serverUrl: 'https://github.com', payload: { repository: { default_branch: 'main' } } },
    gh, { warning() {}, setFailed(m) { throw new Error(m); } },
    { env: { GITHUB_WORKSPACE: workspace, RUN_TITLE: 'merge-authorization PR 42', DISPATCH_PR: '' } }, require,
  );
  const st = gh.writes.find(([k]) => k === 'status');
  assert.equal(st[1].context, STATUS_CONTEXT);
  assert.equal(st[1].state, 'failure');

  const outputs = {}, failures = [];
  await runStep(botWf.replaceAll('${{ needs.parse-command.outputs.pr_number }}', '42'), '- name: Check Reviews')(
    { repo, payload: { repository: { default_branch: 'main' } } },
    gh, { setOutput: (k, v) => { outputs[k] = v; }, setFailed: m => failures.push(m), warning() {} },
    { env: { GITHUB_WORKSPACE: workspace, STACK: JSON.stringify([[42, sha]]), FORCE: 'false', ACTOR: 'alice' } }, require,
  );
  assert.equal(outputs.approved_by, JSON.stringify({ 42: ['alice'] }));
  assert.match(failures[0], /Not enough approvals \(1\/2\)/);
});
