// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { test } = require('node:test');

const {
  BOT_REVIEW_MARKER, GL_LABELS, greenlightMarker, parseMergeRules, greenlightRequiredApprovals,
  isBotUser, isBotReview, canApprove, canBlockChangesRequested,
  checkGreenlightEligibility, hasValidGreenlightApproval: validApproval, greenlightPublication,
  evaluatePullRequest, evaluateStack, syncGreenlightLabels,
} = require('./bot_merge_auth');

const rulesYaml = fs.readFileSync(`${__dirname}/../merge_rules.yaml`, 'utf8');
const phase1RulesYaml = rulesYaml.replace(/^greenlight_mode: shadow$/m, 'greenlight_mode: phase1');
const phase2RulesYaml = rulesYaml.replace(/^greenlight_mode: shadow$/m, 'greenlight_mode: phase2');
const repo = { owner: 'intel', repo: 'torch-xpu-ops' };
const sha = 'a'.repeat(40);
const success = { context: 'bot-review', state: 'success', creator: { login: 'torchxpubot' }, description: 'No blocking issues GL phase1 review 77' };
const phase2Success = { ...success, description: 'No blocking issues GL phase2 review 77' };

function textFile(filename, additions = 5, deletions = 2, extra = {}) {
  const patch = `@@ -1,${deletions} +1,${additions} @@\n` + '-old\n'.repeat(deletions) + '+new\n'.repeat(additions);
  return { filename, additions, deletions, patch, ...extra };
}

function makeGithub({
  prs = {}, reviewsByPr = {}, filesByPr = {}, statusesBySha = {}, roles = {},
  eventsByPr = {}, rules = rulesYaml,
} = {}) {
  const writes = [];
  return {
    writes,
    graphql: async () => ({ repository: { pullRequest: { reviewThreads: { nodes: [], pageInfo: { hasNextPage: false } } } } }),
    paginate: Object.assign(async (fn, params) => fn(params), {
      async *iterator(fn, params) { yield await fn(params); },
    }),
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
          if (typeof r === 'string') {
            return { data: { role_name: r, permission: r === 'maintain' ? 'write' : r === 'triage' ? 'read' : r } };
          }
          return { data: r || { role_name: 'read', permission: 'read' } };
        },
        listCommitStatusesForRef: async ({ ref }) => ({ data: statusesBySha[ref] || [] }),
      },
      issues: {
        createComment: async ({ issue_number, body }) => writes.push(['comment', issue_number, body]),
        listEvents: async ({ issue_number }) => {
          const ev = eventsByPr[issue_number];
          if (ev instanceof Error) throw ev;
          return ev || [];
        },
        addLabels: async ({ issue_number, labels }) => writes.push(['addLabels', issue_number, labels]),
        removeLabel: async ({ issue_number, name }) => writes.push(['removeLabel', issue_number, name]),
      },
    },
  };
}

test('parseMergeRules parses GreenLight settings and fails closed to shadow/2 approvals', () => {
  const rules = parseMergeRules(rulesYaml);
  assert.equal(rules.defaultRequiredApprovals, 2);
  assert.equal(rules.greenlightMode, 'shadow');
  assert.equal(greenlightRequiredApprovals(rules), 2);
  assert.equal(rules.greenlightMaxLoc, 2000);
  assert.equal(rules.greenlightMaxFiles, 200);
  assert.equal(rules.greenlightAuthorMinRole, 'write');
  assert.ok(rules.forceMergeAllowlist.has('eikanwang'));
  assert.ok(rules.sensitivePaths.includes('**/.claude/**'));
  assert.ok(rules.sensitivePaths.includes('**/CODEOWNERS'));

  assert.equal(greenlightRequiredApprovals(parseMergeRules('greenlight_mode: phase1\n')), 1);
  assert.equal(greenlightRequiredApprovals(parseMergeRules('greenlight_mode: phase2\n')), 0);
  assert.equal(parseMergeRules('greenlight_author_min_role: maintain\n').greenlightAuthorMinRole, 'maintain');

  // Invalid or missing values fail closed.
  const bad = parseMergeRules('default_required_approvals: 1\ngreenlight_mode: yolo\ngreenlight_max_loc: -5\n');
  assert.equal(bad.defaultRequiredApprovals, 2);
  assert.equal(bad.greenlightMode, 'shadow');
  assert.equal(greenlightRequiredApprovals(bad), 2);
  assert.equal(bad.greenlightMaxLoc, 2000);
  assert.ok(bad.sensitivePaths.includes('**/CLAUDE.md'));
});

test('checkGreenlightEligibility enforces author trust, size caps, revert/opt-out exclusions, and case-insensitive sensitive paths', () => {
  const rules = parseMergeRules(rulesYaml);
  const pr = { state: 'open', draft: false, user: { login: 'dev', type: 'User' }, labels: [{ name: 'in progress' }] };
  const f = textFile;

  // Normal docs, test, and src changes by a write maintainer pass deterministic pre-checks (AI judges triviality).
  assert.equal(checkGreenlightEligibility(pr, 'write', [f('README.md'), f('docs/guide.md')], 2, rules).eligible, true);
  assert.equal(checkGreenlightEligibility(pr, 'maintain', [f('src/ATen/native/xpu/Foo.cpp', 10, 5), f('test/xpu/test_foo.py', 20, 0)], 2, rules).eligible, true);
  assert.equal(checkGreenlightEligibility(pr, 'admin', [f('src/a.cpp', 1000, 1000)], 1, rules).eligible, true);

  // Author role minimum (`maintain`) rejects `write` authors.
  const maintainOnly = parseMergeRules('greenlight_author_min_role: maintain\n');
  assert.equal(checkGreenlightEligibility(pr, 'write', [f('README.md')], 1, maintainOnly).reason, 'untrusted_author');
  assert.equal(checkGreenlightEligibility(pr, { role_name: 'maintain', permission: 'write' }, [f('README.md')], 1, maintainOnly).eligible, true);

  for (const [label, prOver, perm, files, expected, wantReason] of [
    ['external author', {}, 'read', [f('README.md')], 1, 'untrusted_author'],
    ['triage author', {}, { role_name: 'triage', permission: 'read' }, [f('README.md')], 1, 'untrusted_author'],
    ['unknown perm', {}, 'unknown', [f('README.md')], 1, 'untrusted_author'],
    ['bot author', { user: { login: 'torchxpubot', type: 'User' } }, 'write', [f('README.md')], 1, 'untrusted_author'],
    ['app bot user', { user: { login: 'dep[bot]', type: 'Bot' } }, 'write', [f('README.md')], 1, 'untrusted_author'],
    ['draft PR', { draft: true }, 'write', [f('README.md')], 1, 'draft_pr'],
    ['reverted label', { labels: [{ name: 'Reverted' }] }, 'write', [f('README.md')], 1, 'reverted_pr'],
    ['re-land label', { labels: [{ name: 'MergedX2' }] }, 'write', [f('README.md')], 1, 'reverted_pr'],
    ['opted out', { labels: [{ name: 'no automated review' }] }, 'write', [f('README.md')], 1, 'opted_out'],
    ['truncated list', {}, 'write', [f('README.md')], 2, 'truncated_files'],
    ['loc > 2000', {}, 'write', [f('src/a.cpp', 1500, 501)], 1, 'scope_too_large'],
    ['files > 200', {}, 'write', Array.from({ length: 201 }, (_, i) => f(`test/t${i}.py`, 1, 0)), 201, 'scope_too_large'],
    ['workflow', {}, 'write', [f('.github/workflows/bot.yml')], 1, 'sensitive_path'],
    ['merge rules', {}, 'write', [f('.github/merge_rules.yaml')], 1, 'sensitive_path'],
    ['nested .claude', {}, 'write', [f('docs/.claude/skills/x/SKILL.md')], 1, 'sensitive_path'],
    ['case variant Claude.md', {}, 'write', [f('docs/Claude.md')], 1, 'sensitive_path'],
    ['case variant .Claude', {}, 'write', [f('docs/.Claude/agents/a.md')], 1, 'sensitive_path'],
    ['nested .github', {}, 'write', [f('docs/.github/copilot-instructions.md')], 1, 'sensitive_path'],
    ['REVIEW.md', {}, 'write', [f('docs/REVIEW.md')], 1, 'sensitive_path'],
    ['CODEOWNERS', {}, 'write', [f('CODEOWNERS')], 1, 'sensitive_path'],
    ['cmake', {}, 'write', [f('src/CMakeLists.txt')], 1, 'sensitive_path'],
    ['tools', {}, 'write', [f('tools/check_ops.py')], 1, 'sensitive_path'],
    ['rename from sensitive', {}, 'write', [f('docs/foo.md', 1, 1, { previous_filename: 'CLAUDE.md' })], 1, 'sensitive_path'],
    ['path traversal', {}, 'write', [f('docs/../README.md')], 1, 'sensitive_path'],
  ]) {
    const res = checkGreenlightEligibility({ ...pr, ...prOver }, perm, files, expected, rules);
    assert.equal(res.eligible, false, label);
    assert.equal(res.reason, wantReason, label);
  }
});

test('GL verifies the numbered UTF-8 diff, hunk counts and distinct files without blocking ordinary rendering', () => {
  const rules = parseMergeRules(rulesYaml);
  assert.equal(rules.greenlightMaxBytes, 500000);
  const pr = { state: 'open', user: { login: 'dev', type: 'User' } };
  const check = (files, opts = {}) => checkGreenlightEligibility(pr, 'write', files, files.length, { ...rules, ...opts });
  const file = textFile('foo.cpp', 2, 1, { patch: '@@ -1,2 +1,2 @@\n same\n-old\n+\u4e2d\n@@ -8,0 +9 @@\n+end\n\\ No newline at end of file' });
  const { formatDiffForStageB } = require('./bot_review_verdict');
  const bytes = Buffer.byteLength(formatDiffForStageB([file]).diff);
  assert.equal(check([file], { greenlightMaxBytes: bytes }).eligible, true);
  assert.equal(check([file], { greenlightMaxBytes: bytes - 1 }).reason, 'scope_too_large');
  assert.equal(check([file, file]).reason, 'invalid_file');
  for (const patch of [undefined, '', 'binary', '@@ -1 +1,2 @@\n-a\n+b', '@@ -1,2 +1,3 @@\n-a\n+b\n+c']) {
    const files = [{ ...file, patch }];
    assert.equal(check(files).reason, 'incomplete_patch');
    assert.ok(formatDiffForStageB(files).diff.includes('foo.cpp'));
  }
  assert.equal(check([{ ...file, additions: 3 }]).reason, 'incomplete_patch');
  assert.equal(check([{ ...file, status: 'renamed' }]).reason, 'invalid_file');
  assert.equal(checkGreenlightEligibility({ ...pr, user: { login: 'dev' } }, 'write', [file], 1, rules).reason, 'untrusted_author');
});

test('role helpers separate approver eligibility from change-request blocking', () => {
  assert.ok(isBotUser({ login: 'torchxpubot' }) && isBotUser({ login: 'dep[bot]' }) && isBotUser({ login: 'ci', type: 'Bot' }));
  assert.ok(!isBotUser({ login: 'alice', type: 'User' }));
  assert.ok(isBotReview({ user: { login: 'torchxpubot' }, body: `${BOT_REVIEW_MARKER}\nok` }));
  assert.ok(!isBotReview({ user: { login: 'torchxpubot' }, body: '**Bot review: legacy**' }));

  for (const role of ['write', 'maintain', 'admin', { role_name: 'maintain', permission: 'write' }]) {
    assert.ok(canApprove(role));
    assert.ok(canBlockChangesRequested(role));
  }
  for (const role of ['triage', { role_name: 'triage', permission: 'read' }, 'unknown']) {
    assert.ok(!canApprove(role));
    assert.ok(canBlockChangesRequested(role));
  }
  for (const role of ['read', 'none', { role_name: 'read', permission: 'read' }]) {
    assert.ok(!canApprove(role));
    assert.ok(!canBlockChangesRequested(role));
  }
});

test('hasValidGreenlightApproval requires head-pinned LAND marker, ignores GL/* labels, and tolerates earlier dismissed bot rounds', () => {
  const hasValidGreenlightApproval = (pr, reviews, statuses) => validApproval(pr, reviews, statuses, 'phase1');
  const pr = {
    state: 'open', draft: false, user: { login: 'author', type: 'User' },
    head: { sha }, labels: [{ name: 'ready for review' }],
  };
  const glReview = {
    id: 77,
    user: { login: 'torchxpubot' },
    body: `${BOT_REVIEW_MARKER}\n${greenlightMarker(sha)}\nok`,
    commit_id: sha, state: 'APPROVED',
  };
  const plainBotApprove = {
    user: { login: 'torchxpubot' },
    body: `${BOT_REVIEW_MARKER}\nok`,
    commit_id: sha, state: 'APPROVED',
  };
  const okStatus = [success];

  assert.equal(hasValidGreenlightApproval(pr, [glReview], okStatus), true);
  for (const mode of ['shadow', 'phase2', undefined]) assert.equal(validApproval(pr, [glReview], okStatus, mode), false);
  assert.equal(validApproval(pr, [glReview], [phase2Success], 'phase2'), true);
  // Prior bot CHANGES_REQUESTED (e.g., round 1) followed by current head GL approval succeeds.
  assert.equal(hasValidGreenlightApproval(pr, [
    { user: { login: 'torchxpubot' }, body: `${BOT_REVIEW_MARKER}\nfix`, commit_id: '0'.repeat(40), state: 'DISMISSED' },
    glReview,
  ], okStatus), true);

  // Manual GL/approved label alone without head-pinned LAND marker never authorizes.
  assert.equal(hasValidGreenlightApproval(
    { ...pr, labels: [{ name: GL_LABELS.approved }, { name: 'ready for review' }] },
    [plainBotApprove], okStatus,
  ), false);

  assert.equal(hasValidGreenlightApproval({ ...pr, labels: [{ name: 'no automated review' }] }, [glReview], okStatus), false);
  assert.equal(hasValidGreenlightApproval({ ...pr, labels: [{ name: 'in progress' }] }, [glReview], okStatus), false);
  assert.equal(hasValidGreenlightApproval({ ...pr, labels: [{ name: 'Reverted' }] }, [glReview], okStatus), false);
  assert.equal(hasValidGreenlightApproval(pr, [{ ...glReview, state: 'DISMISSED' }], okStatus), false);
  assert.equal(hasValidGreenlightApproval(pr, [{ ...glReview, body: `${BOT_REVIEW_MARKER}\n${greenlightMarker('b'.repeat(40))}` }], okStatus), false);
  assert.equal(hasValidGreenlightApproval(pr, [{ ...glReview, commit_id: 'b'.repeat(40) }], okStatus), false);
  assert.equal(hasValidGreenlightApproval(pr, [glReview], [
    { context: 'bot-review', state: 'failure' }, { context: 'bot-review', state: 'success' },
  ]), false);
  assert.equal(hasValidGreenlightApproval(pr, [glReview], [
    { ...success, creator: { login: 'other-bot' } },
  ]), false);
  for (const description of ['No blocking issues', 'No blocking issues GL review 77', 'No blocking issues GL phase1 review 78']) {
    assert.equal(hasValidGreenlightApproval(pr, [glReview], [{ ...success, description }, success]), false);
  }
});

test('GreenLight modes (shadow=2, phase1=1, phase2=0), revert history, and label-spoof rejection work end-to-end', async () => {
  const basePr = {
    number: 42, state: 'open', draft: false, user: { login: 'dev', type: 'User' },
    head: { sha }, changed_files: 1, labels: [{ name: 'ready for review' }, { name: GL_LABELS.approved }],
  };
  const files = [textFile('src/ATen/native/xpu/Foo.cpp', 10, 2)];
  const roles = { dev: 'write', alice: 'write', bob: 'maintain', torchxpubot: 'write', 'dep[bot]': 'write' };
  const glReview = {
    id: 77,
    user: { login: 'torchxpubot' },
    body: `${BOT_REVIEW_MARKER}\n${greenlightMarker(sha)}\nClean trivial refactor.`,
    commit_id: sha, state: 'APPROVED',
  };
  const statuses = { [sha]: [success] };
  const infos = [];
  const core = { warning() {}, info: m => infos.push(m) };

  const publication = (rules, reviewMode) => greenlightPublication(makeGithub({ rules, roles, filesByPr: { 42: files } }), core,
    { ...repo, prNumber: 42, pr: basePr, ref: 'main', reviewMode, verdict: { status: 'LAND' } });
  assert.equal((await publication(rulesYaml, 'shadow')).land, false);
  assert.equal((await publication(phase1RulesYaml, 'shadow')).reason, 'mode_changed');
  assert.equal((await publication(phase2RulesYaml, 'phase1')).reason, 'mode_changed');
  assert.equal((await publication(phase1RulesYaml, 'phase1')).required, 1);
  assert.equal((await publication(phase2RulesYaml, 'phase2')).required, 0);
  const shadow = await evaluatePullRequest(makeGithub({
    prs: { 42: basePr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [glReview, { user: { login: 'alice' }, state: 'APPROVED' }] },
    statusesBySha: statuses,
  }), core, { ...repo, prNumber: 42, rules: parseMergeRules(rulesYaml) });
  assert.equal(shadow.greenlightApproved, false);
  assert.equal(shadow.required, 2);
  assert.equal(shadow.authorized, false);
  assert.match(infos[0], /glMode=shadow.*glApproved=false.*approvals=1\/2/);

  // Phase 1: GL-approved PR needs 1 human approval; plain bot approval + manual GL/approved label still needs 2.
  const rulesP1 = parseMergeRules(phase1RulesYaml);
  const p1Ok = await evaluatePullRequest(makeGithub({
    prs: { 42: basePr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [glReview, { user: { login: 'alice' }, state: 'APPROVED' }] },
    statusesBySha: statuses,
  }), core, { ...repo, prNumber: 42, rules: rulesP1 });
  assert.equal(p1Ok.required, 1);
  assert.equal(p1Ok.authorized, true);

  const p1Spoof = await evaluatePullRequest(makeGithub({
    prs: { 42: basePr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [
      { user: { login: 'torchxpubot' }, body: `${BOT_REVIEW_MARKER}\nno GL`, commit_id: sha, state: 'APPROVED' },
      { user: { login: 'alice' }, state: 'APPROVED' },
    ] },
    statusesBySha: statuses,
  }), core, { ...repo, prNumber: 42, rules: rulesP1 });
  assert.equal(p1Spoof.greenlightApproved, false);
  assert.equal(p1Spoof.required, 2);
  assert.equal(p1Spoof.authorized, false);

  // Phase 2: GL-approved PR passes with 0 human approvals, but historical `Reverted` event still blocks GL permanently.
  const rulesP2 = parseMergeRules(phase2RulesYaml);
  statuses[sha] = [phase2Success];
  const p2Ok = await evaluatePullRequest(makeGithub({
    prs: { 42: basePr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [glReview] }, statusesBySha: statuses,
  }), core, { ...repo, prNumber: 42, rules: rulesP2 });
  assert.equal(p2Ok.required, 0);
  assert.equal(p2Ok.authorized, true);
  const threads = makeGithub({ prs: { 42: basePr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [glReview] }, statusesBySha: statuses, rules: phase2RulesYaml });
  threads.graphql = async (_, { cursor }) => ({ repository: { pullRequest: { reviewThreads: {
    nodes: [{ isResolved: !cursor }], pageInfo: { hasNextPage: !cursor, endCursor: 'next' },
  } } } });
  const check = () => evaluateStack(threads, core, { ...repo, stack: [[42, sha]] });
  assert.deepEqual((await check()).missing, ['0/2']);
  threads.graphql = async () => { throw new Error('unavailable'); };
  assert.deepEqual((await check()).missing, ['0/2']);

  const p2Reverted = await evaluatePullRequest(makeGithub({
    prs: { 42: { ...basePr, labels: [{ name: 'ready for review' }] } }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [glReview] }, statusesBySha: statuses,
    eventsByPr: { 42: [{ event: 'labeled', label: { name: 'Reverted' } }, { event: 'unlabeled', label: { name: 'Reverted' } }] },
  }), core, { ...repo, prNumber: 42, rules: rulesP2 });
  assert.equal(p2Reverted.greenlight.reason, 'reverted_pr');
  assert.equal(p2Reverted.required, 2);
  assert.equal(p2Reverted.authorized, false);

  // Untrusted (external) author cannot use GreenLight even with a marker; 2 human approvals still work.
  const p2External = await evaluatePullRequest(makeGithub({
    prs: { 42: { ...basePr, user: { login: 'outsider', type: 'User' } } }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [glReview, { user: { login: 'alice' }, state: 'APPROVED' }] },
    statusesBySha: statuses,
  }), core, { ...repo, prNumber: 42, rules: rulesP2 });
  assert.equal(p2External.greenlight.reason, 'untrusted_author');
  assert.equal(p2External.required, 2);
  assert.equal(p2External.authorized, false);
});

test('triage blocking, dismissals, stack SHA checks, merge -f, and syncGreenlightLabels behave safely', async () => {
  const sha2 = 'b'.repeat(40);
  const prs = {
    10: { number: 10, state: 'open', draft: false, user: { login: 'dev', type: 'User' }, head: { sha }, changed_files: 1, labels: [{ name: 'ready for review' }] },
    11: { number: 11, state: 'open', draft: false, user: { login: 'dev', type: 'User' }, head: { sha: sha2 }, changed_files: 1, labels: [{ name: 'ready for review' }, { name: GL_LABELS.human }] },
  };
  const filesByPr = {
    10: [{ filename: '.github/workflows/bot.yml', additions: 5, deletions: 1 }],
    11: [textFile('README.md', 2, 0)],
  };
  const warnings = [];
  const core = { warning: m => warnings.push(m), info() {} };

  const fc = await evaluatePullRequest(makeGithub({
    prs, filesByPr,
    roles: { dev: 'write', alice: 'write', bob: new Error('500'), carol: new Error('500'), triager: 'triage', outsider: 'read' },
    reviewsByPr: { 11: [
      { user: { login: 'alice' }, state: 'APPROVED' },
      { user: { login: 'alice' }, state: 'DISMISSED' },
      { user: { login: 'bob' }, state: 'APPROVED' },
      { user: { login: 'carol' }, state: 'CHANGES_REQUESTED' },
      { user: { login: 'triager' }, state: 'CHANGES_REQUESTED' },
      { user: { login: 'outsider' }, state: 'CHANGES_REQUESTED' },
    ] },
  }), core, { ...repo, prNumber: 11, rules: parseMergeRules(phase1RulesYaml) });
  assert.equal(fc.authorized, false);
  assert.deepEqual(fc.changesRequested, ['carol', 'triager']);
  assert.ok(warnings.length >= 2);

  const stackOpts = {
    prs, filesByPr, rules: phase1RulesYaml,
    roles: { dev: 'write', EikanWang: 'admin', alice: 'write', torchxpubot: 'write' },
    reviewsByPr: {
      10: [{ user: { login: 'EikanWang' }, state: 'APPROVED' }, { user: { login: 'torchxpubot' }, body: `${BOT_REVIEW_MARKER}\n${greenlightMarker(sha)}`, commit_id: sha, state: 'APPROVED' }],
      11: [{ user: { login: 'alice' }, state: 'APPROVED' }, { id: 77, user: { login: 'torchxpubot' }, body: `${BOT_REVIEW_MARKER}\n${greenlightMarker(sha2)}`, commit_id: sha2, state: 'APPROVED' }],
    },
    statusesBySha: { [sha]: [success], [sha2]: [success] },
  };
  // #10 touches .github/ (sensitive path -> GL blocked -> needs 2); #11 is GL-approved in phase1 (needs 1).
  const normal = await evaluateStack(makeGithub(stackOpts), core, { ...repo, stack: [[10, sha], [11, sha2]], force: false, actor: 'EikanWang' });
  assert.deepEqual(normal.missing, ['#10: 1/2']);
  assert.match(normal.errors[0], /ordinary PRs need 2, GreenLight-approved PRs \(phase1\) need 1/);

  const forced = await evaluateStack(makeGithub(stackOpts), core, { ...repo, stack: [[10, sha], [11, sha2]], force: true, actor: 'eikanwang' });
  assert.deepEqual(forced.errors, []);

  // Stack aborts if any PR head changed, became draft, or closed.
  const moved = await evaluateStack(makeGithub(stackOpts), core, { ...repo, stack: [[10, 'c'.repeat(40)], [11, sha2]], force: true, actor: 'EikanWang' });
  assert.match(moved.errors[0], /#10 head changed/);

  // syncGreenlightLabels removes stale sibling GL/* label and applies target label.
  const labelGh = makeGithub({ prs });
  await syncGreenlightLabels(labelGh, core, { ...repo, pull_number: 11, expectedSha: sha, targetLabel: GL_LABELS.approved });
  assert.deepEqual(labelGh.writes, []);
  await syncGreenlightLabels(labelGh, core, { ...repo, pull_number: 11, expectedSha: sha2, targetLabel: GL_LABELS.approved });
  assert.deepEqual(labelGh.writes, [['removeLabel', 11, GL_LABELS.human], ['addLabels', 11, [GL_LABELS.approved]]]);
});

test('bot.yml Check Reviews, GreenLight pre-check, and bot_review_label.yml gl-supersede work end-to-end', async () => {
  const workspace = path.resolve(__dirname, '../..');
  const botWf = fs.readFileSync(`${__dirname}/../workflows/bot.yml`, 'utf8');
  const labelWf = fs.readFileSync(`${__dirname}/../workflows/bot_review_label.yml`, 'utf8');
  assert.match(botWf, /\.claude\/skills\/greenlight-review\/SKILL\.md/);
  assert.match(botWf, /--sanitize \/tmp\/pr-files\.json .*\/tmp\/greenlight-precheck\.json/);
  assert.match(botWf, /- name: Sync GreenLight display labels/);
  assert.match(labelWf, /\n  gl-supersede:/);

  const script = botWf.split('- name: Check Reviews')[1].split('script: |\n')[1].split(/\n(?= {0,10}\S)/)[0];
  const runCheckReviews = new ((async () => {}).constructor)('context', 'github', 'core', 'process', 'require',
    script.replaceAll('${{ needs.parse-command.outputs.pr_number }}', '42'));
  const invoke = async (gh, { stack = [[42, sha]], force = false, actor = 'alice' } = {}) => {
    const outputs = {}, failures = [];
    await runCheckReviews(
      { repo, payload: { repository: { default_branch: 'main' } } },
      gh, { setOutput: (k, v) => { outputs[k] = v; }, setFailed: m => failures.push(m), warning() {}, info() {} },
      { env: { GITHUB_WORKSPACE: workspace, STACK: JSON.stringify(stack), FORCE: String(force), ACTOR: actor } }, require,
    );
    return { outputs, failures };
  };

  const pr = {
    number: 42, state: 'open', draft: false, user: { login: 'dev', type: 'User' },
    head: { sha }, changed_files: 1, labels: [{ name: 'ready for review' }, { name: GL_LABELS.approved }],
  };
  const glReview = {
    id: 77,
    user: { login: 'torchxpubot' },
    body: `${BOT_REVIEW_MARKER}\n${greenlightMarker(sha)}\nok`,
    commit_id: sha, state: 'APPROVED',
  };
  const baseOpts = {
    prs: { 42: pr }, filesByPr: { 42: [textFile('src/a.cpp', 3, 1)] },
    roles: { dev: 'write', alice: 'write', triager: 'triage', torchxpubot: 'write' },
    reviewsByPr: { 42: [glReview, { user: { login: 'alice' }, state: 'APPROVED' }] },
    statusesBySha: { [sha]: [success] },
  };

  // Shadow mode (default): still fails with 1/2 approvals even with GL marker + label.
  const shadow = await invoke(makeGithub(baseOpts));
  assert.equal(shadow.outputs.approved_by, JSON.stringify({ 42: ['alice'] }));
  assert.match(shadow.failures[0], /Not enough approvals \(1\/2\)/);

  // Phase 1 mode: passes with 1 human approval + head-pinned GL marker.
  const p1 = await invoke(makeGithub({ ...baseOpts, rules: phase1RulesYaml }));
  assert.deepEqual(p1.failures, []);

  // Phase 2 mode: passes with 0 human approvals, still blocks if triage requested changes or head moved.
  const p2Opts = { ...baseOpts, rules: phase2RulesYaml, reviewsByPr: { 42: [glReview] } };
  const changedMode = await invoke(makeGithub(p2Opts));
  assert.match(changedMode.failures[0], /Not enough approvals \(0\/2\)/);
  p2Opts.statusesBySha = { [sha]: [phase2Success] };
  const p2 = await invoke(makeGithub(p2Opts));
  assert.deepEqual(p2.failures, []);
  const p2Blocked = await invoke(makeGithub({
    ...p2Opts,
    reviewsByPr: { 42: [glReview, { user: { login: 'triager' }, state: 'CHANGES_REQUESTED' }] },
  }));
  assert.match(p2Blocked.failures[0], /@triager/);
  const stale = await invoke(makeGithub({ ...baseOpts, rules: phase2RulesYaml }), { stack: [[42, 'd'.repeat(40)]] });
  assert.match(stale.failures[0], /#42 head changed/);

  // gl-supersede swaps GL/approved -> GL/superseded on push/opt-out/demote/revert.
  const supScript = labelWf.split('\n  gl-supersede:')[1].split('script: |\n')[1].split(/\n(?= {0,10}\S)/)[0];
  const runSupersede = new ((async () => {}).constructor)('context', 'github', 'core', 'process', 'require', supScript);
  const supGh = makeGithub({ prs: { 42: pr } });
  await runSupersede(
    { repo, payload: { pull_request: pr, action: 'synchronize' } }, supGh, { warning() {} },
    { env: { GITHUB_WORKSPACE: workspace } }, require,
  );
  assert.deepEqual(supGh.writes, [['removeLabel', 42, GL_LABELS.approved], ['addLabels', 42, [GL_LABELS.superseded]]]);
  const delayed = makeGithub(baseOpts);
  await runSupersede({ repo, payload: { pull_request: pr, action: 'synchronize' } }, delayed, { warning() {} },
    { env: { GITHUB_WORKSPACE: workspace } }, require);
  assert.deepEqual(delayed.writes, []);
});
