// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { test } = require('node:test');

const {
  BOT_REVIEW_MARKER, parseMergeRules, classifyComplexity,
  isBotUser, isBotReview, canApprove, canBlockChangesRequested, hasValidBotApproval,
  evaluatePullRequest, evaluateStack,
} = require('./bot_merge_auth');

const rulesYaml = fs.readFileSync(`${__dirname}/../merge_rules.yaml`, 'utf8');
const phaseBRulesYaml = rulesYaml.replace(/^low_complexity_required_approvals: 2$/m, 'low_complexity_required_approvals: 1');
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
          if (typeof r === 'string') {
            return { data: { role_name: r, permission: r === 'maintain' ? 'write' : r === 'triage' ? 'read' : r } };
          }
          return { data: r || { role_name: 'read', permission: 'read' } };
        },
        getCombinedStatusForRef: async ({ ref }) => ({ data: { statuses: statusesBySha[ref] || [] } }),
      },
      issues: { createComment: async ({ issue_number, body }) => writes.push(['comment', issue_number, body]) },
    },
  };
}

test('parseMergeRules parses repo merge_rules.yaml and fails closed on omitted or malformed values', () => {
  const rules = parseMergeRules(rulesYaml);
  assert.equal(rules.defaultRequiredApprovals, 2);
  // Phase A rollout starts in report-only mode (2 approvals even for low-complexity PRs).
  assert.equal(rules.lowComplexityRequiredApprovals, 2);
  assert.equal(rules.lowComplexityMaxLoc, 200);
  assert.ok(rules.forceMergeAllowlist.has('eikanwang'));
  assert.deepEqual(rules.lowComplexityPaths, ['README.md', 'docs/**/*.md']);
  assert.ok(rules.sensitivePaths.includes('src/**'));
  assert.ok(rules.sensitivePaths.includes('**/SECURITY.md'));

  // Explicit Phase B config lowers low_complexity_required_approvals to 1.
  const phaseB = parseMergeRules('default_required_approvals: 2\nlow_complexity_required_approvals: 1\n');
  assert.equal(phaseB.lowComplexityRequiredApprovals, 1);

  // Malformed, omitted, or lowered values fail closed to 2.
  const bad = parseMergeRules('default_required_approvals: 1\nlow_complexity_max_loc: -5\n');
  assert.equal(bad.defaultRequiredApprovals, 2);
  assert.equal(bad.lowComplexityRequiredApprovals, 2);
  assert.equal(bad.lowComplexityMaxLoc, 200);
  assert.deepEqual(bad.lowComplexityPaths, []);
  assert.ok(bad.sensitivePaths.includes('**/CLAUDE.md'));
});

test('classifyComplexity allows only narrow docs paths and rejects policy files, skip lists, renames and truncation', () => {
  const rules = parseMergeRules(rulesYaml);
  const f = (filename, additions = 5, deletions = 2, extra = {}) => ({ filename, additions, deletions, ...extra });

  assert.equal(classifyComplexity([f('README.md')], 1, rules).tier, 'low');
  assert.equal(classifyComplexity([f('docs/guide.md'), f('docs/nested/sub/intro.md')], 2, rules).tier, 'low');
  assert.equal(classifyComplexity([f('README.md', 100, 100)], 1, rules).tier, 'low');

  for (const [label, files, expected] of [
    ['CLAUDE.md', [f('CLAUDE.md')], 1],
    ['AGENTS.md', [f('AGENTS.md')], 1],
    ['SECURITY.md', [f('SECURITY.md')], 1],
    ['CONTRIBUTING.md', [f('CONTRIBUTING.md')], 1],
    ['CODE_OF_CONDUCT.md', [f('CODE_OF_CONDUCT.md')], 1],
    ['policy file inside docs', [f('docs/SECURITY.md')], 1],
    ['agent guide inside docs', [f('docs/sub/CLAUDE.md')], 1],
    ['nested .claude skill inside docs', [f('docs/.claude/skills/x/SKILL.md')], 1],
    ['nested .claude agent inside docs', [f('docs/.claude/agents/a.md')], 1],
    ['nested .github inside docs', [f('docs/.github/copilot-instructions.md')], 1],
    ['nested .ci inside docs', [f('docs/.ci/README.md')], 1],
    ['REVIEW.md inside docs', [f('docs/REVIEW.md')], 1],
    ['SKILL.md inside docs', [f('docs/sub/SKILL.md')], 1],
    ['non-md asset inside docs', [f('docs/torch_xpu_ops.jpg')], 1],
    ['skip list common', [f('test/xpu/skip_list_common.py')], 1],
    ['skip list extended', [f('test/xpu/extended/skip_list_win_bmg.py')], 1],
    ['cpp kernel', [f('src/ATen/native/xpu/Foo.cpp')], 1],
    ['workflow', [f('.github/workflows/bot.yml')], 1],
    ['github md', [f('.github/torchxpubot.md')], 1],
    ['skill md', [f('.claude/skills/pr-review/SKILL.md')], 1],
    ['cmake', [f('test/sycl/CMakeLists.txt')], 1],
    ['rename from src', [f('docs/foo.md', 1, 1, { previous_filename: 'src/foo.cpp' })], 1],
    ['rename from policy md', [f('docs/foo.md', 1, 1, { previous_filename: 'CLAUDE.md' })], 1],
    ['loc > 200', [f('README.md', 150, 51)], 1],
    ['truncated file list', [f('README.md')], 2],
    ['empty files', [], 0],
    ['path traversal', [f('docs/../README.md')], 1],
    ['backslash path', [f('docs\\guide.md')], 1],
  ]) {
    assert.equal(classifyComplexity(files, expected, rules).tier, 'default', label);
  }
});

test('role helpers separate approver eligibility from change-request blocking', () => {
  assert.ok(isBotUser({ login: 'torchxpubot' }) && isBotUser({ login: 'dep[bot]' }) && isBotUser({ login: 'ci', type: 'Bot' }));
  assert.ok(!isBotUser({ login: 'alice', type: 'User' }));

  assert.ok(isBotReview({ user: { login: 'torchxpubot' }, body: `${BOT_REVIEW_MARKER}\nok` }));
  assert.ok(!isBotReview({ user: { login: 'torchxpubot' }, body: '**Bot review: legacy**' }));
  assert.ok(!isBotReview({ user: { login: 'alice' }, body: `${BOT_REVIEW_MARKER}\nok` }));

  for (const role of ['write', 'maintain', 'admin', { role_name: 'maintain', permission: 'write' }]) {
    assert.ok(canApprove(role), `canApprove ${JSON.stringify(role)}`);
    assert.ok(canBlockChangesRequested(role), `canBlock ${JSON.stringify(role)}`);
  }
  // Triage and unknown permissions cannot approve, but must block on CHANGES_REQUESTED.
  for (const role of ['triage', { role_name: 'triage', permission: 'read' }, 'unknown']) {
    assert.ok(!canApprove(role), `!canApprove ${JSON.stringify(role)}`);
    assert.ok(canBlockChangesRequested(role), `canBlock ${JSON.stringify(role)}`);
  }
  for (const role of ['read', 'none', { role_name: 'read', permission: 'read' }]) {
    assert.ok(!canApprove(role));
    assert.ok(!canBlockChangesRequested(role));
  }
});

test('hasValidBotApproval requires active marked bot approval + status on current head without opt-out or in-progress', () => {
  const pr = {
    state: 'open', draft: false, user: { login: 'author', type: 'User' },
    head: { sha }, labels: [{ name: 'ready for review' }],
  };
  const okReview = { user: { login: 'torchxpubot' }, body: `${BOT_REVIEW_MARKER}\nok`, commit_id: sha, state: 'APPROVED' };
  const okStatus = [{ context: 'bot-review', state: 'success' }];

  assert.equal(hasValidBotApproval(pr, [okReview], okStatus), true);
  assert.equal(hasValidBotApproval({ ...pr, labels: [{ name: 'no automated review' }] }, [okReview], okStatus), false);
  assert.equal(hasValidBotApproval({ ...pr, labels: [{ name: 'in progress' }] }, [okReview], okStatus), false);
  assert.equal(hasValidBotApproval({ ...pr, draft: true }, [okReview], okStatus), false);
  assert.equal(hasValidBotApproval({ ...pr, user: { login: 'torchxpubot', type: 'User' } }, [okReview], okStatus), false);
  assert.equal(hasValidBotApproval(pr, [{ ...okReview, state: 'DISMISSED' }], okStatus), false);
  assert.equal(hasValidBotApproval(pr, [{ ...okReview, commit_id: 'b'.repeat(40) }], okStatus), false);
  assert.equal(hasValidBotApproval(pr, [{ ...okReview, body: 'manual approve' }], okStatus), false);
  assert.equal(hasValidBotApproval(pr, [{ ...okReview, state: 'CHANGES_REQUESTED' }, okReview], okStatus), false);
  assert.equal(hasValidBotApproval(pr, [okReview], [{ context: 'bot-review', state: 'failure' }]), false);
  // Newest-first status history: a newer failure overrides an earlier success.
  assert.equal(hasValidBotApproval(pr, [okReview], [
    { context: 'bot-review', state: 'failure' },
    { context: 'bot-review', state: 'success' },
  ]), false);
  // When status creator is present, only torchxpubot is trusted.
  assert.equal(hasValidBotApproval(pr, [okReview], [
    { context: 'bot-review', state: 'success', creator: { login: 'other-bot' } },
  ]), false);
  assert.equal(hasValidBotApproval(pr, [okReview], [
    { context: 'bot-review', state: 'success', creator: { login: 'torchxpubot' } },
  ]), true);
});

test('ordinary PR rejects bot + 1 human approval and passes with 2 eligible human approvals', async () => {
  const pr = {
    number: 42, state: 'open', draft: false, user: { login: 'author' },
    head: { sha }, changed_files: 1, labels: [{ name: 'ready for review' }],
  };
  const files = [{ filename: 'src/ATen/native/xpu/Foo.cpp', additions: 10, deletions: 2 }];
  const roles = { torchxpubot: 'write', alice: 'write', bob: 'maintain', author: 'admin', triager: 'triage', 'dep[bot]': 'write' };
  const rules = parseMergeRules(phaseBRulesYaml);
  const core = { warning() {}, info() {} };

  const res1 = await evaluatePullRequest(makeGithub({
    prs: { 42: pr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [
      { user: { login: 'torchxpubot', type: 'User' }, body: `${BOT_REVIEW_MARKER}\nok`, commit_id: sha, state: 'APPROVED' },
      { user: { login: 'dep[bot]', type: 'Bot' }, state: 'APPROVED' },
      { user: { login: 'author', type: 'User' }, state: 'APPROVED' },
      { user: { login: 'triager', type: 'User' }, state: 'APPROVED' },
      { user: { login: 'alice', type: 'User' }, state: 'APPROVED' },
    ] },
    statusesBySha: { [sha]: [{ context: 'bot-review', state: 'success' }] },
  }), core, { ...repo, prNumber: 42, rules });
  assert.equal(res1.authorized, false);
  assert.deepEqual(res1.approvals, ['alice']);
  assert.equal(res1.required, 2);

  const res2 = await evaluatePullRequest(makeGithub({
    prs: { 42: pr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [
      { user: { login: 'torchxpubot' }, body: `${BOT_REVIEW_MARKER}\nok`, commit_id: sha, state: 'APPROVED' },
      { user: { login: 'alice' }, state: 'APPROVED' },
      { user: { login: 'bob' }, state: 'APPROVED' },
    ] },
  }), core, { ...repo, prNumber: 42, rules });
  assert.equal(res2.authorized, true);
  assert.deepEqual(res2.approvals, ['alice', 'bob']);
});

test('low-complexity docs PR enforces Phase A report-only default and Phase B valid bot approval checks', async () => {
  const basePr = {
    number: 42, state: 'open', draft: false, user: { login: 'author' },
    head: { sha }, changed_files: 1, labels: [{ name: 'ready for review' }],
  };
  const files = [{ filename: 'docs/guide.md', additions: 4, deletions: 2 }];
  const roles = { alice: 'write', bob: 'admin', torchxpubot: 'write' };
  const botOk = { user: { login: 'torchxpubot' }, body: `${BOT_REVIEW_MARKER}\nok`, commit_id: sha, state: 'APPROVED' };
  const statuses = { [sha]: [{ context: 'bot-review', state: 'success' }] };
  const infos = [];
  const core = { warning() {}, info: m => infos.push(m) };

  // Default repo merge_rules.yaml (Phase A report-only): classifies as low, still requires 2 approvals.
  const phaseA = await evaluatePullRequest(makeGithub({
    prs: { 42: basePr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [botOk, { user: { login: 'alice' }, state: 'APPROVED' }] },
    statusesBySha: statuses,
  }), core, { ...repo, prNumber: 42, rules: parseMergeRules(rulesYaml) });
  assert.equal(phaseA.complexity.tier, 'low');
  assert.equal(phaseA.botReviewClean, true);
  assert.equal(phaseA.required, 2);
  assert.equal(phaseA.authorized, false);
  assert.match(infos[0], /tier=low.*botReviewClean=true.*approvals=1\/2/);

  // Phase B (low_complexity_required_approvals: 1): passes with 1 human + active marked bot approval + status.
  const rulesB = parseMergeRules(phaseBRulesYaml);
  const phaseB = await evaluatePullRequest(makeGithub({
    prs: { 42: basePr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [botOk, { user: { login: 'alice' }, state: 'APPROVED' }] },
    statusesBySha: statuses,
  }), core, { ...repo, prNumber: 42, rules: rulesB });
  assert.equal(phaseB.authorized, true);
  assert.equal(phaseB.required, 1);

  // Opt-out (`no automated review`), `in progress`, dismissed bot approval, or stale commit SHA revert to 2 approvals.
  for (const [label, prOverride, reviewsOverride, statusOverride] of [
    ['opted out with stale success status', { labels: [{ name: 'no automated review' }] }, [botOk, { user: { login: 'alice' }, state: 'APPROVED' }], statuses],
    ['demoted to in progress', { labels: [{ name: 'in progress' }] }, [botOk, { user: { login: 'alice' }, state: 'APPROVED' }], statuses],
    ['bot approval dismissed', {}, [{ ...botOk, state: 'DISMISSED' }, { user: { login: 'alice' }, state: 'APPROVED' }], statuses],
    ['new push with old bot approval', { head: { sha: 'b'.repeat(40) } }, [botOk, { user: { login: 'alice' }, state: 'APPROVED' }], { ['b'.repeat(40)]: [{ context: 'bot-review', state: 'success' }] }],
    ['status failure', {}, [botOk, { user: { login: 'alice' }, state: 'APPROVED' }], { [sha]: [{ context: 'bot-review', state: 'failure' }] }],
  ]) {
    const res = await evaluatePullRequest(makeGithub({
      prs: { 42: { ...basePr, ...prOverride } }, filesByPr: { 42: files }, roles,
      reviewsByPr: { 42: reviewsOverride }, statusesBySha: statusOverride,
    }), core, { ...repo, prNumber: 42, rules: rulesB });
    assert.equal(res.botReviewClean, false, label);
    assert.equal(res.required, 2, label);
    assert.equal(res.authorized, false, label);
  }

  // Two eligible human approvals pass even without bot review.
  const twoHumans = await evaluatePullRequest(makeGithub({
    prs: { 42: basePr }, filesByPr: { 42: files }, roles,
    reviewsByPr: { 42: [{ user: { login: 'alice' }, state: 'APPROVED' }, { user: { login: 'bob' }, state: 'APPROVED' }] },
  }), core, { ...repo, prNumber: 42, rules: rulesB });
  assert.equal(twoHumans.authorized, true);
});

test('triage change requests, dismissals, permission failures, stack SHA checks, and config-driven messages fail closed', async () => {
  const sha2 = 'b'.repeat(40);
  const prs = {
    10: { number: 10, state: 'open', draft: false, user: { login: 'dev' }, head: { sha }, changed_files: 1, labels: [{ name: 'ready for review' }] },
    11: { number: 11, state: 'open', draft: false, user: { login: 'dev' }, head: { sha: sha2 }, changed_files: 1, labels: [{ name: 'ready for review' }] },
  };
  const filesByPr = {
    10: [{ filename: 'src/foo.cpp', additions: 5, deletions: 1 }],
    11: [{ filename: 'README.md', additions: 2, deletions: 0 }],
  };
  const rulesB = parseMergeRules(phaseBRulesYaml);
  const warnings = [];
  const core = { warning: m => warnings.push(m), info() {} };

  // Combined reproduction: triage CHANGES_REQUESTED blocks merge (aligned with bot_review_label.yml demote),
  // dismissed approval no longer counts, permission lookup failure fails closed, read outsider does not block.
  const fc = await evaluatePullRequest(makeGithub({
    prs, filesByPr,
    roles: { alice: 'write', bob: new Error('500'), carol: new Error('500'), triager: 'triage', outsider: 'read' },
    reviewsByPr: { 11: [
      { user: { login: 'alice' }, state: 'APPROVED' },
      { user: { login: 'alice' }, state: 'DISMISSED' },
      { user: { login: 'bob' }, state: 'APPROVED' },
      { user: { login: 'carol' }, state: 'CHANGES_REQUESTED' },
      { user: { login: 'triager' }, state: 'CHANGES_REQUESTED' },
      { user: { login: 'outsider' }, state: 'CHANGES_REQUESTED' },
    ] },
  }), core, { ...repo, prNumber: 11, rules: rulesB });
  assert.equal(fc.authorized, false);
  assert.deepEqual(fc.approvals, []);
  assert.deepEqual(fc.changesRequested, ['carol', 'triager']);
  assert.ok(warnings.length >= 2);

  // Stack checks: Phase B config lowers #11 to 1 with valid bot approval, #10 still needs 2 (or merge -f allowlist).
  const stackOpts = {
    prs, filesByPr, rules: phaseBRulesYaml,
    roles: { EikanWang: 'admin', alice: 'write', torchxpubot: 'write' },
    reviewsByPr: {
      10: [
        { user: { login: 'EikanWang' }, state: 'APPROVED' },
        { user: { login: 'torchxpubot' }, body: `${BOT_REVIEW_MARKER}\nok`, commit_id: sha, state: 'APPROVED' },
      ],
      11: [
        { user: { login: 'alice' }, state: 'APPROVED' },
        { user: { login: 'torchxpubot' }, body: `${BOT_REVIEW_MARKER}\nok`, commit_id: sha2, state: 'APPROVED' },
      ],
    },
    statusesBySha: { [sha2]: [{ context: 'bot-review', state: 'success' }] },
  };
  const normal = await evaluateStack(makeGithub(stackOpts), core, { ...repo, stack: [[10, sha], [11, sha2]], force: false, actor: 'EikanWang' });
  assert.deepEqual(normal.missing, ['#10: 1/2']);
  assert.match(normal.errors[0], /ordinary PRs need 2, low-complexity PRs in `\.github\/merge_rules\.yaml` need 1/);

  const forced = await evaluateStack(makeGithub(stackOpts), core, { ...repo, stack: [[10, sha], [11, sha2]], force: true, actor: 'eikanwang' });
  assert.deepEqual(forced.errors, []);

  // Phase A (report-only) error message reflects configured approval count (no hardcoded `need 1`).
  const phaseAStack = await evaluateStack(makeGithub({ ...stackOpts, rules: rulesYaml }), core, {
    ...repo, stack: [[11, sha2]], force: false, actor: 'alice',
  });
  assert.deepEqual(phaseAStack.missing, ['1/2']);
  assert.match(phaseAStack.errors[0], /at least 2 eligible human maintainer approvals are required/);
  assert.doesNotMatch(phaseAStack.errors[0], /need 1/);

  // Custom YAML approval count flows into error messages.
  const customRules = rulesYaml.replace(/^default_required_approvals: 2$/m, 'default_required_approvals: 3')
    .replace(/^low_complexity_required_approvals: 2$/m, 'low_complexity_required_approvals: 1');
  const customStack = await evaluateStack(makeGithub({ ...stackOpts, rules: customRules }), core, {
    ...repo, stack: [[10, sha]], force: false, actor: 'alice',
  });
  assert.match(customStack.errors[0], /ordinary PRs need 3, low-complexity PRs in `\.github\/merge_rules\.yaml` need 1/);

  // Stack aborts if any lower PR's head SHA changed, became draft, or closed mid-authorization.
  const movedHead = await evaluateStack(makeGithub(stackOpts), core, {
    ...repo, stack: [[10, 'c'.repeat(40)], [11, sha2]], force: true, actor: 'EikanWang',
  });
  assert.ok(movedHead.stale.length === 1);
  assert.match(movedHead.errors[0], /#10 head changed/);

  const draftStack = await evaluateStack(makeGithub({
    ...stackOpts, prs: { ...prs, 10: { ...prs[10], draft: true } },
  }), core, { ...repo, stack: [[10, sha], [11, sha2]], force: true, actor: 'EikanWang' });
  assert.match(draftStack.errors[0], /#10 is a draft/);

  const closedStack = await evaluateStack(makeGithub({
    ...stackOpts, prs: { ...prs, 11: { ...prs[11], state: 'closed' } },
  }), core, { ...repo, stack: [[10, sha], [11, sha2]], force: true, actor: 'EikanWang' });
  assert.match(closedStack.errors[0], /#11 is closed/);
});

test('bot.yml Check Reviews enforces bot_merge_auth.js end-to-end without extra status workflows', async () => {
  const workspace = path.resolve(__dirname, '../..');
  const botWf = fs.readFileSync(`${__dirname}/../workflows/bot.yml`, 'utf8');
  assert.ok(!fs.existsSync(`${__dirname}/../workflows/merge_authorization.yml`));
  assert.ok(!fs.existsSync(`${__dirname}/../workflows/merge_authorization_capture.yml`));
  assert.doesNotMatch(botWf, /merge_authorization\.yml/);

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

  // Ordinary PR with bot + 1 human fails and comments on PR.
  const pr = {
    number: 42, state: 'open', draft: false, user: { login: 'author' },
    head: { sha }, changed_files: 1, labels: [{ name: 'ready for review' }],
  };
  const ordinaryGh = makeGithub({
    prs: { 42: pr }, filesByPr: { 42: [{ filename: 'src/a.cpp', additions: 3, deletions: 1 }] },
    roles: { alice: 'write', torchxpubot: 'write' },
    reviewsByPr: { 42: [
      { user: { login: 'torchxpubot' }, body: `${BOT_REVIEW_MARKER}\nok`, commit_id: sha, state: 'APPROVED' },
      { user: { login: 'alice' }, state: 'APPROVED' },
    ] },
  });
  const ordinary = await invoke(ordinaryGh);
  assert.equal(ordinary.outputs.approved_by, JSON.stringify({ 42: ['alice'] }));
  assert.match(ordinary.failures[0], /Not enough approvals \(1\/2\)/);
  assert.ok(ordinaryGh.writes.some(([k, n]) => k === 'comment' && n === 42));

  // Combined low-complexity docs PR with opt-out + triage change request still fails even under Phase B config.
  const combinedGh = makeGithub({
    prs: { 42: { ...pr, labels: [{ name: 'no automated review' }] } },
    filesByPr: { 42: [{ filename: 'README.md', additions: 2, deletions: 0 }] },
    roles: { alice: 'write', triager: 'triage', torchxpubot: 'write' },
    reviewsByPr: { 42: [
      { user: { login: 'torchxpubot' }, body: `${BOT_REVIEW_MARKER}\nok`, commit_id: sha, state: 'APPROVED' },
      { user: { login: 'alice' }, state: 'APPROVED' },
      { user: { login: 'triager' }, state: 'CHANGES_REQUESTED' },
    ] },
    statusesBySha: { [sha]: [{ context: 'bot-review', state: 'success' }] },
    rules: phaseBRulesYaml,
  });
  const combined = await invoke(combinedGh);
  assert.match(combined.failures[0], /@triager/);
  assert.match(combined.failures[0], /Not enough approvals \(1\/2\)/);

  // Stale head SHA fails closed.
  const stale = await invoke(ordinaryGh, { stack: [[42, 'd'.repeat(40)]] });
  assert.match(stale.failures[0], /#42 head changed/);
});
