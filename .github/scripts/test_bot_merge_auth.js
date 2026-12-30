// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const fs = require('node:fs');
const { test } = require('node:test');

const {
  BOT_REVIEW_MARKER, parseMergeRules, classifyComplexity,
  isBotUser, isBotReview, canApprove, canBlockChangesRequested, hasValidBotApproval,
} = require('./bot_merge_auth');

const rulesYaml = fs.readFileSync(`${__dirname}/../merge_rules.yaml`, 'utf8');
const sha = 'a'.repeat(40);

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
