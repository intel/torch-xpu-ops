// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const fs = require('node:fs');
const { test } = require('node:test');

const {
  BOT_REVIEW_MARKER, GL_LABELS, greenlightMarker, parseMergeRules, greenlightRequiredApprovals,
  isBotUser, isBotReview, canApprove, canBlockChangesRequested,
  checkGreenlightEligibility, hasValidGreenlightApproval,
} = require('./bot_merge_auth');

const rulesYaml = fs.readFileSync(`${__dirname}/../merge_rules.yaml`, 'utf8');
const sha = 'a'.repeat(40);
const success = { context: 'bot-review', state: 'success', creator: { login: 'torchxpubot' }, description: 'No blocking issues GL review 77' };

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
  const f = (filename, additions = 5, deletions = 2, extra = {}) => ({ filename, additions, deletions, ...extra });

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
  for (const description of ['No blocking issues', 'No blocking issues GL review 78']) {
    assert.equal(hasValidGreenlightApproval(pr, [glReview], [{ ...success, description }, success]), false);
  }
});
