// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const fs = require('node:fs');
const { test } = require('node:test');

const {
  parseMergeRules, classifyComplexity, isBotUser, isMaintainer, formatDescription,
} = require('./bot_merge_auth');

const rulesYaml = fs.readFileSync(`${__dirname}/../merge_rules.yaml`, 'utf8');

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
