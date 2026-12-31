// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const test = require('node:test');
const assert = require('node:assert/strict');
const { sample, verify, patches } = require('./bot_review_sample');
const before = '2026-01-01T00:00:00Z';
const firstHuman = '2026-01-02T00:00:00Z';
const after = '2026-01-03T00:00:00Z';
const base = 'a'.repeat(40), revision = 'b'.repeat(40), finalRevision = 'c'.repeat(40);
const snapshot = { base, revision, captured: before, title: 'original', body: 'benchmark' };
const evidence = { revision, created: before, updated: before, text: 'timing' };
const archive = ['merged', 'revised', 'reverted', 'merged'].map((group, i) => ({
  group, pr: i + 1, firstHuman, finalRevision, body: 'LEAK',
  snapshots: [{ ...snapshot, captured: after, revision: finalRevision, body: 'LEAK' }, snapshot],
  evidence: [evidence, { ...evidence, updated: after, text: 'LEAK' },
    { ...evidence, revision: finalRevision, text: 'LEAK' },
    { ...evidence, created: firstHuman, updated: firstHuman, text: 'LEAK' }],
}));
const load = (from, to) => {
  assert.deepEqual([from, to], [base, revision]);
  return [{ filename: 'x', status: 'added', patch: '@@ -0,0 +1 @@\n+x' }];
};

test('stratified sampling excludes later edits, discussion, fixes and final metadata', () => {
  const manifest = sample(archive, 1, load);
  assert.deepEqual(manifest.cases.map(c => c.pr), [1, 3, 2]);
  assert.deepEqual(manifest.cases[0].input.evidence, ['timing']);
  assert.doesNotMatch(JSON.stringify(manifest), /LEAK|cccccccc/);
  assert.deepEqual(sample([...archive].reverse(), 1, load), manifest);
  manifest.cases[0].input.title = 'changed';
  assert.throws(() => verify(manifest), /digest/);
  for (const invalid of [{ snapshots: [] }, { firstHuman: before }, { finalRevision: revision },
    { snapshots: [snapshot, snapshot] }, { snapshots: [{ ...snapshot, base: 'main' }] }]) {
    assert.throws(() => sample([{ ...archive[1], ...invalid }], 1, load));
  }
});

test('read patches from local objects without checking out either tree', () => {
  const git = (...args) => require('node:child_process').execFileSync('git', args, { encoding: 'utf8' }).trim();
  const tree = git('rev-parse', 'HEAD:.github/ISSUE_TEMPLATE');
  const empty = git('hash-object', '-t', 'tree', '/dev/null');
  assert.ok(patches(empty, tree).some(f => f.filename === 'bot-review-feedback.yml' && f.patch.includes('+name: Bot Review Feedback')));
});
