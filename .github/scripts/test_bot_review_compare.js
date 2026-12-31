// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const test = require('node:test');
const assert = require('node:assert/strict');
const { digest } = require('./bot_review_sample');
const { compare } = require('./bot_review_compare');
const { replay } = require('./bot_review_replay');

const revision = 'b'.repeat(40);
const cases = ['reverted', 'revised', 'merged'].map((group, i) => ({
  pr: i + 1, group, cutoff: '2026-01-02T00:00:00Z', input: { revision, base: 'a'.repeat(40),
    title: 'PR', body: '', captured: '2026-01-01T00:00:00Z', evidence: [],
    files: [{ filename: 'x', status: 'added', patch: '@@ -0,0 +1 @@\n+x' }] },
}));
const id = digest(cases), sample = { cases, id };
const clean = { run: id, revision, policy: 'old', pr: 1, attempt: 1, verdict: 'ready_for_human_review',
  reason: 'OK', findings: [], costUsd: 0.1, latencyMs: 100, gl: { status: 'LAND', trivial_class: 'docs' } };
const block = { ...clean, policy: 'new', verdict: 'changes_requested', reason: 'bad',
  findings: [{ severity: 'blocking', message: 'bad' }], gl: { status: 'NO_LAND' } };
const old = { manifest: id, policy: 'old', rows: [clean, clean, { ...clean, pr: 2, latencyMs: 300 },
  { ...clean, pr: 3, verdict: null, gl: undefined, costUsd: null, latencyMs: null }] };
const next = { manifest: id, policy: 'new', rows: [block, { ...block, pr: 2, gl: undefined }] };
const judgments = [{ pr: 1, revision, note: 'Verified regression', blockers: 1, humanGL: 'NO_LAND',
  expectedGL: 'NO_LAND', scores: { old: { missed: 1, falsePositives: 0 }, new: { missed: 0, falsePositives: 0 } } },
{ pr: 2, revision, note: 'Human objection not substantiated', humanGL: 'NO_LAND',
  scores: { new: { falsePositives: 1 } } }];

test('paired report separates disagreement, adjudication, missing data and retry billing', () => {
  const report = compare(sample, old, next, judgments);
  assert.equal(report.sample, 3);
  assert.equal(report.paired, 2);
  assert.equal(report.transitions['ready_for_human_review -> changes_requested'], 2);
  assert.equal(report.old.invalid, 1);
  assert.equal(report.next.missingRows, 1);
  assert.equal(report.old.costUsd.total, 0.2);
  assert.equal(report.old.latencyMs.mean, 200);
  assert.deepEqual(report.old.missed, { total: 1, n: 1, missing: 1, mean: 1, blockers: 1 });
  assert.equal(report.next.falsePositives.total, 1);
  assert.equal(report.next.falsePositives.findings, 2);
  assert.equal(report.next.gl.coverage.mean, 0.5);
  assert.equal(report.old.gl.humanDisagreement.total, 2);
  assert.deepEqual(report.old.gl.falseLand, { total: 1, n: 1, missing: 1, mean: 1 });
  assert.equal(report.old.gl.revertsByClass.docs.mean, 0.5);
  assert.equal(report.next.gl.falseLand.mean, null);
  assert.equal(compare(sample, old, next).old.missed.mean, null);
});

test('reject changed samples, revisions, duplicate adjudication and impossible scores', () => {
  assert.throws(() => compare(sample, old, { ...next, manifest: 'other' }));
  assert.throws(() => compare(sample, old, { ...next, rows: [{ ...block, revision: 'd'.repeat(40) }] }));
  assert.throws(() => compare(sample, old, next, judgments.concat(judgments)));
  assert.throws(() => compare(sample, old, next, [{ ...judgments[0], blockers: 0 }]));
});

test('compare two mock replays without treating unadjudicated transitions as errors', async () => {
  const run = (instructions, blocking) => replay(sample, { model: 'mock', instructions }, async (_, system, data) => ({
    text: data.review ? JSON.stringify({ summary: 'review', verdict: blocking ? block.verdict : clean.verdict,
      findings: blocking ? block.findings : [] }) : `BOT_VERDICT: ${blocking ? 'request_changes' : 'approve'}`,
  }));
  const report = compare(sample, await run('old', false), await run('new', true));
  assert.equal(report.paired, 3);
  assert.equal(report.transitions['ready_for_human_review -> changes_requested'], 3);
  assert.equal(report.old.missed.missing, 3);
  assert.equal(report.next.falsePositives.n, 0);
  assert.equal(report.next.gl.coverage.total, 0);
  assert.equal(report.next.costUsd.mean, null);
});
