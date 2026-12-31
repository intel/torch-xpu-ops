// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const test = require('node:test');
const assert = require('node:assert/strict');
const { decision, history } = require('./bot_review_history');

test('decision history retains separate runs and revisions but replaces retries', () => {
  const env = { PR: '12', REVISION: 'a'.repeat(40), GITHUB_SHA: 'b'.repeat(40),
    GITHUB_RUN_ID: '9', GITHUB_RUN_ATTEMPT: '1' };
  const failed = decision(env, { verdict: null, status: 'schema_invalid' });
  assert.equal(failed.costUsd, null);
  assert.equal(failed.reason, 'schema_invalid');
  assert.ok(!('gl' in failed));
  const gl = { status: 'LAND', mode: 'shadow', trivial_class: 'docs' };
  const retry = decision({ ...env, GITHUB_RUN_ATTEMPT: '2' }, {
    verdict: 'ready_for_human_review', summary: 'Clean', greenlight: gl,
  }, { measured_cost_usd: 0, duration_ms: 800 });
  assert.deepEqual(retry.gl, gl);
  assert.equal(retry.costUsd, 0);
  assert.equal(retry.latencyMs, 800);
  const next = { ...failed, run: '10' };
  const changed = { ...failed, revision: 'c'.repeat(40) };
  assert.deepEqual(history([retry, failed, retry, next, changed]), [retry, next, changed]);
  assert.throws(() => history([retry, { ...retry, reason: 'different' }]));
  for (const invalid of [{ gl: { status: 'maybe' } }, { latencyMs: -1 }, { revision: 'main' }, { attempt: 0 }]) {
    assert.throws(() => history([{ ...retry, ...invalid }]));
  }
});
