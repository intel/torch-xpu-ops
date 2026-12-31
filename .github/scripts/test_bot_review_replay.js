// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const test = require('node:test');
const assert = require('node:assert/strict');
const { replay } = require('./bot_review_replay');
const { sample } = require('./bot_review_sample');

const manifest = sample([{ pr: 42, firstHuman: '2026-01-02T00:00:00Z', group: 'reverted',
  snapshots: [{ base: 'a'.repeat(40), revision: 'b'.repeat(40), title: 'title', body: 'frozen',
    captured: '2026-01-01T00:00:00Z' }] }], 1,
() => [{ filename: 'x', status: 'added', patch: '@@ -0,0 +1 @@\n+oops' }]);
const config = { model: 'test', instructions: 'old', usdPerMillion: { input: 1, output: 2 } };

test('only two tool-free model requests per policy with identical frozen evidence', async t => {
  const requests = [];
  const original = process.env;
  process.env = { AWS_REGION: 'us-east-1', AWS_BEARER_TOKEN_BEDROCK: 'mock' };
  t.after(() => { process.env = original; });
  t.mock.method(global, 'fetch', async (url, options) => {
    assert.equal(url, 'https://bedrock-runtime.us-east-1.amazonaws.com/model/test/converse');
    assert.equal(options.redirect, 'error');
    const data = JSON.parse(options.body);
    assert.deepEqual(Object.keys(data), ['system', 'messages']);
    assert.doesNotMatch(options.body, /reverted|bbbbbbbb|firstHuman|cutoff/);
    requests.push(data.messages);
    const text = requests.length % 2 ? 'bad\nBOT_VERDICT: request_changes' : JSON.stringify({
      summary: 'bad', verdict: 'changes_requested', findings: [{ severity: 'blocking', message: 'oops', path: 'x', line: 1 }],
      greenlight: { status: 'NO_LAND' },
    });
    return Response.json({ stopReason: 'end_turn', output: { message: { content: [{ text }] } },
      usage: { inputTokens: 100, outputTokens: 50 } });
  });
  const old = await replay(manifest, config);
  const next = await replay(manifest, { ...config, instructions: 'new' });
  assert.equal(requests.length, 4);
  assert.deepEqual(requests[0], requests[2]);
  assert.match(JSON.stringify(requests[0]), /\[line 1\] \+oops/);
  assert.equal(old.manifest, next.manifest);
  assert.notEqual(old.policy, next.policy);
  assert.equal(old.rows[0].costUsd, 0.0004);
  assert.equal(old.rows[0].gl.status, 'NO_LAND');
  assert.equal(old.rows[0].findings[0].line, 1);
  await assert.rejects(replay({ ...manifest, id: 'changed' }, config), /digest/);
  assert.equal(requests.length, 4);
});

test('invalid output is not a clean review and absent billing is not free', async () => {
  const { rows } = await replay(manifest, config, async () => ({ text: 'invalid' }));
  assert.equal(rows[0].verdict, null);
  assert.equal(rows[0].costUsd, null);
  assert.equal(rows[0].reason, 'schema_invalid');
});
