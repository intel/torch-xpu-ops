// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { upperContext } = require('./bot_review_input');

function pull(number) {
  const body = 'Stack from [ghstack](https://github.com/ezyang/ghstack/tree/0.18.0) (oldest at bottom):\n' +
    [5, 4, 3, 2, 1].map(n => `* ${n === number ? '__->__ ' : ''}#${n}`).join('\n');
  return { number, body, state: 'open', user: { id: 7 },
    head: { sha: `h${number}`, repo: { id: 1 } }, base: { sha: `b${number - 1}`, repo: { id: 1 } } };
}

test('upper stack uses reciprocal links and matching trees; comparisons pinned and bounded', async () => {
  const calls = [];
  const github = { rest: {
    pulls: { get: async ({ pull_number }) => ({ data: pull(pull_number) }) },
    git: { getCommit: async ({ commit_sha }) => ({ data: { tree: { sha: commit_sha.slice(1) } } }) },
    repos: { compareCommitsWithBasehead: async ({ basehead }) => {
      calls.push(basehead);
      return { data: { merge_base_commit: { sha: basehead.split('...')[0] }, files: [
        { filename: 'caller', patch: '+helper();' }, ...Array(20).fill({ filename: 'big', patch: '+'.repeat(50000) }),
      ] } };
    } },
  } };
  const upper = await upperContext(github, {}, {}, pull(1));
  assert.deepEqual(calls, ['b1...h2', 'b2...h3', 'b3...h4']);
  assert.equal(upper[0].patches[0].patch, '+helper();');
  assert.ok(Buffer.byteLength(JSON.stringify(upper)) < 37000);
  for (const change of [{ body: '' }, { user: { id: 9 } }, { state: 'closed' }, pull(3),
    { base: pull(4).base }, { head: { repo: { id: 9 } } }]) {
    github.rest.pulls.get = async () => ({ data: { ...pull(2), ...change } });
    assert.deepEqual(await upperContext(github, {}, {}, pull(1)), []);
  }
  github.rest.pulls.get = async () => { throw new Error('offline'); };
  assert.deepEqual(await upperContext(github, { warning() {} }, {}, pull(1)), []);
  assert.deepEqual(await upperContext(github, {}, {}, pull(5)), []);
  assert.equal(calls.length, 3);
});
