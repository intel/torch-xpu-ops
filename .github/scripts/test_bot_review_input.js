// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { upperContext, reviewInput, reviewed } = require('./bot_review_input');

test('only the newest bot-review status can deduplicate, and only with a verified creator', async () => {
  const pr = pull(1);
  const trusted = { context: 'bot-review', creator: { login: 'torchxpubot' }, target_url: 'https://job#input-1-key' };
  for (const [latest, expected] of [[trusted, true], [{ ...trusted, creator: undefined }, false],
    [{ ...trusted, creator: { login: 'other' } }, false], [{ ...trusted, target_url: 'https://other' }, false]]) {
    const pages = [];
    const github = { rest: { repos: { listCommitStatusesForRef: async ({ ref, per_page, page }) => {
      assert.equal(ref, pr.head.sha);
      assert.equal(per_page, 100);
      pages.push(page);
      assert.ok(page <= 2);
      return { data: page === 1 ? Array(100).fill({ context: 'ci' }) : [latest, ...Array(99).fill(trusted)] };
    } } } };
    assert.equal(Boolean(await reviewed(github, {}, pr, 'key')), expected);
    assert.deepEqual(pages, [1, 2]);
  }
});

function pull(number) {
  const body = 'Stack from [ghstack](https://github.com/ezyang/ghstack/tree/0.18.0) (oldest at bottom):\n' +
    [5, 4, 3, 2, 1].map(n => `* ${n === number ? '__->__ ' : ''}#${n}`).join('\n');
  return { number, body, state: 'open', user: { id: 7 },
    head: { sha: `h${number}`, repo: { id: 1 } }, base: { sha: `b${number - 1}`, repo: { id: 1 } } };
}

test('fingerprint tracks head, normalized description and selected human evidence', async () => {
  const comments = [];
  const github = { paginate: async () => comments, rest: { issues: {}, repos: {
    getCollaboratorPermissionLevel: async ({ username }) => ({ data: { role_name: username === 'lead' ? 'maintain' : 'read' } }),
  } } };
  const pr = pull(1);
  const snapshot = () => reviewInput(github, {}, pr);
  const initial = await snapshot();
  assert.match(initial.fingerprint, /^[a-f0-9]{64}$/);
  pr.body = pr.body.replace('* #5\n', '').replaceAll('\n', '\r\n') + '\r\n\r\n';
  const add = (login, type, body = 'Review evidence: 2 ms') => comments.push({ id: comments.length, user: { login, type }, body });
  add('lead', 'Bot');
  add('torchxpubot', 'User');
  add('visitor', 'User');
  add('lead', 'User', 'thanks');
  assert.deepEqual(await snapshot(), initial);
  pr.body += 'Benchmark: 1 ms';
  const edited = await snapshot();
  assert.notEqual(edited.fingerprint, initial.fingerprint);
  add('lead', 'User');
  const reviewed = await snapshot();
  assert.deepEqual(reviewed.feedback, [{ id: 4, username: 'lead', text: '2 ms' }]);
  assert.notEqual(reviewed.fingerprint, edited.fingerprint);
  comments.at(-1).body += ' median';
  assert.notEqual((await snapshot()).fingerprint, reviewed.fingerprint);
  comments.pop();
  pr.head.sha = 'new';
  assert.notEqual((await snapshot()).fingerprint, edited.fingerprint);
});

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
