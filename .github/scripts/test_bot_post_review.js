// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const { test } = require('node:test');
const postReview = require('./bot_post_review');
const { foldDetails, parseGate } = require('./fold_details');

const sha = 'a'.repeat(40);
const markdown = 'VERDICT: Fix overflow.\nGATE: changes_requested\n\nUse int64. Rename size. Add a test.';
const finding = { path: 'a.cpp', line: 11, side: 'RIGHT', severity: 'blocking', message: 'Use int64.' };
const files = [{ filename: 'a.cpp', patch: '@@ -9,2 +10,2 @@\n ctx\n-old\n+new\n\\ No newline at end of file\n@@ -40 +41 @@\n-x\n+y' }];

async function publish(findings, { errors = [], head = sha, result = markdown, diffError = false, labels = [] } = {}) {
  const calls = [];
  const github = {
    paginate: async (method, params) => {
      assert.equal(method, github.rest.pulls.listFiles);
      assert.equal(params.pull_number, 42);
      if (diffError) throw new Error('diff unavailable');
      return files;
    },
    rest: {
      pulls: {
        listFiles: () => {},
        createReview: async request => {
          calls.push(request);
          if (errors.length) throw Object.assign(new Error('review failed'), { status: errors.shift() });
        },
      },
      issues: { createComment: async request => calls.push(request) },
    },
  };
  const text = findings === undefined ? result :
    [result, '', '<!-- bot:findings -->', '```json', JSON.stringify(findings), '```'].join('\n');
  await postReview(github, { warning() {} }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha, pr: { state: 'open', head: { sha: head }, labels },
    gate: parseGate(text), text, render: foldDetails,
  });
  return calls;
}

test('one COMMENT on the reviewed SHA with validated additions and deletions only', async () => {
  const calls = await publish([
    finding, finding, null, { ...finding, side: 'constructor' }, { ...finding, line: '11' },
    { ...finding, line: 10 }, { ...finding, line: 12 }, { ...finding, path: 'other.cpp' },
    { ...finding, side: 'LEFT', line: 40, severity: 'non-blocking', message: 'Rename size.' },
  ]);
  assert.equal(calls.length, 1);
  const [review] = calls;
  assert.equal(review.event, 'COMMENT');
  assert.equal(review.commit_id, sha);
  assert.equal(review.body, foldDetails(markdown));
  assert.deepEqual(review.comments.map(c => [c.path, c.side, c.line]), [['a.cpp', 'RIGHT', 11], ['a.cpp', 'LEFT', 40]]);
  assert.match(review.comments[0].body, /^\*\*Blocking:\*\* Use int64/);
  assert.match(review.comments[1].body, /^<details>.*Rename size.*<\/details>$/s);
});

test('no anchors, missing patches, malformed JSON and diff failures preserve Markdown', async () => {
  for (const calls of [await publish(), await publish([]), await publish([{ ...finding, path: 'missing' }]),
    await publish([finding], { diffError: true }),
    await publish(undefined, { result: markdown + '\n<!-- bot:findings -->\n```json\n{bad\n```' })]) {
    assert.equal(calls.length, 1);
    assert.equal(calls[0].event, 'COMMENT');
    assert.equal(calls[0].comments, undefined);
    assert.equal(calls[0].body, foldDetails(markdown));
  }
  const [clean] = await publish([], { result: 'VERDICT: Good.\nGATE: ready_for_human_review' });
  assert.equal(clean.event, 'COMMENT');
});

test('422 retries without anchors, then falls back to a conversation comment', async () => {
  const calls = await publish([finding], { errors: [422, 422] });
  assert.deepEqual(calls.map(c => c.event), ['COMMENT', 'COMMENT', undefined]);
  assert.equal(calls[1].comments, undefined);
  assert.equal(calls[2].issue_number, 42);
  for (const call of calls) assert.equal(call.body, foldDetails(markdown));
  await assert.rejects(publish([finding], { errors: [403] }), { status: 403 });
});

test('duplicate messages keep the blocking severity in either order', async () => {
  const suggestion = { ...finding, severity: 'non-blocking', message: ` ${finding.message}\n` };
  for (const findings of [[suggestion, finding], [finding, suggestion]]) {
    const [review] = await publish(findings);
    assert.deepEqual(review.comments.map(c => c.body), ['**Blocking:** Use int64.']);
  }
});

test('blocking findings take priority at the inline comment limit', async () => {
  const suggestions = Array.from({ length: 30 }, (_, i) => ({
    ...finding, severity: 'non-blocking', message: `Suggestion ${i}`,
  }));
  const [review] = await publish([...suggestions, finding]);
  assert.equal(review.comments.length, 30);
  assert.match(review.comments[0].body, /^\*\*Blocking:/);
  assert.match(review.comments[29].body, /Suggestion 28/);
});

test('malformed trailers stay out of the review without stripping marker references', async () => {
  for (const block of ['```json\n[', '```\n[]\n```', '```json\n[]\n```\nextra']) {
    const [review] = await publish(undefined, { result: `${markdown}\n<!-- bot:findings -->\n${block}` });
    assert.equal(review.body, foldDetails(markdown));
    assert.equal(review.comments, undefined);
  }
  const result = markdown + '\nMention <!-- bot:findings --> in the docs.';
  const [review] = await publish(undefined, { result });
  assert.equal(review.body, foldDetails(result));
});

test('stale, opted-out and incomplete results never create inline threads', async () => {
  for (const options of [{ head: 'b'.repeat(40) }, { labels: [{ name: 'no automated review' }] }, { result: 'No verdict' }]) {
    const [comment] = await publish([finding], options);
    assert.equal(comment.issue_number, 42);
    assert.equal(comment.comments, undefined);
  }
});
