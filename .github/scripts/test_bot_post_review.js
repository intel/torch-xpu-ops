// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const { test } = require('node:test');
const postReview = require('./bot_post_review');
const { foldDetails, parseGate } = require('./fold_details');

const sha = 'a'.repeat(40);
const jobUrl = 'https://github.com/intel/torch-xpu-ops/actions/runs/123/job/456';
const markdown = 'VERDICT: Fix overflow.\nGATE: changes_requested\n\nUse int64. Rename size. Add a test.';
const finding = { path: 'a.cpp', line: 11, side: 'RIGHT', severity: 'blocking', message: 'Use int64.' };
const files = [{ filename: 'a.cpp', patch: '@@ -9,2 +10,2 @@\n ctx\n-old\n+new\n\\ No newline at end of file\n@@ -40 +41 @@\n-x\n+y' }];

const reviewBody = '<!-- bot:review -->\n' + foldDetails(markdown);

async function publish(findings, {
  errors = [], head = sha, result = markdown, diffError = false, labels = [], reviews = [], live = [], foldError,
} = {}) {
  const calls = [];
  const pr = { state: 'open', head: { sha: head }, labels };
  const github = {
    paginate: async (method, params) => {
      if (method === github.rest.pulls.listReviews) return reviews;
      assert.equal(method, github.rest.pulls.listFiles);
      assert.equal(params.pull_number, 42);
      if (diffError) throw new Error('diff unavailable');
      return files;
    },
    rest: {
      pulls: {
        get: async () => ({ data: { ...pr, ...live.shift() } }),
        listFiles: () => {},
        listReviews: () => {},
        updateReview: async request => {
          calls.push(request);
          if (request.review_id === foldError) throw new Error('fold failed');
        },
        createReview: async request => {
          calls.push(request);
          if (errors.length) throw Object.assign(new Error('review failed'), { status: errors.shift() });
          return { data: { id: 10 } };
        },
      },
      issues: { createComment: async request => calls.push(request) },
    },
  };
  const text = findings === undefined ? result :
    [result, '', '<!-- bot:findings -->', '```json', JSON.stringify(findings), '```'].join('\n');
  await postReview(github, { warning() {} }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha, pr,
    gate: parseGate(text), text, render: (body, stale) => (stale ? 'Stale: ' : '') + foldDetails(body), jobUrl,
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
  assert.equal(review.body, reviewBody);
  assert.deepEqual(review.comments.map(c => [c.path, c.side, c.line]), [['a.cpp', 'RIGHT', 11], ['a.cpp', 'LEFT', 40]]);
  assert.match(review.comments[0].body, /^\*\*Blocking:\*\* Use int64/);
  assert.match(review.comments[1].body, /^\*\*Non-blocking:\*\* Rename size\./);
  for (const { body, line } of review.comments) {
    const url = new URL(body.match(/\[Report this finding\]\(([^)]+)\)<\/sub>$/)[1]);
    assert.equal(url.origin + url.pathname, 'https://github.com/intel/torch-xpu-ops/issues/new');
    assert.deepEqual(Object.fromEntries(url.searchParams), {
      template: 'ai-pr-review-feedback.yml', title: '[AI PR review] intel/torch-xpu-ops#42',
      pr: 'https://github.com/intel/torch-xpu-ops/pull/42', commit: sha, run: jobUrl, finding: `a.cpp:${line}`,
    });
  }
});

test('suggestions show a short escaped headline and keep feedback outside the fold', async () => {
  const long = 'x'.repeat(151);
  const [review] = await publish(['Use `a < b`. Avoid overflow.', long].map(message => ({
    ...finding, severity: 'non-blocking', message,
  })));
  assert.match(review.comments[0].body, /^<details><summary>Non-blocking: Use <code>a &lt; b<\/code>\.<\/summary>\n\nAvoid overflow\.\n\n<\/details>\n\n<sub>/);
  assert.match(review.comments[1].body, /x{147}\.\.\.<\/summary>\n\nx{151}/);
});

test('no anchors, missing patches, malformed JSON and diff failures preserve Markdown', async () => {
  for (const calls of [await publish(), await publish([]), await publish([{ ...finding, path: 'missing' }]),
    await publish([finding], { diffError: true }),
    await publish(undefined, { result: markdown + '\n<!-- bot:findings -->\n```json\n{bad\n```' })]) {
    assert.equal(calls.length, 1);
    assert.equal(calls[0].event, 'COMMENT');
    assert.equal(calls[0].comments, undefined);
    assert.equal(calls[0].body, reviewBody);
  }
  const [clean] = await publish([], { result: 'VERDICT: Good.\nGATE: ready_for_human_review' });
  assert.equal(clean.event, 'COMMENT');
});

test('422 retries mixed findings with blocking anchors only before dropping all anchors', async () => {
  const findings = [finding, { ...finding, severity: 'non-blocking', message: 'Rename size.' }];
  const calls = await publish(findings, { errors: [422, 422] });
  assert.deepEqual(calls.map(c => c.comments?.length), [2, 1, undefined]);
  assert.deepEqual(calls[1].comments, [calls[0].comments[0]]);
  for (const call of calls) assert.equal(call.body, reviewBody);
});

test('422 retries without anchors, then falls back to a conversation comment', async () => {
  const calls = await publish([finding], { errors: [422, 422] });
  assert.deepEqual(calls.map(c => c.event), ['COMMENT', 'COMMENT', undefined]);
  assert.equal(calls[1].comments, undefined);
  assert.equal(calls[2].issue_number, 42);
  assert.deepEqual(calls.map(c => c.body), [reviewBody, reviewBody, foldDetails(markdown)]);
  await assert.rejects(publish([finding], { errors: [403] }), { status: 403 });
});

test('only fold earlier automated bot comments after a successful review', async () => {
  const old = { id: 1, user: { login: 'torchxpubot' }, state: 'COMMENTED', body: reviewBody };
  const reviews = [old, { ...old, id: 2, user: { login: 'human' } }, { ...old, id: 3, body: 'Other review' },
    { ...old, id: 4, state: 'CHANGES_REQUESTED' }, { ...old, id: 10 }, { ...old, id: 11 }];
  const calls = await publish([finding], { reviews });
  assert.equal(calls.length, 2);
  assert.equal(calls[1].review_id, old.id);
  assert.equal(calls[1].body, `<details><summary>Previous automated review</summary>\n\n${reviewBody}\n\n</details>`);
  assert.equal((await publish([], { reviews: [{ ...old, body: calls[1].body }, { id: 10 }] })).length, 1);
  assert.equal((await publish([], { reviews, errors: [422] })).length, 2);
  const partial = await publish([], { reviews: [old, { ...old, id: 2 }, { id: 10 }], foldError: 2 });
  assert.deepEqual(partial.map(c => c.review_id), [undefined, 2, 1]);
});

test('duplicate messages keep the blocking severity in either order', async () => {
  const suggestion = { ...finding, severity: 'non-blocking', message: ` ${finding.message}\n` };
  for (const findings of [[suggestion, finding], [finding, suggestion]]) {
    const [review] = await publish(findings);
    assert.equal(review.comments.length, 1);
    assert.match(review.comments[0].body, /^\*\*Blocking:\*\* Use int64\./);
  }
});

test('blocking findings take priority at the inline comment limit', async () => {
  const suggestions = Array.from({ length: 25 }, (_, i) => ({
    ...finding, severity: 'non-blocking', message: `Suggestion ${i}`,
  }));
  const [review] = await publish([...suggestions, finding]);
  assert.equal(review.comments.length, 25);
  assert.match(review.comments[0].body, /^\*\*Blocking:/);
  assert.match(review.comments[24].body, /Suggestion 23/);
});

test('only strip terminal fenced trailers, preserving examples and ambiguous Markdown', async () => {
  const marker = '<!-- bot:findings -->';
  const example = marker + '\n```json\n[]\n```';
  const [plain] = await publish(undefined, { result: markdown + '\n' + marker + '\n```\n[]\n```' });
  assert.equal(plain.body, reviewBody);
  for (const suffix of ['Mention ' + marker, marker + '\n```json\n[', example + '\nConclusion',
    '````markdown\n' + example + '\n````\nConclusion\n```cpp\nx\n```']) {
    const result = markdown + '\n' + suffix;
    const [review] = await publish(undefined, { result });
    assert.equal(review.body, '<!-- bot:review -->\n' + foldDetails(result));
    assert.equal(review.comments, undefined);
  }
});

test('recheck the PR after listing files and before a 422 retry', async () => {
  for (const change of [{ head: { sha: 'b'.repeat(40) } }, { state: 'closed' }, { labels: [{ name: 'no automated review' }] }]) {
    for (const retry of [false, true]) {
      const calls = await publish([finding], { live: retry ? [{}, change] : [change], errors: retry ? [422] : [] });
      assert.equal(calls.length, retry ? 2 : 1);
      assert.equal(calls.at(-1).issue_number, 42);
      assert.equal(calls.at(-1).body, 'Stale: ' + foldDetails(markdown));
    }
  }
});

test('stale, opted-out and incomplete results never create inline threads', async () => {
  for (const options of [{ head: 'b'.repeat(40) }, { labels: [{ name: 'no automated review' }] }, { result: 'No verdict' }]) {
    const [comment] = await publish([finding], options);
    assert.equal(comment.issue_number, 42);
    assert.equal(comment.comments, undefined);
  }
});
