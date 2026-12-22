// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const { test } = require('node:test');
const postReview = require('./bot_post_review');
const { foldDetails, parseGate } = require('./fold_details');

const sha = 'a'.repeat(40);
const markdown = 'VERDICT: Fix overflow.\nGATE: changes_requested\n\nUse int64. Rename size. Add a test.';
const cleanMarkdown = 'VERDICT: Good.\nGATE: ready_for_human_review\n\nLooks good.';
const finding = { path: 'a.cpp', line: 11, side: 'RIGHT', severity: 'blocking', message: 'Use int64.' };
const files = [{ filename: 'a.cpp', patch: '@@ -9,2 +10,2 @@\n ctx\n-old\n+new\n\\ No newline at end of file\n@@ -40 +41 @@\n-x\n+y' }];
const inProgress = [{ name: 'in progress' }];

const reviewBody = '<!-- bot:review -->\n' + foldDetails(markdown);
const cleanBody = '<!-- bot:review -->\n' + foldDetails(cleanMarkdown);

function makeThread({
  id = 'T1', isResolved = false, path = 'a.cpp', line = 11, side = 'RIGHT',
  commentCount = 1, rootId = 101, author = 'torchxpubot',
  body = '**Blocking:** Use int64.', reactions = 0, reviewId = 1, reviewBodyText = reviewBody,
} = {}) {
  return {
    id, isResolved, path, line, diffSide: side,
    comments: {
      totalCount: commentCount,
      nodes: [{
        databaseId: rootId,
        author: { login: author },
        body,
        reactions: { totalCount: reactions },
        pullRequestReview: { databaseId: reviewId, body: reviewBodyText },
      }],
    },
  };
}

async function publish(findings, {
  errors = [], head = sha, result = markdown, diffError = false, labels = inProgress, draft = false,
  reviews = [], live = [], foldError, dismissErrors = {}, stickyDismiss = new Set(),
  threads = [], restComments = [], graphqlErrors = [], restCommentsError = false,
} = {}) {
  const calls = [];
  const pr = { state: 'open', draft, head: { sha: head }, labels };
  const reviewList = reviews.map(r => ({ ...r }));
  let currentPr = { ...pr };
  const github = {
    graphql: async (query, vars) => {
      if (query.includes('resolveReviewThread')) {
        calls.push({ op: 'resolve', id: vars.id });
        return { resolveReviewThread: { thread: { isResolved: true } } };
      }
      const nextErr = graphqlErrors.shift();
      if (nextErr) throw new Error(nextErr);
      return {
        repository: {
          pullRequest: {
            reviewThreads: {
              pageInfo: { hasNextPage: false, endCursor: null },
              nodes: threads,
            },
          },
        },
      };
    },
    paginate: async (method, params) => {
      if (method === github.rest.pulls.listReviews) return reviewList.map(r => ({ ...r }));
      if (method === github.rest.pulls.listReviewComments) {
        if (restCommentsError) throw new Error('comments unavailable');
        return restComments.map(c => ({ ...c }));
      }
      assert.equal(method, github.rest.pulls.listFiles);
      assert.equal(params.pull_number, 42);
      if (diffError) throw new Error('diff unavailable');
      return files;
    },
    rest: {
      pulls: {
        get: async () => {
          if (live.length) currentPr = { ...pr, ...live.shift() };
          return { data: currentPr };
        },
        listFiles: () => {},
        listReviews: () => {},
        listReviewComments: () => {},
        updateReview: async request => {
          calls.push(request);
          if (request.review_id === foldError) throw new Error('fold failed');
        },
        dismissReview: async request => {
          calls.push({ op: 'dismiss', ...request });
          if (dismissErrors[request.review_id]) {
            throw Object.assign(new Error('dismiss failed'), { status: dismissErrors[request.review_id] });
          }
          if (!stickyDismiss.has(request.review_id)) {
            const match = reviewList.find(r => r.id === request.review_id);
            if (match) match.state = 'DISMISSED';
          }
        },
        deleteReviewComment: async request => {
          calls.push({ op: 'deleteComment', ...request });
        },
        createReview: async request => {
          calls.push(request);
          if (errors.length) throw Object.assign(new Error('review failed'), { status: errors.shift() });
          const created = {
            id: 10, user: { login: 'torchxpubot' },
            state: request.event === 'REQUEST_CHANGES' ? 'CHANGES_REQUESTED' : 'COMMENTED',
            body: request.body,
          };
          reviewList.push(created);
          return { data: { id: 10 } };
        },
      },
      issues: { createComment: async request => calls.push(request) },
    },
  };
  const text = findings === undefined ? result :
    [result, '', '<!-- bot:findings -->', '```json', JSON.stringify(findings), '```'].join('\n');
  const outcome = await postReview(github, { warning() {} }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha, pr,
    gate: parseGate(text), text, render: (body, stale) => (stale ? 'Stale: ' : '') + foldDetails(body),
  });
  return { calls, outcome, reviewList };
}

test('blocking review in gate uses REQUEST_CHANGES; non-gate and clean use COMMENT', async () => {
  const { calls } = await publish([
    finding, finding, null, { ...finding, side: 'constructor' }, { ...finding, line: '11' },
    { ...finding, line: 10 }, { ...finding, line: 12 }, { ...finding, path: 'other.cpp' },
    { ...finding, side: 'LEFT', line: 40, severity: 'non-blocking', message: 'Rename size.' },
  ]);
  assert.equal(calls.length, 1);
  const [review] = calls;
  assert.equal(review.event, 'REQUEST_CHANGES');
  assert.equal(review.commit_id, sha);
  assert.equal(review.body, reviewBody);
  assert.deepEqual(review.comments.map(c => [c.path, c.side, c.line]), [['a.cpp', 'RIGHT', 11], ['a.cpp', 'LEFT', 40]]);
  assert.equal(review.comments[0].body, '**Blocking:** Use int64.');
  assert.equal(review.comments[1].body, '**Non-blocking:** Rename size.');

  // Draft, ready-for-review, or unlabeled PRs get COMMENT, never REQUEST_CHANGES.
  for (const opts of [{ draft: true }, { labels: [] }, { labels: [{ name: 'ready for review' }] }]) {
    const { calls: nonGate } = await publish([finding], opts);
    assert.equal(nonGate[0].event, 'COMMENT');
  }
  // Clean reviews always post COMMENT, never APPROVE.
  const { calls: clean } = await publish([], { result: cleanMarkdown });
  assert.equal(clean[0].event, 'COMMENT');
  assert.equal(clean[0].body, cleanBody);
});

test('suggestions show a short escaped headline and fold the details', async () => {
  const long = 'x'.repeat(151);
  const { calls: [review] } = await publish(['Use `a < b`. Avoid overflow.', long].map(message => ({
    ...finding, severity: 'non-blocking', message,
  })));
  assert.equal(review.comments[0].body, '<details><summary>Non-blocking: Use <code>a &lt; b</code>.</summary>\n\nAvoid overflow.\n\n</details>');
  assert.match(review.comments[1].body, /x{147}\.\.\.<\/summary>\n\nx{151}/);
});

test('no anchors, missing patches, malformed JSON and diff failures preserve Markdown', async () => {
  for (const { calls } of [await publish(), await publish([]), await publish([{ ...finding, path: 'missing' }]),
    await publish([finding], { diffError: true }),
    await publish(undefined, { result: markdown + '\n<!-- bot:findings -->\n```json\n{bad\n```' })]) {
    assert.equal(calls.length, 1);
    assert.equal(calls[0].event, 'REQUEST_CHANGES');
    assert.equal(calls[0].comments, undefined);
    assert.equal(calls[0].body, reviewBody);
  }
});

test('422 retries mixed findings with blocking anchors only before dropping all anchors', async () => {
  const findings = [finding, { ...finding, severity: 'non-blocking', message: 'Rename size.' }];
  const { calls } = await publish(findings, { errors: [422, 422] });
  assert.deepEqual(calls.map(c => c.comments?.length), [2, 1, undefined]);
  assert.deepEqual(calls[1].comments, [calls[0].comments[0]]);
  for (const call of calls) assert.equal(call.body, reviewBody);
});

test('422 retries without anchors, then falls back to a conversation comment', async () => {
  const { calls } = await publish([finding], { errors: [422, 422] });
  assert.deepEqual(calls.map(c => c.event), ['REQUEST_CHANGES', 'REQUEST_CHANGES', undefined]);
  assert.equal(calls[1].comments, undefined);
  assert.equal(calls[2].issue_number, 42);
  assert.deepEqual(calls.map(c => c.body), [reviewBody, reviewBody, foldDetails(markdown)]);
  await assert.rejects(publish([finding], { errors: [403] }), { status: 403 });
});

test('clean review dismisses only earlier bot change requests and verifies withdrawal', async () => {
  const botReq = { id: 1, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: reviewBody };
  const humanReq = { id: 2, user: { login: 'maintainer' }, state: 'CHANGES_REQUESTED', body: 'Fix this.' };
  const newerBotReq = { id: 11, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: reviewBody };
  const { calls, outcome } = await publish([], {
    result: cleanMarkdown,
    reviews: [botReq, humanReq, newerBotReq],
  });
  assert.equal(outcome.status, 'published');
  const dismissed = calls.filter(c => c.op === 'dismiss');
  assert.deepEqual(dismissed.map(c => c.review_id), [1]);
  // After dismissal succeeds, the superseded bot review summary is folded.
  assert.deepEqual(calls.filter(c => c.review_id && !c.op).map(c => c.review_id), [1]);

  // If dismissal fails and the bot request still stands on the same head, fail visibly.
  await assert.rejects(
    publish([], { result: cleanMarkdown, reviews: [botReq], dismissErrors: { 1: 500 } }),
    /Could not confirm withdrawal.*1/
  );
  // Also fail visibly if dismiss API returns 200 but live list still shows CHANGES_REQUESTED.
  await assert.rejects(
    publish([], { result: cleanMarkdown, reviews: [botReq], stickyDismiss: new Set([1]) }),
    /Could not confirm withdrawal.*1/
  );
  // If head moved before verification, do not fail or clear a newer decision.
  const moved = await publish([], {
    result: cleanMarkdown, reviews: [botReq], stickyDismiss: new Set([1]),
    live: [{}, {}, {}, {}, { head: { sha: 'b'.repeat(40) } }],
  });
  assert.equal(moved.outcome.status, 'stale');
});

test('opt-out withdrawal dismisses bot requests, spares humans, and fails if unverified', async () => {
  const botReq = { id: 3, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: reviewBody };
  const humanReq = { id: 4, user: { login: 'alice' }, state: 'CHANGES_REQUESTED', body: 'Nope.' };
  const makeGh = ({ labels = [{ name: 'no automated review' }], dismissFail = false } = {}) => {
    const reviews = [{ ...botReq }, { ...humanReq }];
    const dismissed = [];
    return {
      dismissed,
      paginate: async () => reviews.map(r => ({ ...r })),
      rest: { pulls: {
        get: async () => ({ data: { state: 'open', head: { sha }, labels } }),
        listReviews: () => {},
        dismissReview: async ({ review_id }) => {
          dismissed.push(review_id);
          if (dismissFail) throw Object.assign(new Error('500'), { status: 500 });
          reviews.find(r => r.id === review_id).state = 'DISMISSED';
        },
      } },
    };
  };
  const okGh = makeGh();
  const res = await postReview.withdrawBotChangeRequests(okGh, { warning() {} }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, requireOptOut: true, reason: 'opted out',
  });
  assert.deepEqual(res, { withdrawn: 1, stale: false });
  assert.deepEqual(okGh.dismissed, [3]);

  const failGh = makeGh({ dismissFail: true });
  await assert.rejects(
    postReview.withdrawBotChangeRequests(failGh, { warning() {} }, {
      owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, requireOptOut: true, reason: 'opted out',
    }),
    /Could not confirm withdrawal.*3/
  );
});

test('reuse unresolved bot thread for persisting finding; keep distinct same-line findings separate', async () => {
  const oldBot = { id: 1, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: reviewBody };
  const persisting = makeThread({
    id: 'T_KEEP', path: 'a.cpp', line: 11, side: 'RIGHT', commentCount: 2, rootId: 101,
    body: '**Blocking:** Use int64_t for the index calculation to avoid 32-bit overflow.', reviewId: 1,
  });
  const fixed = makeThread({
    id: 'T_FIXED', path: 'a.cpp', line: 40, side: 'LEFT', commentCount: 1, rootId: 102,
    body: '**Non-blocking:** Rename size.', reviewId: 1,
  });
  const findings = [
    // Slightly rephrased persisting finding on line 11 -> should reuse T_KEEP.
    { path: 'a.cpp', line: 11, side: 'RIGHT', severity: 'blocking',
      message: 'Index calculation uses 32-bit int and can overflow; use int64_t.' },
    // Distinct finding on the exact same line 11 -> must create a separate inline comment.
    { path: 'a.cpp', line: 11, side: 'RIGHT', severity: 'blocking',
      message: 'Missing null pointer check before dereferencing data_ptr.' },
  ];
  const { calls } = await publish(findings, {
    reviews: [oldBot],
    threads: [persisting, fixed],
    restComments: [
      { id: 101, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } },
      { id: 103, in_reply_to_id: 101, user: { login: 'author' } },
      { id: 102, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } },
    ],
  });
  const created = calls.find(c => c.event === 'REQUEST_CHANGES');
  assert.equal(created.comments.length, 1);
  assert.match(created.comments[0].body, /null pointer check/);
  // T_FIXED had no replies/reactions -> deleted. T_KEEP was reused -> neither deleted nor resolved.
  assert.deepEqual(calls.filter(c => c.op === 'deleteComment').map(c => c.comment_id), [102]);
  assert.deepEqual(calls.filter(c => c.op === 'resolve'), []);
});

test('cleanup deletes unreplied/unreacted stale bot comments, preserves replied/reacted and human threads', async () => {
  const oldBot = { id: 1, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: reviewBody };
  const unreplied = makeThread({ id: 'T_DEL', rootId: 201, commentCount: 1, reactions: 0, reviewId: 1 });
  const replied = makeThread({ id: 'T_REP', rootId: 202, commentCount: 2, reactions: 0, reviewId: 1 });
  const reacted = makeThread({ id: 'T_RXN', rootId: 203, commentCount: 1, reactions: 1, reviewId: 1 });
  const human = makeThread({ id: 'T_HUM', rootId: 204, author: 'maintainer', commentCount: 1, reactions: 0, reviewId: 2, reviewBodyText: 'Human review' });
  const { calls } = await publish([], {
    result: cleanMarkdown,
    reviews: [oldBot, { id: 2, user: { login: 'maintainer' }, state: 'COMMENTED', body: 'Human review' }],
    threads: [unreplied, replied, reacted, human],
    restComments: [
      { id: 201, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } },
      { id: 202, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } },
      { id: 205, in_reply_to_id: 202, user: { login: 'author' } },
      { id: 203, user: { login: 'torchxpubot' }, reactions: { total_count: 1 } },
      { id: 204, user: { login: 'maintainer' }, reactions: { total_count: 0 } },
    ],
  });
  assert.deepEqual(calls.filter(c => c.op === 'deleteComment').map(c => c.comment_id), [201]);
  assert.deepEqual(calls.filter(c => c.op === 'resolve').map(c => c.id), ['T_REP', 'T_RXN']);
});

test('skip cleanup when discussion state cannot be verified or replacement fails', async () => {
  const oldBot = { id: 1, user: { login: 'torchxpubot' }, state: 'COMMENTED', body: reviewBody };
  const staleThread = makeThread({ id: 'T_OLD', rootId: 301, reviewId: 1 });
  const restComments = [{ id: 301, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } }];

  // REST comment check fails -> skip all deletes and resolves.
  const restFail = await publish([], {
    result: cleanMarkdown, reviews: [oldBot], threads: [staleThread], restCommentsError: true,
  });
  assert.deepEqual(restFail.calls.filter(c => c.op === 'deleteComment' || c.op === 'resolve'), []);

  // GraphQL thread check fails -> skip all deletes and resolves.
  const gqlFail = await publish([], {
    result: cleanMarkdown, reviews: [oldBot], threads: [staleThread], restComments,
    graphqlErrors: ['gql down'],
  });
  assert.deepEqual(gqlFail.calls.filter(c => c.op === 'deleteComment' || c.op === 'resolve'), []);

  // Failed replacement -> leave earlier threads intact.
  await assert.rejects(
    publish([finding], { reviews: [oldBot], threads: [staleThread], restComments, errors: [500] }),
    { status: 500 }
  );
});

test('severity changes replace the inline thread instead of reusing a mismatched prefix', async () => {
  const oldBot = { id: 1, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: reviewBody };
  const blockingThread = makeThread({ id: 'T_BLK', rootId: 501, body: '**Blocking:** Use int64.' });
  const downgraded = { ...finding, severity: 'non-blocking' };
  const { calls: downCalls } = await publish([downgraded], {
    result: cleanMarkdown, reviews: [oldBot], threads: [blockingThread],
    restComments: [{ id: 501, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } }],
  });
  const downReview = downCalls.find(c => c.event === 'COMMENT');
  assert.equal(downReview.comments.length, 1);
  assert.match(downReview.comments[0].body, /^\*\*Non-blocking:\*\* Use int64\./);
  assert.deepEqual(downCalls.filter(c => c.op === 'deleteComment').map(c => c.comment_id), [501]);

  const nonBlockingThread = makeThread({ id: 'T_NB', rootId: 502, body: '**Non-blocking:** Use int64.', commentCount: 2 });
  const { calls: upCalls } = await publish([finding], {
    reviews: [oldBot], threads: [nonBlockingThread],
    restComments: [
      { id: 502, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } },
      { id: 503, in_reply_to_id: 502, user: { login: 'author' }, reactions: { total_count: 0 } },
    ],
  });
  const upReview = upCalls.find(c => c.event === 'REQUEST_CHANGES');
  assert.equal(upReview.comments.length, 1);
  assert.match(upReview.comments[0].body, /^\*\*Blocking:\*\* Use int64\./);
  assert.deepEqual(upCalls.filter(c => c.op === 'resolve').map(c => c.id), ['T_NB']);
});

test('retract newly posted REQUEST_CHANGES when PR changes or opts out mid-publish', async () => {
  const oldBot = { id: 1, user: { login: 'torchxpubot' }, state: 'COMMENTED', body: reviewBody };
  const oldThread = makeThread({ id: 'T_OLD', rootId: 401, reviewId: 1 });
  const newThread = makeThread({ id: 'T_NEW', rootId: 402, reviewId: 10 });
  for (const afterChange of [
    { head: { sha: 'b'.repeat(40) } },
    { labels: [{ name: 'no automated review' }] },
    { labels: [{ name: 'ready for review' }] },
  ]) {
    const { calls, outcome } = await publish([finding], {
      reviews: [oldBot],
      live: [{}, afterChange],
      threads: [oldThread, newThread],
      restComments: [
        { id: 401, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } },
        { id: 402, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } },
      ],
    });
    assert.equal(outcome.status, 'retracted');
    assert.deepEqual(calls.filter(c => c.op === 'dismiss').map(c => c.review_id), [10]);
    // Only the retracted review's comment (402) is removed; earlier thread (401) stays intact.
    assert.deepEqual(calls.filter(c => c.op === 'deleteComment').map(c => c.comment_id), [402]);
  }
});

test('recheck the PR after listing files and before a 422 retry', async () => {
  for (const change of [{ head: { sha: 'b'.repeat(40) } }, { state: 'closed' }, { labels: [{ name: 'no automated review' }] }]) {
    for (const retry of [false, true]) {
      const { calls } = await publish([finding], { live: retry ? [{}, change] : [change], errors: retry ? [422] : [] });
      assert.equal(calls.length, retry ? 2 : 1);
      assert.equal(calls.at(-1).issue_number, 42);
      assert.equal(calls.at(-1).body, 'Stale: ' + foldDetails(markdown));
    }
  }
});

test('stale, opted-out and incomplete results never create inline threads', async () => {
  for (const options of [{ head: 'b'.repeat(40) }, { labels: [{ name: 'no automated review' }] }, { result: 'No verdict' }]) {
    const { calls: [comment] } = await publish([finding], options);
    assert.equal(comment.issue_number, 42);
    assert.equal(comment.comments, undefined);
  }
});

test('duplicate messages keep the blocking severity in either order and prioritize blocking at cap', async () => {
  const sugg = { ...finding, severity: 'non-blocking', message: ` ${finding.message}\n` };
  for (const findings of [[sugg, finding], [finding, sugg]]) {
    const { calls: [review] } = await publish(findings);
    assert.equal(review.comments.length, 1);
    assert.match(review.comments[0].body, /^\*\*Blocking:\*\* Use int64\./);
  }
  const suggestions = Array.from({ length: 25 }, (_, i) => ({
    ...finding, severity: 'non-blocking', message: `Suggestion ${i}`,
  }));
  const { calls: [capped] } = await publish([...suggestions, finding]);
  assert.equal(capped.comments.length, 25);
  assert.match(capped.comments[0].body, /^\*\*Blocking:/);
  assert.match(capped.comments[24].body, /Suggestion 23/);
});

test('only strip terminal fenced trailers, preserving examples and ambiguous Markdown', async () => {
  const marker = '<!-- bot:findings -->';
  const example = marker + '\n```json\n[]\n```';
  const { calls: [plain] } = await publish(undefined, { result: markdown + '\n' + marker + '\n```\n[]\n```' });
  assert.equal(plain.body, reviewBody);
  for (const suffix of ['Mention ' + marker, marker + '\n```json\n[', example + '\nConclusion',
    '````markdown\n' + example + '\n````\nConclusion\n```cpp\nx\n```']) {
    const result = markdown + '\n' + suffix;
    const { calls: [review] } = await publish(undefined, { result });
    assert.equal(review.body, '<!-- bot:review -->\n' + foldDetails(result));
    assert.equal(review.comments, undefined);
  }
});
