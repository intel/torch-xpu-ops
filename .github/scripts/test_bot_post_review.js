// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const { test } = require('node:test');
const postReview = require('./bot_post_review');

const { withdrawBotChangeRequests } = postReview;

const sha = 'a'.repeat(40);
const inProgress = [{ name: 'in progress' }];
const oldReviewBody = `<!-- bot:review -->\n**Automated review** of ${sha.slice(0, 12)}: changes requested before human review.\n\nOld summary.`;

function makeThread({
  id = 'T1', isResolved = false, path: filePath = 'a.cpp', line = 11,
  commentCount = 1, rootId = 101, author = 'torchxpubot',
  reviewId = 1, reviewBodyText = oldReviewBody, body = 'Use int64.',
} = {}) {
  return {
    id, isResolved, path: filePath, line,
    comments: {
      totalCount: commentCount,
      nodes: [{
        databaseId: rootId, body,
        author: { login: author },
        pullRequestReview: { databaseId: reviewId, body: reviewBodyText },
      }],
    },
  };
}

async function publish({
  head = sha, labels = inProgress, draft = false,
  reviews = [], live = [], foldError, dismissErrors = {}, stickyDismiss = new Set(),
  threads = [], restComments = [], graphqlErrors = [], restCommentsError = false,
  stickyResolve = [], run, calls = [],
} = {}) {
  const pr = { state: 'open', draft, head: { sha: head }, labels, user: { login: 'author' } };
  const reviewList = reviews.map(r => ({ ...r }));
  let currentPr = { ...pr };
  const github = {
    graphql: async (query, vars) => {
      if (query.includes('resolveReviewThread')) {
        calls.push({ op: 'resolve', id: vars.id });
        const thread = threads.find(t => t.id === vars.id);
        if (!stickyResolve.includes(vars.id) && !thread.isResolved) {
          thread.isResolved = true;
          thread.resolvedBy = { login: 'torchxpubot' };
        }
        return { resolveReviewThread: { thread: { isResolved: true } } };
      }
      if (query.includes('minimizeComment')) {
        calls.push({ op: 'minimize', id: vars.id });
        return { minimizeComment: { clientMutationId: null } };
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
    paginate: async (fn) => fn(),
    rest: {
      pulls: {
        get: async () => {
          const next = live.shift();
          if (next instanceof Error) throw next;
          if (next) currentPr = { ...currentPr, ...next };
          return { data: currentPr };
        },
        listReviews: async () => reviewList.map(r => ({ ...r })),
        listReviewComments: async () => {
          if (restCommentsError) throw Object.assign(new Error('comments error'), { status: 500 });
          return restComments.map(c => ({ ...c }));
        },
        dismissReview: async (request) => {
          calls.push({ op: 'dismiss', ...request });
          const err = dismissErrors[request.review_id];
          if (err) throw err;
          if (!stickyDismiss.has(request.review_id)) {
            const target = reviewList.find(r => r.id === request.review_id);
            if (target) target.state = 'DISMISSED';
          }
        },
        updateReview: async (request) => {
          calls.push({ op: 'fold', ...request });
          if (foldError) throw foldError;
          const target = reviewList.find(r => r.id === request.review_id);
          if (target) target.body = request.body;
        },
      },
    },
  };
  const warnings = [];
  const outcome = await run(github, { warning: m => warnings.push(m) }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha,
  });
  return { calls, warnings, outcome, reviewList };
}

test('opt-out withdrawal dismisses bot requests, spares humans, and fails if unverified', async () => {
  const reviews = [
    { id: 1, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: oldReviewBody },
    { id: 2, user: { login: 'human' }, state: 'CHANGES_REQUESTED', body: 'human' },
  ];
  const dismissed = [];
  let sticky = false;
  let prState = { state: 'open', draft: false, head: { sha }, labels: [{ name: 'no automated review' }] };
  const github = {
    paginate: async () => reviews.map(r => ({ ...r })),
    rest: {
      pulls: {
        get: async () => ({ data: prState }),
        listReviews: () => {},
        dismissReview: async ({ review_id }) => {
          dismissed.push(review_id);
          if (!sticky) reviews.find(r => r.id === review_id).state = 'DISMISSED';
        },
      },
    },
  };
  const res = await withdrawBotChangeRequests(github, { warning() {} }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, requireOptOut: true, reason: 'opt-out',
  });
  assert.deepEqual(res, { withdrawn: 1, stale: false });
  assert.deepEqual(dismissed, [1]);
  assert.equal(reviews[1].state, 'CHANGES_REQUESTED');

  reviews[0].state = 'CHANGES_REQUESTED';
  sticky = true;
  await assert.rejects(
    withdrawBotChangeRequests(github, { warning() {} }, {
      owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, requireOptOut: true, reason: 'opt-out',
    }),
    /Could not confirm withdrawal.*1/
  );

  prState = { state: 'open', draft: true, head: { sha }, labels: inProgress };
  const gated = await withdrawBotChangeRequests(github, { warning() {} }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha, requireGate: true, reason: 'clean',
  });
  assert.deepEqual(gated, { withdrawn: 0, stale: true });
});

test('thread pagination reads later pages and rejects partial results or invalid cursors', async () => {
  for (const mode of ['success', 'offline', 'missing', 'repeated']) {
    const cursors = [];
    const github = { graphql: async (_, { cursor }) => {
      cursors.push(cursor);
      if (cursor && mode === 'offline') throw new Error('offline');
      const nodes = [makeThread({ id: cursor ? 'T2' : 'T1', rootId: cursor ? 102 : 101 })];
      const pageInfo = { hasNextPage: !cursor || (mode === 'repeated' && cursors.length === 2),
        endCursor: mode === 'missing' ? null : 'next' };
      return { repository: { pullRequest: { reviewThreads: { nodes, pageInfo } } } };
    } };
    const threads = await postReview.fetchBotThreads(github, { warning() {} }, {});
    assert.deepEqual(cursors, mode === 'missing' ? [null] : [null, 'next']);
    if (mode === 'success') assert.deepEqual(threads.map(t => t.id), ['T1', 'T2']);
    else assert.equal(threads, null);
  }
});

test('opt-out verifies every bot root including replied threads, never human roots, and rechecks label', async () => {
  const restComments = [201, 202].map(id => ({ id, in_reply_to_id: 101, user: { login: 'author' },
    body: `Reply ${id}`, updated_at: 'v1' }));
  const opts = { run: postReview.resolveOptedOutBotThreads, labels: [{ name: 'no automated review' }], restComments };
  const threads = [makeThread({ commentCount: 3 }), makeThread({ id: 'T2', rootId: 102 }),
    makeThread({ id: 'H', author: 'maintainer' }), makeThread({ id: 'R', isResolved: true })];
  const fetched = await publish({ run: postReview.fetchBotThreads, threads, restComments });
  assert.deepEqual(fetched.outcome[0], { id: 'T1', isResolved: false, rootCommentId: 101, reviewId: 1,
    commentCount: 3, body: 'Use int64.', path: 'a.cpp', line: 11, updatedAt: undefined,
    replies: restComments.map(c => ({ id: c.id, author: 'author', body: c.body, updatedAt: 'v1' })) });
  assert.equal(fetched.outcome.length, 3);
  assert.equal(
    postReview.threadDigest([{ ...fetched.outcome[0], isResolved: true, resolvedBy: 'torchxpubot' }]),
    postReview.threadDigest([{ ...fetched.outcome[0], isResolved: true }])
  );
  const stale = await publish({ ...opts, threads, live: [{}, { labels: [] }] });
  assert.deepEqual(stale.outcome, { resolved: 0, stale: true });
  assert.deepEqual(stale.calls, []);
  const result = await publish({ ...opts, threads });
  assert.deepEqual(result.outcome, { resolved: 2, stale: false, discussions: [101] });
  assert.deepEqual(result.calls.map(c => c.id), ['T1', 'T2']);
  await assert.rejects(publish({ ...opts, threads: [makeThread()], stickyResolve: ['T1'] }), /resolution.*T1/);
  await assert.rejects(publish({ ...opts, graphqlErrors: ['offline'] }), /Could not read/);
});

test('foldAndMinimizeReviews folds once, defuses commands, minimizes, and warns on errors', async () => {
  const updates = [];
  const minimized = [];
  const warnings = [];
  const github = {
    rest: { pulls: { updateReview: async req => updates.push(req) } },
    graphql: async (_, vars) => minimized.push(vars.id),
  };
  const already = `<!-- bot:review -->\n<details><summary>Outdated automated review</summary>\n\nold\n\n</details>`;
  await postReview.foldAndMinimizeReviews(github, { warning: m => warnings.push(m) }, { owner: 'o', repo: 'r', pull_number: 1 }, [
    { id: 1, node_id: 'PRR_1', commit_id: sha, body: `${oldReviewBody}\n@torchxpubot merge` },
    { id: 2, node_id: 'PRR_2', commit_id: sha, body: already },
  ]);
  assert.equal(updates.length, 1);
  assert.equal(updates[0].review_id, 1);
  assert.match(updates[0].body, /<details><summary>Outdated automated review of aaaaaaaaaaaa; a newer one replaces it<\/summary>/);
  assert.doesNotMatch(updates[0].body, /@torchxpubot merge/);
  assert.deepEqual(minimized, ['PRR_1']);
  assert.deepEqual(warnings, []);

  const failing = {
    rest: { pulls: { updateReview: async () => { throw Object.assign(new Error('500'), { status: 500 }); } } },
    graphql: async () => { throw new Error('offline'); },
  };
  await postReview.foldAndMinimizeReviews(failing, { warning: m => warnings.push(m) }, { owner: 'o', repo: 'r', pull_number: 1 }, [
    { id: 3, node_id: 'PRR_3', commit_id: sha, body: oldReviewBody },
  ]);
  assert.equal(warnings.length, 2);
});
