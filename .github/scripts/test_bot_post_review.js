// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const { test } = require('node:test');
const postReview = require('./bot_post_review');
const { skipReview } = require('./bot_review_skip');

const { withdrawBotChangeRequests } = postReview;

test('only an authorized skip can promote, and a failed cleanup can be retried', async () => {
  const labels = [{ name: 'in progress' }];
  const outputs = [];
  const core = { setOutput: (...args) => outputs.push(args) };
  const github = {
    rest: {
      repos: { getCollaboratorPermissionLevel: async ({ username }) => ({ data: { role_name: username } }) },
      pulls: { get: async () => ({ data: { state: 'open', labels } }), listReviews: async () => [] },
      issues: {
        addLabels: async request => labels.push({ name: request.labels[0] }),
        removeLabel: async ({ name }) => labels.splice(labels.findIndex(l => l.name === name), 1),
        createComment: async () => {},
      },
    },
    paginate: fn => fn(),
  };
  await assert.rejects(skipReview(github, core, {}, 'triage'), /requires write/);
  assert.deepEqual(labels.map(l => l.name), ['in progress']);
  await assert.rejects(skipReview(github, core, {}, 'write'), /Could not read bot review threads/);
  assert.deepEqual(labels.map(l => l.name), ['in progress', 'no automated review']);
  assert.deepEqual(outputs, []);
  github.graphql = async () => ({ repository: { pullRequest: { reviewThreads: {
    nodes: [], pageInfo: { hasNextPage: false },
  } } } });
  await skipReview(github, core, {}, 'write');
  assert.deepEqual(labels.map(l => l.name), ['no automated review', 'ready for review']);
  assert.deepEqual(outputs, [['promoted', 'true']]);
});

test('opt-out replay checks the latest label event, not the original sender', async () => {
  const label = { name: 'no automated review' };
  for (const actor of ['writer', 'triager', 'torchxpubot', 'removed', 'draft']) {
    const labels = [label];
    const messages = [], outputs = [], lookups = [];
    let cleanup = false;
    const github = {
      paginate: fn => fn(),
      graphql: async () => ({ repository: { pullRequest: { reviewThreads: {
        nodes: [], pageInfo: { hasNextPage: false },
      } } } }),
      rest: {
        repos: { getCollaboratorPermissionLevel: async ({ username }) => {
          lookups.push(username);
          return { data: { role_name: username === 'triager' ? 'triage' : 'write' } };
        } },
        pulls: {
          get: async () => ({ data: { labels, state: 'open', draft: actor === 'draft' } }),
          listReviews: async () => { cleanup = true; return []; },
        },
        issues: {
          listEvents: async () => [
            { label, event: 'labeled', actor: { login: 'writer' } },
            { label, event: actor === 'removed' ? 'unlabeled' : 'labeled', actor: { login: actor } },
          ],
          createComment: async ({ body }) => messages.push(body),
          removeLabel: async () => labels.pop(),
          addLabels: async request => labels.push({ name: request.labels[0] }),
        },
      },
    };
    const core = { setOutput: (...args) => outputs.push(args) };
    const run = sender => skipReview(github, core, {}, null, sender);
    if (actor === 'removed') await assert.rejects(run('writer'), /Cannot verify current/);
    else await run('writer');
    assert.deepEqual(lookups, ['torchxpubot', 'removed'].includes(actor) ? [] : [actor]);
    assert.equal(cleanup, !['triager', 'removed'].includes(actor));
    assert.equal(labels.includes(label), actor !== 'triager');
    if (actor === 'triager') assert.match(messages[0], /Removed/);
    const promoted = ['writer', 'torchxpubot'].includes(actor);
    assert.equal(labels.some(l => l.name === 'ready for review'), promoted);
    assert.deepEqual(outputs, promoted ? [['promoted', 'true']] : []);
    if (actor === 'draft') {
      await run('torchxpubot');
      assert.equal(messages.length, 1);
      assert.match(messages[0], /Draft/);
    }
  }
});

const sha = 'a'.repeat(40);
const summary = 'Fix integer overflow before merging. Recommendation: Request Changes.';
const cleanSummary = 'Looks good, no blocking issues. Recommendation: Approve.';
const finding = { path: 'a.cpp', line: 11, severity: 'blocking', message: 'Use int64.' };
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

async function publish(findings = [], {
  verdict = 'changes_requested', summaryText = summary,
  errors = [], head = sha, labels = inProgress, draft = false, author = 'author',
  reviews = [], live = [], foldError, dismissErrors = {}, stickyDismiss = new Set(),
  threads = [], restComments = [], graphqlErrors = [], restCommentsError = false, threadsAfterPublish, repliesAfterPublish,
  previous_findings = [], stickyResolve = [], stickyUnresolve = [], run = postReview, expectedDigest, replyError, calls = [], jobUrl,
  afterReply, duringResolve,
} = {}) {
  const pr = { state: 'open', draft, head: { sha: head }, labels, user: { login: author } };
  const reviewList = reviews.map(r => ({ ...r }));
  let currentPr = { ...pr };
  const github = {
    graphql: async (query, vars) => {
      if (query.includes('unresolveReviewThread')) {
        calls.push({ op: 'unresolve', id: vars.id });
        const thread = threads.find(t => t.id === vars.id);
        if (!stickyUnresolve.includes(vars.id) && thread) {
          thread.isResolved = false;
          thread.resolvedBy = null;
        }
        return { unresolveReviewThread: { thread: { isResolved: Boolean(thread?.isResolved) } } };
      }
      if (query.includes('resolveReviewThread')) {
        calls.push({ op: 'resolve', id: vars.id });
        duringResolve?.();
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
              nodes: calls.length && threadsAfterPublish ? threadsAfterPublish : threads,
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
          return (calls.length && repliesAfterPublish ? repliesAfterPublish : restComments).map(c => ({ ...c }));
        },
        createReview: async (request) => {
          calls.push(request);
          const status = errors.shift();
          if (status) throw Object.assign(new Error(`HTTP ${status}`), { status });
          const created = {
            id: 10, node_id: 'PRR_new', user: { login: 'torchxpubot' },
            state: request.event === 'REQUEST_CHANGES' ? 'CHANGES_REQUESTED' : request.event === 'APPROVE' ? 'APPROVED' : 'COMMENTED',
            commit_id: request.commit_id, body: request.body,
          };
          reviewList.push(created);
          return { data: created };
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
        createReplyForReviewComment: async (request) => {
          calls.push({ op: 'reply', ...request });
          if (replyError) throw replyError;
          threads.find(t => t.comments.nodes[0].databaseId === request.comment_id).comments.totalCount++;
          const data = { id: 500 + restComments.length, in_reply_to_id: request.comment_id,
            user: { login: 'torchxpubot' }, body: request.body, updated_at: 'v1' };
          restComments.push(data);
          afterReply?.();
          return { data };
        },
      },
      issues: {
        createComment: async request => { calls.push(request); return { data: { id: 700 } }; },
        updateComment: async request => { calls.push({ op: 'updateComment', ...request }); },
      },
    },
  };
  const warnings = [];
  const outcome = await run(github, { warning: m => warnings.push(m) }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha, pr,
    verdict, summary: summaryText, findings, previous_findings, expectedDigest, jobUrl,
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
  const fetched = await publish([], { run: postReview.fetchBotThreads, threads, restComments });
  assert.deepEqual(fetched.outcome[0], { id: 'T1', isResolved: false, rootCommentId: 101, reviewId: 1,
    commentCount: 3, body: 'Use int64.', path: 'a.cpp', line: 11, updatedAt: undefined,
    replies: restComments.map(c => ({ id: c.id, author: 'author', body: c.body, updatedAt: 'v1' })) });
  assert.equal(fetched.outcome.length, 3);
  assert.equal(
    postReview.threadDigest([{ ...fetched.outcome[0], isResolved: true, resolvedBy: 'torchxpubot' }]),
    postReview.threadDigest([{ ...fetched.outcome[0], isResolved: true }])
  );
  const stale = await publish([], { ...opts, threads, live: [{}, { labels: [] }] });
  assert.deepEqual(stale.outcome, { resolved: 0, stale: true });
  assert.deepEqual(stale.calls, []);
  const result = await publish([], { ...opts, threads });
  assert.deepEqual(result.outcome, { resolved: 2, stale: false, discussions: [101] });
  assert.deepEqual(result.calls.map(c => c.id), ['T1', 'T2']);
  await assert.rejects(publish([], { ...opts, threads: [makeThread()], stickyResolve: ['T1'] }), /resolution.*T1/);
  await assert.rejects(publish([], { ...opts, graphqlErrors: ['offline'] }), /Could not read/);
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

test('in-gate reviews use REQUEST_CHANGES/APPROVE; non-gate and bot-authored PRs use COMMENT; body has no duplicate prose', async () => {
  const { calls: [req] } = await publish([finding, { path: 'old.cpp', line: 2, severity: 'non_blocking', removed: true, message: 'Cleanup.' }]);
  assert.equal(req.event, 'REQUEST_CHANGES');
  assert.equal(req.commit_id, sha);
  assert.equal(req.comments.length, 1);
  assert.equal(req.comments[0].side, 'RIGHT');
  assert.match(req.comments[0].body, /^\u{1f534} Use int64\.$/u);
  assert.match(req.body, /files#diff-\w+L2/);
  assert.match(req.body, /Cleanup\./);
  assert.doesNotMatch(req.body, /Use int64/);
  assert.match(req.body, /1 blocking finding is attached to the code below/);
  assert.match(req.body, /1 non-blocking finding<\/summary>/);
  assert.match(req.body, /`@torchxpubot review`/);

  const { calls: [bodyOnly] } = await publish([
    { unanchored: true, severity: 'blocking', message: 'Off diff.' },
    { unanchored: true, severity: 'non_blocking', message: 'FYI.' },
  ]);
  assert.equal(bodyOnly.comments, undefined);
  assert.match(bodyOnly.body, /Off diff\.[\s\S]*FYI\./);
  assert.doesNotMatch(bodyOnly.body, /undefined|\/blob\//);
  const { calls: [removed] } = await publish([{ ...finding, removed: true }]);
  assert.equal(removed.comments[0].side, 'LEFT');
  const { calls: [overflow] } = await publish([{ ...finding, body_only: true }]);
  assert.equal(overflow.comments, undefined);
  assert.match(overflow.body, /#L11[\s\S]*Use int64/);

  for (const opts of [{ labels: [] }, { draft: true }, { labels: [...inProgress, { name: 'ready for review' }] }, { author: 'torchxpubot' }]) {
    const { calls: [review] } = await publish([finding], opts);
    assert.equal(review.event, 'COMMENT');
  }
  const { calls: [clean] } = await publish([], { verdict: 'ready_for_human_review', summaryText: cleanSummary });
  assert.equal(clean.event, 'APPROVE');
  assert.equal(clean.comments, undefined);
  const { calls: [botOwnedClean] } = await publish([], {
    verdict: 'ready_for_human_review', summaryText: cleanSummary, author: 'torchxpubot',
  });
  assert.equal(botOwnedClean.event, 'COMMENT');
  const { calls: cleanFallback } = await publish([], {
    verdict: 'ready_for_human_review', summaryText: cleanSummary, errors: [422],
  });
  assert.deepEqual(cleanFallback.map(c => c.event), ['APPROVE', 'COMMENT']);
});

test('suggestions alone never create threads and keep code fences inside the fold', async () => {
  const { calls: [review] } = await publish([
    { ...finding, severity: 'non_blocking', message: 'Consider this.\n```cpp\nunclosed fence' },
    { ...finding, severity: 'non_blocking', message: 'Simplify this condition.' },
  ], { verdict: 'ready_for_human_review' });
  assert.equal(review.comments, undefined);
  const { body } = review;
  assert.match(body, /2 non-blocking findings/);
  assert.match(body, /\\`\\`\\`cpp/);
  assert.match(body, /\n<\/details>/);
});

test('only explicit thread IDs reuse discussions; reply once and leave still-present reviews visible', async () => {
  const oldBot = { id: 1, node_id: 'PRR_old', user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', commit_id: sha, body: oldReviewBody };
  const restComments = [{ in_reply_to_id: 101, user: { login: 'author' } }];
  const oldThread = makeThread({ id: 'T_DISCUSSED', rootId: 101, line: 10, commentCount: 2, reviewId: 1 });
  const distant = { ...finding, line: 41, message: 'Check bounds.', previous_thread_id: 'T_DISCUSSED' };
  const opts = {
    reviews: [oldBot], threads: [oldThread], restComments,
    previous_findings: [{ thread_id: oldThread.id, resolution: 'still_present', reason: 'Still overflows.' }],
  };
  const { calls } = await publish([finding, distant], opts);
  const posted = calls.find(c => c.event === 'REQUEST_CHANGES');
  assert.equal(posted.comments.length, 1);
  assert.equal(posted.comments[0].line, 11);
  assert.match(posted.body, /https:\/\/github\.com\/intel\/torch-xpu-ops\/blob\//);
  assert.match(posted.body, /Check bounds\.[\s\S]*#discussion_r101/);
  assert.deepEqual(calls.filter(c => c.op).map(c => [c.op, c.comment_id, c.body]), [['reply', 101, 'Still overflows.']]);
  const again = await publish([distant], opts);
  assert.equal(again.calls.length, 1);
  assert.equal(again.calls[0].comments, undefined);
});

test('a partly settled review stays visible and cannot redirect a finding to a human thread', async () => {
  const { calls, outcome } = await publish([{ ...finding, previous_thread_id: 'H' }], {
    reviews: [{ id: 1, node_id: 'old', user: { login: 'torchxpubot' }, state: 'COMMENTED', body: oldReviewBody }],
    threads: [makeThread(), makeThread({ id: 'T2', rootId: 202 }), makeThread({ id: 'H', rootId: 303, author: 'human' })],
    previous_findings: [
      { thread_id: 'T1', resolution: 'fixed', reason: 'Fixed.' },
      { thread_id: 'T2', resolution: 'unverified', reason: 'Unknown.' },
      { thread_id: 'H', resolution: 'still_present', reason: 'Still present.' },
    ],
  });
  assert.equal(outcome.status, 'published');
  assert.equal(calls[0].comments.length, 1);
  assert.doesNotMatch(calls[0].body, /discussion_r303/);
  assert.deepEqual(calls.slice(1), [{ op: 'resolve', id: 'T1' }]);
});

test('422 fallback tries blocking inline -> body only -> COMMENT -> issue comment', async () => {
  const suggestion = { path: 'a.cpp', line: 41, severity: 'non_blocking', message: 'Rename variable.' };
  const { calls: c1 } = await publish([finding, suggestion], { errors: [422] });
  assert.equal(c1.length, 2);
  assert.equal(c1[0].comments.length, 1);
  assert.equal(c1[1].comments, undefined);
  assert.match(c1[1].body, /Use int64\./);
  assert.match(c1[1].body, /1 non-blocking finding/);

  const { calls: c2, outcome } = await publish([finding], { errors: [422, 422, 422] });
  assert.equal(outcome.status, 'comment');
  assert.equal(c2.length, 4);
  assert.equal(c2[0].comments.length, 1);
  assert.equal(c2[1].comments, undefined);
  assert.equal(c2[1].event, 'REQUEST_CHANGES');
  assert.equal(c2[2].event, 'COMMENT');
  assert.equal(c2[3].issue_number, 42);
});

test('clean review dismisses only earlier bot change requests, verifies withdrawal, and hides old reviews', async () => {
  const earlierBot = { id: 1, node_id: 'PRR_1', user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', commit_id: sha, body: oldReviewBody };
  const human = { id: 2, node_id: 'PRR_2', user: { login: 'maintainer' }, state: 'CHANGES_REQUESTED', commit_id: sha, body: 'human' };
  const { calls, outcome, reviewList } = await publish([], {
    verdict: 'ready_for_human_review', summaryText: cleanSummary,
    reviews: [earlierBot, human],
    threads: [makeThread({ id: 'T1', rootId: 101, reviewId: 1 })],
    previous_findings: [{ thread_id: 'T1', resolution: 'fixed', reason: 'Fixed.' }],
  });
  assert.equal(outcome.status, 'published');
  assert.deepEqual(calls.filter(c => c.op === 'dismiss').map(c => c.review_id), [1]);
  assert.deepEqual(calls.filter(c => c.op === 'resolve').map(c => c.id), ['T1']);
  assert.deepEqual(calls.filter(c => c.op === 'fold').map(c => c.review_id), [1]);
  assert.deepEqual(calls.filter(c => c.op === 'minimize').map(c => c.id), ['PRR_1']);
  assert.equal(reviewList.find(r => r.id === 2).state, 'CHANGES_REQUESTED');

  await assert.rejects(
    publish([], {
      verdict: 'ready_for_human_review', summaryText: cleanSummary,
      reviews: [earlierBot], stickyDismiss: new Set([1]),
    }),
    /Could not confirm withdrawal.*1/
  );
});

test('edited or replaced replies invalidate decisions before and during publication', async () => {
  const reply = { id: 201, in_reply_to_id: 101, user: { login: 'author' }, body: 'Checked.', updated_at: 'v1' };
  const threads = [makeThread({ commentCount: 2 })];
  const snapshot = await publish([], { threads, restComments: [reply], run: postReview.fetchBotThreads });
  const expectedDigest = postReview.threadDigest(snapshot.outcome);
  for (const change of [{ body: 'Not checked.' }, { updated_at: 'v2' }, { id: 202 }, { user: { login: 'other' } }]) {
    for (const during of [false, true]) {
      const changed = [{ ...reply, ...change }];
      const { calls, outcome } = await publish([], {
        threads, expectedDigest, verdict: 'ready_for_human_review', summaryText: cleanSummary,
        previous_findings: [{ thread_id: 'T1', resolution: 'accepted_explanation', reason: 'Verified.' }],
        restComments: during ? [reply] : changed, repliesAfterPublish: changed,
        reviews: [{ id: 1, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: oldReviewBody }],
      });
      assert.equal(outcome.status, 'incomplete');
      assert.deepEqual(calls.map(c => c.op || c.event || 'issue'), during ? ['APPROVE', 'dismiss', 'fold'] : ['issue']);
      assert.match(calls.at(-1).body, /incomplete/);
    }
  }
});

test('late objections and edits prevent withdrawal even during thread resolution', async () => {
  const oldReq = { id: 1, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: oldReviewBody };
  const decision = [{ thread_id: 'T1', resolution: 'accepted_explanation', reason: 'Verified.' }];
  for (const phase of ['afterReply', 'duringResolve']) {
    for (const edit of [false, true]) {
      const thread = makeThread({ commentCount: 2 });
      const restComments = [{ id: 201, in_reply_to_id: 101, user: { login: 'author' }, body: 'Checked.' }];
      const { outcome, calls, reviewList } = await publish([], {
        verdict: 'ready_for_human_review', summaryText: cleanSummary, threads: [thread], restComments,
        previous_findings: decision, reviews: [oldReq],
        [phase]: () => {
          if (edit) restComments[0].body = 'Correction: not checked.';
          else {
            thread.comments.totalCount++;
            restComments.push({ id: 900, in_reply_to_id: 101, user: { login: 'maintainer' }, body: 'Still broken.' });
          }
        },
      });
      assert.equal(outcome.status, 'incomplete');
      assert.equal(calls.some(c => c.op === 'resolve'), phase === 'duringResolve');
      assert.equal(calls.some(c => c.op === 'unresolve'), phase === 'duringResolve');
      assert.equal(thread.isResolved, false);
      assert.equal(reviewList[0].state, 'CHANGES_REQUESTED');
      assert.match(reviewList[1].body, /incomplete/);
      if (phase === 'duringResolve') {
        assert.match(reviewList[1].body, /discussion_r101/);
        // A subsequent clean review must still see the reopened thread and keep the change request active.
        const retry = await publish([], {
          verdict: 'ready_for_human_review', summaryText: cleanSummary, threads: [thread], restComments,
          previous_findings: edit ? [] : decision, reviews: [reviewList[0]],
        });
        assert.equal(retry.outcome.status, 'incomplete');
        assert.equal(retry.calls.some(c => c.op), false);
        assert.equal(retry.reviewList[0].state, 'CHANGES_REQUESTED');
        assert.match(retry.calls[0].body, edit ? /discussion_r101/ : /maintainer.*resolve.*discussion_r101/);
      }
    }
  }

  // Do not override a concurrent human resolution, and fail closed if reopening fails.
  const humanResolved = makeThread({ commentCount: 2 });
  const humanComments = [{ id: 201, in_reply_to_id: 101, user: { login: 'author' }, body: 'Checked.' }];
  const concurrent = await publish([], {
    verdict: 'ready_for_human_review', summaryText: cleanSummary, threads: [humanResolved], restComments: humanComments,
    previous_findings: decision, reviews: [oldReq],
    duringResolve: () => {
      humanResolved.isResolved = true;
      humanResolved.resolvedBy = { login: 'maintainer' };
      humanResolved.comments.totalCount++;
      humanComments.push({ id: 901, in_reply_to_id: 101, user: { login: 'maintainer' }, body: 'Resolved manually.' });
    },
  });
  assert.equal(concurrent.outcome.status, 'incomplete');
  assert.equal(concurrent.calls.some(c => c.op === 'unresolve'), false);
  assert.equal(humanResolved.isResolved, true);
  assert.equal(concurrent.reviewList[0].state, 'CHANGES_REQUESTED');

  const stuck = makeThread({ commentCount: 2 });
  const stuckComments = [{ id: 201, in_reply_to_id: 101, user: { login: 'author' }, body: 'Checked.' }];
  const stuckCalls = [];
  await assert.rejects(
    publish([], {
      verdict: 'ready_for_human_review', summaryText: cleanSummary, threads: [stuck], restComments: stuckComments,
      previous_findings: decision, reviews: [oldReq], stickyUnresolve: ['T1'], calls: stuckCalls,
      duringResolve: () => {
        stuck.comments.totalCount++;
        stuckComments.push({ id: 902, in_reply_to_id: 101, user: { login: 'maintainer' }, body: 'Still broken.' });
      },
    }),
    /Could not reopen bot thread T1/
  );
  assert.match(stuckCalls.at(-1).body, /incomplete.*thread resolution/);
});

test('blocking review keeps findings and warns when discussion changes during publication', async () => {
  const { outcome, warnings, calls } = await publish([finding], { threads: [makeThread()], threadsAfterPublish: [] });
  assert.equal(outcome.status, 'incomplete');
  assert.match(warnings.at(-1), /cleanup skipped.*threads changed/i);
  assert.deepEqual(calls.map(c => c.event), ['REQUEST_CHANGES']);
});

test('a new discussion during inference prevents publication and withdrawal', async () => {
  const { calls, outcome } = await publish([], {
    verdict: 'ready_for_human_review', expectedDigest: postReview.threadDigest([]),
    threads: [makeThread()], previous_findings: [{ thread_id: 'T1', resolution: 'fixed', reason: 'Fixed.' }],
  });
  assert.equal(outcome.status, 'incomplete');
  assert.equal(calls.length, 1);
  assert.match(calls[0].body, /threads changed/);
});

test('clean publication fails closed for missing decisions, unverified state and objections', async () => {
  const clean = { verdict: 'ready_for_human_review', summaryText: cleanSummary };
  const fixed = [{ thread_id: 'T1', resolution: 'fixed', reason: 'Fixed.' }];
  for (const opts of [
    {}, { graphqlErrors: ['offline'] }, { previous_findings: [{ thread_id: 'T1', resolution: 'unverified' }] },
    { previous_findings: [{ thread_id: 'T1', resolution: 'still_present' }] },
    { previous_findings: fixed, threads: [makeThread({ commentCount: 2 })], restCommentsError: true },
    { previous_findings: fixed, threads: [makeThread({ commentCount: 2 })] },
    { previous_findings: fixed, threads: [makeThread({ commentCount: 2 })],
      restComments: [{ in_reply_to_id: 101, user: { login: 'maintainer' } }] },
  ]) {
    const { calls, outcome } = await publish([], { ...clean, threads: [makeThread()], ...opts });
    assert.equal(outcome.status, 'incomplete');
    assert.ok(!calls.some(c => c.op));
    if (opts.restComments) assert.match(calls[0].body, /maintainer.*resolve.*discussion_r101/);
  }
  await assert.rejects(publish([], { ...clean, threads: [makeThread()], previous_findings: fixed, stickyResolve: ['T1'] }), /resolution.*T1/);
});

test('failed cleanup corrects the published clean review or fallback before returning or throwing', async () => {
  const jobUrl = 'https://github.com/intel/torch-xpu-ops/actions/runs/42';
  for (const fallback of [false, true]) {
    const beforePost = fallback ? [{}, {}, {}] : [{}];
    const offline = new Error('GET 503');
    const discussion = { threads: [makeThread({ commentCount: 2 })],
      restComments: [{ in_reply_to_id: 101, user: { login: 'author' } }] };
    for (const [options, error, stage] of [
      [{ live: [...beforePost, offline] }, /GET 503/, /PR status/],
      [{ ...discussion, live: [...beforePost, {}, offline] }, /GET 503/, /PR status/],
      [{ ...discussion, replyError: new Error('403'), live: [...beforePost, {}, {}, offline] }, /GET 503/, /PR status/],
      [{ graphqlErrors: [null, 'offline'] }],
      [{ threadsAfterPublish: [] }],
      [{ threadsAfterPublish: [makeThread({ commentCount: 2 })] }],
      [{ stickyResolve: ['T1'] }, /resolution.*T1/, /thread resolution/],
      [{ stickyDismiss: new Set([1]) }, /withdrawal.*1/, /withdrawal/],
    ]) {
      const calls = [];
      const result = publish([], {
        verdict: 'ready_for_human_review', summaryText: cleanSummary, errors: fallback ? [422, 422] : [],
        threads: [makeThread()], previous_findings: [{ thread_id: 'T1', resolution: 'fixed', reason: 'Fixed.' }],
        reviews: [{ id: 1, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: oldReviewBody }],
        calls, jobUrl, ...options,
      });
      if (error) await assert.rejects(result, error);
      else assert.equal((await result).outcome.status, 'incomplete');
      const update = calls.at(-1);
      assert.equal(fallback ? update.comment_id : update.review_id, fallback ? 700 : 10);
      assert.match(update.body, /incomplete/);
      assert.doesNotMatch(update.body, /ready for human review|GET 503/);
      assert.ok(update.body.includes(`[review job](${jobUrl})`));
      if (stage) assert.match(update.body, stage);
    }
  }
});

test('failed reply marks the clean review or fallback incomplete without clearing blockers', async () => {
  for (const errors of [[], [422, 422]]) {
    const fallback = errors.length > 0;
    const thread = makeThread({ commentCount: 2 });
    const { calls, outcome, reviewList, warnings } = await publish([], {
      verdict: 'ready_for_human_review', summaryText: cleanSummary, errors, replyError: new Error('403'),
      reviews: [{ id: 1, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: oldReviewBody }],
      threads: [thread], restComments: [{ in_reply_to_id: 101, user: { login: 'author' } }],
      previous_findings: [{ thread_id: 'T1', resolution: 'accepted_explanation', reason: 'Verified.' }],
    });
    assert.equal(outcome.status, 'incomplete');
    assert.match(warnings.at(-1), /T1.*403/);
    assert.equal(thread.isResolved, false);
    assert.equal(reviewList[0].state, 'CHANGES_REQUESTED');
    const update = calls.at(-1);
    assert.equal(fallback ? update.comment_id : update.review_id, fallback ? 700 : 10);
    assert.match(update.body, /incomplete.*discussion_r101/);
    assert.doesNotMatch(update.body, /ready for human review/);
  }
});

test('fallback also replies to accepted explanations, resolves settled threads and verifies withdrawal', async () => {
  const { calls, outcome } = await publish([], {
    verdict: 'ready_for_human_review', summaryText: cleanSummary, errors: [422, 422],
    reviews: [{ id: 1, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: oldReviewBody }],
    threads: [makeThread({ commentCount: 2 }), makeThread({ id: 'T2', rootId: 201 })],
    restComments: [{ in_reply_to_id: 101, user: { login: 'author' } }],
    previous_findings: [
      { thread_id: 'T1', resolution: 'accepted_explanation', reason: 'Agreed.' },
      { thread_id: 'T2', resolution: 'downgraded', reason: 'Minor.' },
    ],
  });
  assert.equal(outcome.status, 'comment');
  assert.deepEqual(calls.filter(c => c.op).map(c => c.op), ['reply', 'resolve', 'resolve', 'dismiss']);
});

test('retract newly posted REQUEST_CHANGES when PR changes or opts out mid-publish', async () => {
  const oldBot = { id: 1, node_id: 'PRR_old', user: { login: 'torchxpubot' }, state: 'COMMENTED', commit_id: sha, body: oldReviewBody };
  const oldThread = makeThread({ id: 'T_OLD', rootId: 401, reviewId: 1 });
  const newThread = makeThread({ id: 'T_NEW', rootId: 402, reviewId: 10 });
  for (const afterChange of [
    { head: { sha: 'b'.repeat(40) } },
    { labels: [{ name: 'no automated review' }] },
    { labels: [{ name: 'ready for review' }] },
  ]) {
    const { calls, outcome } = await publish([finding], {
      reviews: [oldBot], live: [{}, afterChange], threads: [oldThread, { ...newThread }],
    });
    assert.equal(outcome.status, 'retracted');
    assert.deepEqual(calls.filter(c => c.op === 'dismiss').map(c => c.review_id), [10]);
    assert.deepEqual(calls.filter(c => c.op === 'resolve').map(c => c.id), ['T_NEW']);
    assert.deepEqual(calls.filter(c => c.op === 'minimize').map(c => c.id), ['PRR_new']);
  }
});

test('clean in-gate review keeps earlier change request if PR becomes draft or leaves gate before withdrawal', async () => {
  const oldBot = { id: 1, node_id: 'PRR_old', user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', commit_id: sha, body: oldReviewBody };
  for (const afterChange of [
    { draft: true },
    { labels: [] },
    { labels: [...inProgress, { name: 'ready for review' }] },
  ]) {
    for (const prefix of [[{}, {}, {}], [{}, {}, {}, {}]]) {
      const { calls, outcome, reviewList } = await publish([], {
        verdict: 'ready_for_human_review', summaryText: cleanSummary,
        reviews: [oldBot], live: [...prefix, afterChange],
      });
      assert.equal(outcome.status, 'retracted');
      assert.deepEqual(calls.filter(c => c.op === 'dismiss').map(c => c.review_id), [10]);
      assert.equal(reviewList[0].state, 'CHANGES_REQUESTED');
      assert.equal(reviewList[1].state, 'DISMISSED');
    }
  }
  const nonGate = await publish([], {
    verdict: 'ready_for_human_review', summaryText: cleanSummary, draft: true, reviews: [oldBot],
  });
  assert.equal(nonGate.outcome.status, 'published');
  assert.equal(nonGate.reviewList[0].state, 'DISMISSED');
});

test('retract a stale fallback comment and fail if stale request withdrawal is not verified', async () => {
  const changed = { head: { sha: 'b'.repeat(40) } };
  const { calls, outcome } = await publish([], {
    verdict: 'ready_for_human_review', summaryText: cleanSummary, errors: [422, 422], live: [{}, {}, {}, changed],
  });
  assert.equal(outcome.status, 'retracted');
  assert.equal(calls.at(-1).comment_id, 700);
  assert.match(calls.at(-1).body, /withdrawn/);
  await assert.rejects(publish([finding], {
    live: [{}, changed], stickyDismiss: new Set([10]), threads: [makeThread({ reviewId: 10 })],
  }), /Could not retract stale change request 10/);
});

test('stale, opted-out and invalid verdicts never create inline threads', async () => {
  for (const opts of [
    { head: 'b'.repeat(40) },
    { labels: [{ name: 'no automated review' }] },
    { verdict: null, summaryText: '' },
  ]) {
    const { calls: [comment], outcome } = await publish([finding], opts);
    assert.equal(outcome.status, opts.verdict === null ? 'incomplete' : 'stale');
    assert.equal(comment.issue_number, 42);
    assert.equal(comment.comments, undefined);
  }
});

function makeRetryHarness({
  reviews = [], threads = [], restComments = [], issueComments = [],
  errors = [], stickyDismiss = new Set(), labels = inProgress, head = sha,
} = {}) {
  const pr = { state: 'open', draft: false, head: { sha: head }, labels, user: { login: 'author' } };
  const state = {
    pr, reviews: reviews.map(r => ({ ...r })), threads, restComments,
    issueComments: issueComments.map(c => ({ ...c })), calls: [], nextReviewId: 10, nextCommentId: 700,
  };
  const github = {
    paginate: async fn => fn(),
    graphql: async (query, vars) => {
      if (query.includes('resolveReviewThread')) {
        state.calls.push({ op: 'resolve', id: vars.id });
        const t = state.threads.find(x => x.id === vars.id);
        if (t && !t.isResolved) { t.isResolved = true; t.resolvedBy = { login: 'torchxpubot' }; }
        return { resolveReviewThread: { thread: { isResolved: true } } };
      }
      if (query.includes('minimizeComment')) {
        state.calls.push({ op: 'minimize', id: vars.id });
        return { minimizeComment: { clientMutationId: null } };
      }
      return { repository: { pullRequest: { reviewThreads: {
        pageInfo: { hasNextPage: false, endCursor: null }, nodes: state.threads,
      } } } };
    },
    rest: {
      pulls: {
        get: async () => ({ data: state.pr }),
        listReviews: async () => state.reviews.map(r => ({ ...r })),
        listReviewComments: async () => state.restComments.map(c => ({ ...c })),
        createReview: async req => {
          state.calls.push({ op: 'createReview', ...req });
          const err = errors.shift();
          if (err) throw Object.assign(new Error(`HTTP ${err}`), { status: err });
          const id = state.nextReviewId++;
          const created = {
            id, node_id: `PRR_${id}`, user: { login: 'torchxpubot' },
            state: req.event === 'REQUEST_CHANGES' ? 'CHANGES_REQUESTED' : req.event === 'APPROVE' ? 'APPROVED' : 'COMMENTED',
            commit_id: req.commit_id, body: req.body,
          };
          state.reviews.push(created);
          for (const [i, c] of (req.comments || []).entries()) {
            state.threads.push(makeThread({ id: `T_NEW_${id}_${i}`, rootId: 900 + id * 10 + i, reviewId: id, line: c.line }));
          }
          return { data: created };
        },
        dismissReview: async req => {
          state.calls.push({ op: 'dismiss', ...req });
          if (!stickyDismiss.has(req.review_id)) {
            const r = state.reviews.find(x => x.id === req.review_id);
            if (r) r.state = 'DISMISSED';
          }
        },
        updateReview: async req => {
          state.calls.push({ op: 'updateReview', ...req });
          const r = state.reviews.find(x => x.id === req.review_id);
          if (r) r.body = req.body;
        },
        createReplyForReviewComment: async req => {
          state.calls.push({ op: 'reply', ...req });
          state.threads.find(t => t.comments.nodes[0].databaseId === req.comment_id).comments.totalCount++;
          const data = { id: 500 + state.restComments.length, in_reply_to_id: req.comment_id,
            user: { login: 'torchxpubot' }, body: req.body, updated_at: 'v2' };
          state.restComments.push(data);
          return { data };
        },
      },
      issues: {
        listComments: async () => state.issueComments.map(c => ({ ...c })),
        createComment: async req => {
          state.calls.push({ op: 'createComment', ...req });
          const created = { id: state.nextCommentId++, user: { login: 'torchxpubot' }, body: req.body };
          state.issueComments.push(created);
          return { data: created };
        },
        updateComment: async req => {
          state.calls.push({ op: 'updateComment', ...req });
          const c = state.issueComments.find(x => x.id === req.comment_id);
          if (c) c.body = req.body;
        },
      },
    },
  };
  const run = args => postReview(github, { warning() {} }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha, pr: state.pr, ...args,
  });
  return { state, github, run };
}

test('retrying the same runId reuses clean, inline blocking, body-only, and fallback publications without duplicates', async () => {
  // 1. Clean review after resolving a prior thread and dismissing an earlier bot change request.
  const prior = makeThread({ id: 'T1', rootId: 100, reviewId: 1, commentCount: 2 });
  const priorReplies = [{ id: 101, in_reply_to_id: 100, user: { login: 'author' }, body: 'Fixed.', updated_at: 'v1' }];
  const oldBot = { id: 1, node_id: 'PRR_1', user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', commit_id: sha, body: oldReviewBody };
  const cleanH = makeRetryHarness({ reviews: [oldBot], threads: [prior], restComments: priorReplies });
  const cleanDigest = postReview.threadDigest(await postReview.fetchBotThreads(cleanH.github, { warning() {} }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42,
  }));
  const cleanArgs = {
    verdict: 'ready_for_human_review', summary: cleanSummary, findings: [],
    previous_findings: [{ thread_id: 'T1', resolution: 'fixed', reason: 'Verified fixed.' }],
    expectedDigest: cleanDigest, runId: '101',
  };
  const c1 = await cleanH.run(cleanArgs);
  assert.deepEqual(c1, { status: 'published', reviewId: 10, event: 'APPROVE' });
  const writesBeforeRetry = cleanH.state.calls.length;
  const c2 = await cleanH.run(cleanArgs);
  assert.deepEqual(c2, { status: 'published', reviewId: 10, event: 'APPROVE' });
  assert.equal(cleanH.state.calls.length, writesBeforeRetry);
  // A fresh intentional same-SHA review (different runId) still publishes normally.
  const fresh = await cleanH.run({
    verdict: 'ready_for_human_review', summary: cleanSummary, findings: [],
    previous_findings: [], expectedDigest: postReview.threadDigest([]), runId: '102',
  });
  assert.deepEqual(fresh, { status: 'published', reviewId: 11, event: 'APPROVE' });

  // 2. Inline blocking review with a settled old thread and a new inline thread.
  const settledOld = makeThread({ id: 'T_OLD', rootId: 200, reviewId: 2, commentCount: 2 });
  const oldReplies = [{ id: 201, in_reply_to_id: 200, user: { login: 'author' }, body: 'Fixed old.', updated_at: 'v1' }];
  const inlineH = makeRetryHarness({ threads: [settledOld], restComments: oldReplies });
  const inlineDigest = postReview.threadDigest(await postReview.fetchBotThreads(inlineH.github, { warning() {} }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42,
  }));
  const inlineArgs = {
    verdict: 'changes_requested', summary, findings: [finding],
    previous_findings: [{ thread_id: 'T_OLD', resolution: 'fixed', reason: 'Fixed.' }],
    expectedDigest: inlineDigest, runId: '201',
  };
  const b1 = await inlineH.run(inlineArgs);
  assert.deepEqual(b1, { status: 'published', reviewId: 10, event: 'REQUEST_CHANGES' });
  const inlineWrites = inlineH.state.calls.length;
  const b2 = await inlineH.run(inlineArgs);
  assert.deepEqual(b2, { status: 'published', reviewId: 10, event: 'REQUEST_CHANGES' });
  assert.equal(inlineH.state.calls.length, inlineWrites);

  // 3. Body-only blocking review (inline 422 fallback).
  const bodyH = makeRetryHarness({ errors: [422] });
  const bodyArgs = {
    verdict: 'changes_requested', summary, findings: [finding],
    expectedDigest: postReview.threadDigest([]), runId: '301',
  };
  assert.deepEqual(await bodyH.run(bodyArgs), { status: 'published', reviewId: 10, event: 'REQUEST_CHANGES' });
  const bodyWrites = bodyH.state.calls.length;
  assert.deepEqual(await bodyH.run(bodyArgs), { status: 'published', reviewId: 10, event: 'REQUEST_CHANGES' });
  assert.equal(bodyH.state.calls.length, bodyWrites);

  // 4. Issue-comment fallback (all createReview calls 422).
  const fbH = makeRetryHarness({ errors: [422, 422, 422] });
  const fbArgs = {
    verdict: 'changes_requested', summary, findings: [finding],
    expectedDigest: postReview.threadDigest([]), runId: '401',
  };
  assert.deepEqual(await fbH.run(fbArgs), { status: 'comment' });
  const fbWrites = fbH.state.calls.length;
  assert.deepEqual(await fbH.run(fbArgs), { status: 'comment' });
  assert.equal(fbH.state.calls.length, fbWrites);
  assert.equal(fbH.state.issueComments.length, 1);

  // 5. "Re-run all jobs" keeps the same runId but produces a different verdict: must not reuse.
  const rerunH = makeRetryHarness({ errors: [422] });
  const r1 = await rerunH.run({
    verdict: 'changes_requested', summary, findings: [finding],
    expectedDigest: postReview.threadDigest([]), runId: '601',
  });
  assert.deepEqual(r1, { status: 'published', reviewId: 10, event: 'REQUEST_CHANGES' });
  const r2 = await rerunH.run({
    verdict: 'ready_for_human_review', summary: cleanSummary, findings: [],
    expectedDigest: postReview.threadDigest([]), runId: '601',
  });
  assert.deepEqual(r2, { status: 'published', reviewId: 11, event: 'APPROVE' });
  assert.equal(rerunH.state.reviews[0].state, 'DISMISSED');
  // Reverse: clean then changes_requested under the same runId must publish the new blocking review.
  const r3 = await rerunH.run({
    verdict: 'changes_requested', summary: 'Found a new blocker.', findings: [finding],
    expectedDigest: postReview.threadDigest([]), runId: '601',
  });
  assert.deepEqual(r3, { status: 'published', reviewId: 12, event: 'REQUEST_CHANGES' });
});

test('retrying a reused clean review verifies cleanup and fails closed on reopened threads or stuck requests', async () => {
  const cleanProbe = makeRetryHarness();
  await cleanProbe.run({
    verdict: 'ready_for_human_review', summary: cleanSummary, findings: [],
    expectedDigest: postReview.threadDigest([]), runId: '501',
  });
  const existingClean = { ...cleanProbe.state.reviews[0], id: 10, node_id: 'PRR_10' };
  const oldBot = { id: 1, node_id: 'PRR_1', user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', commit_id: sha, body: oldReviewBody };

  // Existing clean review alone is not proof of cleanup: retry still dismisses old bot change request.
  const partialH = makeRetryHarness({ reviews: [oldBot, existingClean] });
  const res = await partialH.run({
    verdict: 'ready_for_human_review', summary: cleanSummary, findings: [],
    expectedDigest: postReview.threadDigest([]), runId: '501',
  });
  assert.deepEqual(res, { status: 'published', reviewId: 10, event: 'APPROVE' });
  assert.equal(partialH.state.reviews[0].state, 'DISMISSED');
  assert.equal(partialH.state.calls.filter(c => c.op === 'createReview').length, 0);

  // If dismissal does not stick, retry dismisses and marks the existing clean review incomplete and throws.
  const stuckH = makeRetryHarness({ reviews: [oldBot, existingClean], stickyDismiss: new Set([1]) });
  await assert.rejects(stuckH.run({
    verdict: 'ready_for_human_review', summary: cleanSummary, findings: [],
    expectedDigest: postReview.threadDigest([]), runId: '501',
  }), /Could not confirm withdrawal/);
  assert.equal(stuckH.state.reviews[1].state, 'DISMISSED');
  assert.match(stuckH.state.reviews[1].body, /incomplete/i);

  // If a prior thread was reopened before retry, fail closed without posting a duplicate review.
  const reopened = makeThread({ id: 'T1', rootId: 100, reviewId: 1, commentCount: 2 });
  const humanReply = [{ id: 102, in_reply_to_id: 100, user: { login: 'reviewer' }, body: 'Still broken', updated_at: 'v2' }];
  const reopenProbe = makeRetryHarness({
    threads: [makeThread({ id: 'T1', rootId: 100, reviewId: 1 })],
  });
  await reopenProbe.run({
    verdict: 'ready_for_human_review', summary: cleanSummary, findings: [],
    previous_findings: [{ thread_id: 'T1', resolution: 'fixed', reason: 'Fixed.' }],
    expectedDigest: postReview.threadDigest(await postReview.fetchBotThreads(reopenProbe.github, { warning() {} }, {
      owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42,
    })),
    runId: '502',
  });
  const reopenDigest = postReview.threadDigest(await postReview.fetchBotThreads(makeRetryHarness({
    threads: [makeThread({ id: 'T1', rootId: 100, reviewId: 1 })],
  }).github, { warning() {} }, { owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42 }));
  const reopenClean = { ...reopenProbe.state.reviews[0], id: 10, node_id: 'PRR_10' };
  const reopenH = makeRetryHarness({ reviews: [oldBot, reopenClean], threads: [reopened], restComments: humanReply });
  const out = await reopenH.run({
    verdict: 'ready_for_human_review', summary: cleanSummary, findings: [],
    previous_findings: [{ thread_id: 'T1', resolution: 'fixed', reason: 'Fixed.' }],
    expectedDigest: reopenDigest, runId: '502',
  });
  assert.equal(out.status, 'incomplete');
  assert.match(reopenH.state.reviews[1].body, /incomplete/i);
  assert.equal(reopenH.state.reviews[0].state, 'CHANGES_REQUESTED');
  assert.equal(reopenH.state.calls.filter(c => c.op === 'createReview').length, 0);

  // If HEAD moved before retry, return stale without creating or retracting reviews.
  const staleH = makeRetryHarness({ reviews: [existingClean] });
  staleH.state.pr = { ...staleH.state.pr, head: { sha: 'b'.repeat(40) } };
  const staleOut = await staleH.run({
    verdict: 'ready_for_human_review', summary: cleanSummary, findings: [],
    expectedDigest: postReview.threadDigest([]), runId: '501',
  });
  assert.equal(staleOut.status, 'stale');
  assert.equal(staleH.state.calls.filter(c => c.op === 'createReview').length, 0);
});

test('delayed retry of a superseded clean review or fallback comment returns stale without dismissing newer blockers', async () => {
  const emptyDigest = postReview.threadDigest([]);
  const cleanA = {
    verdict: 'ready_for_human_review', summary: cleanSummary, findings: [],
    expectedDigest: emptyDigest, runId: 'run-A',
  };
  const blockingB = {
    verdict: 'changes_requested', summary, findings: [finding],
    expectedDigest: emptyDigest, runId: 'run-B',
  };

  // 1. Run A posts clean APPROVE, Run B posts body-only REQUEST_CHANGES and folds A; retrying A must return stale.
  const foldedH = makeRetryHarness();
  assert.deepEqual(await foldedH.run(cleanA), { status: 'published', reviewId: 10, event: 'APPROVE' });
  foldedH.github.rest.pulls.createReview = ((orig) => {
    let failOnce = true;
    return async req => {
      if (failOnce) { failOnce = false; throw Object.assign(new Error('HTTP 422'), { status: 422 }); }
      return orig(req);
    };
  })(foldedH.github.rest.pulls.createReview);
  assert.deepEqual(await foldedH.run(blockingB), { status: 'published', reviewId: 11, event: 'REQUEST_CHANGES' });
  assert.match(foldedH.state.reviews[0].body, /Outdated automated review/);
  const callsBeforeRetryA = foldedH.state.calls.length;
  assert.deepEqual(await foldedH.run(cleanA), { status: 'stale' });
  assert.equal(foldedH.state.calls.length, callsBeforeRetryA);
  assert.equal(foldedH.state.reviews[1].state, 'CHANGES_REQUESTED');

  // 2. Even if folding Run A failed, a newer bot review (id 11 > 10) still marks Run A superseded.
  const unfoldedH = makeRetryHarness({
    reviews: [
      { ...foldedH.state.reviews[0], body: foldedH.state.reviews[0].body.replace(/<details>[\s\S]*?<\/summary>\n\n/, '').replace(/\n\n<\/details>$/, '') },
      { ...foldedH.state.reviews[1], state: 'CHANGES_REQUESTED' },
    ],
  });
  assert.deepEqual(await unfoldedH.run(cleanA), { status: 'stale' });
  assert.equal(unfoldedH.state.calls.length, 0);
  assert.equal(unfoldedH.state.reviews[1].state, 'CHANGES_REQUESTED');

  // 3. Clean fallback comment followed by a newer body-only REQUEST_CHANGES: retry returns stale and spares newer request.
  const oldBot = { id: 1, node_id: 'PRR_1', user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', commit_id: sha, body: oldReviewBody };
  const fbH = makeRetryHarness({ reviews: [oldBot], errors: [422, 422] });
  assert.deepEqual(await fbH.run(cleanA), { status: 'comment' });
  assert.equal(fbH.state.reviews[0].state, 'DISMISSED');
  assert.match(fbH.state.issueComments[0].body, /<!-- bot:review-before:1 -->/);
  // Run B publishes body-only REQUEST_CHANGES (id 10) on the same SHA.
  fbH.github.rest.pulls.createReview = ((orig) => {
    let failOnce = true;
    return async req => {
      if (failOnce) { failOnce = false; throw Object.assign(new Error('HTTP 422'), { status: 422 }); }
      return orig(req);
    };
  })(fbH.github.rest.pulls.createReview);
  assert.deepEqual(await fbH.run(blockingB), { status: 'published', reviewId: 10, event: 'REQUEST_CHANGES' });
  const fbCallsBefore = fbH.state.calls.length;
  assert.deepEqual(await fbH.run(cleanA), { status: 'stale' });
  assert.equal(fbH.state.calls.length, fbCallsBefore);
  assert.equal(fbH.state.reviews[1].state, 'CHANGES_REQUESTED');

  // 4. Mid-retry race on clean fallback: even if a newer REQUEST_CHANGES arrives after initial lookup,
  // withdrawBound (maxReviewId + 1 = 2) still dismisses older id 1 while sparing newer id 10.
  const raceH = makeRetryHarness({
    reviews: [{ ...oldBot, state: 'CHANGES_REQUESTED' }],
    issueComments: [{ ...fbH.state.issueComments[0] }],
  });
  let listCount = 0;
  const origList = raceH.github.rest.pulls.listReviews;
  raceH.github.rest.pulls.listReviews = async () => {
    listCount++;
    if (listCount === 2) {
      raceH.state.reviews.push({
        id: 10, node_id: 'PRR_10', user: { login: 'torchxpubot' },
        state: 'CHANGES_REQUESTED', commit_id: sha, body: oldReviewBody,
      });
    }
    return origList();
  };
  assert.deepEqual(await raceH.run(cleanA), { status: 'comment' });
  assert.equal(raceH.state.reviews.find(r => r.id === 1).state, 'DISMISSED');
  assert.equal(raceH.state.reviews.find(r => r.id === 10).state, 'CHANGES_REQUESTED');

  // 5. Newer fallback comment also supersedes an earlier review or fallback comment.
  const fbSupH = makeRetryHarness({ errors: [422, 422, 422] });
  assert.deepEqual(await fbSupH.run(blockingB), { status: 'comment' });
  const revSupH = makeRetryHarness({
    reviews: [{ id: 10, node_id: 'PRR_10', user: { login: 'torchxpubot' }, state: 'COMMENTED', commit_id: sha,
      body: unfoldedH.state.reviews[0].body }],
    issueComments: [{ id: 701, user: { login: 'torchxpubot' },
      body: fbSupH.state.issueComments[0].body.replace('<!-- bot:review-before:0 -->', '<!-- bot:review-before:10 -->') }],
  });
  assert.deepEqual(await revSupH.run(cleanA), { status: 'stale' });
});

test('postReview stamps head-pinned GreenLight LAND marker only on APPROVE reviews, never on COMMENT fallbacks', async () => {
  const calls = [];
  const github = {
    graphql: async () => ({
      repository: { pullRequest: { reviewThreads: { pageInfo: { hasNextPage: false }, nodes: [] } } },
    }),
    paginate: async () => [],
    rest: {
      pulls: {
        get: async () => ({ data: { state: 'open', draft: false, head: { sha }, user: { login: 'dev' }, labels: [{ name: 'in progress' }] } }),
        createReview: async req => {
          calls.push(req);
          return { data: { id: 77, node_id: 'PRR_77', state: 'APPROVED', body: req.body } };
        },
      },
      issues: { listComments: async () => [] },
    },
  };
  const out = await postReview(github, { warning() {} }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha,
    pr: { state: 'open', draft: false, head: { sha }, user: { login: 'dev' }, labels: [{ name: 'in progress' }] },
    verdict: 'ready_for_human_review', summary: 'Clean docs fix.', findings: [],
    runId: '999:2026-12-31T00:00:00Z', greenlight: { mode: 'phase1', land: true, required: 1, ordinary: 2, reason: 'clean' },
  });
  assert.equal(out.event, 'APPROVE');
  assert.match(calls[0].body, /Human approvals required: 1/);
  await postReview(github, { warning() {} }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha,
    pr: (await github.rest.pulls.get()).data, verdict: 'ready_for_human_review', summary: 'Clean docs fix.',
    greenlight: { mode: 'shadow', land: false, required: 2, ordinary: 2, reason: 'clean' },
  });
  assert.equal(calls[1].event, 'APPROVE');
  assert.match(calls[1].body, /would LAND .*Human approvals required: 2/);
  assert.doesNotMatch(calls[1].body, /bot:greenlight:LAND/);
  assert.match(calls[0].body, new RegExp(`^<!-- bot:review -->\\n<!-- bot:review-run:[^\\n]+-->\\n<!-- bot:greenlight:LAND:${sha} -->\\n`));

  // If APPROVE returns 422 and falls back to COMMENT, the GreenLight LAND marker is omitted.
  const fbCalls = [];
  github.rest.pulls.createReview = async req => {
    fbCalls.push(req);
    if (req.event === 'APPROVE') throw Object.assign(new Error('422'), { status: 422 });
    return { data: { id: 78, node_id: 'PRR_78', state: 'COMMENTED', body: req.body } };
  };
  const fb = await postReview(github, { warning() {} }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha,
    pr: { state: 'open', draft: false, head: { sha }, user: { login: 'dev' }, labels: [{ name: 'in progress' }] },
    verdict: 'ready_for_human_review', summary: 'Clean docs fix.', findings: [],
    greenlight: { mode: 'phase1', land: true, required: 1, ordinary: 2, reason: 'clean' },
  });
  assert.equal(fb.event, 'COMMENT');
  assert.match(fbCalls[1].body, /publication_fallback.*Human approvals required: 2/);
  assert.ok(!fbCalls[1].body.includes('bot:greenlight:LAND:'));
});
