// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');
const postReview = require('./bot_post_review');

const {
  sanitizeVerdict, formatDiffForStageB, mergeExecutions,
  noteDiscussions, commentBody, composeReviewBody, withdrawBotChangeRequests,
} = postReview;

const sha = 'a'.repeat(40);
const summary = 'Fix integer overflow before merging. Recommendation: Request Changes.';
const cleanSummary = 'Looks good, no blocking issues. Recommendation: Approve.';
const finding = { path: 'a.cpp', line: 11, severity: 'major', message: 'Use int64.' };
const files = [
  { filename: 'a.cpp', status: 'modified', patch: '@@ -9,2 +10,2 @@\n ctx\n-old\n+new\n\\ No newline at end of file\n@@ -40 +41 @@\n-x\n+y' },
  { filename: 'old.cpp', status: 'removed', patch: '@@ -1,2 +0,0 @@\n-gone1\n-gone2' },
];
const inProgress = [{ name: 'in progress' }];
const oldReviewBody = `<!-- bot:review -->\n**Automated review** of ${sha.slice(0, 12)}: changes requested before human review.\n\nOld summary.`;

function makeThread({
  id = 'T1', isResolved = false, path: filePath = 'a.cpp', line = 11, side = 'RIGHT',
  commentCount = 1, rootId = 101, author = 'torchxpubot',
  reactions = 0, reviewId = 1, reviewBodyText = oldReviewBody,
} = {}) {
  return {
    id, isResolved, path: filePath, line, diffSide: side,
    comments: {
      totalCount: commentCount,
      nodes: [{
        databaseId: rootId,
        author: { login: author },
        reactions: { totalCount: reactions },
        pullRequestReview: { databaseId: reviewId, body: reviewBodyText },
      }],
    },
  };
}

async function publish(findings, {
  verdict = 'changes_requested', summaryText = summary,
  errors = [], head = sha, labels = inProgress, draft = false,
  reviews = [], live = [], foldError, dismissErrors = {}, stickyDismiss = new Set(),
  threads = [], restComments = [], graphqlErrors = [], restCommentsError = false,
} = {}) {
  const calls = [];
  const pr = { state: 'open', draft, head: { sha: head }, labels, user: { login: 'author' } };
  const reviewList = reviews.map(r => ({ ...r }));
  let currentPr = { ...pr };
  const github = {
    graphql: async (query, vars) => {
      if (query.includes('resolveReviewThread')) {
        calls.push({ op: 'resolve', id: vars.id });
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
          if (live.length) currentPr = { ...currentPr, ...live.shift() };
          return { data: currentPr };
        },
        listReviews: async () => reviewList.map(r => ({ ...r })),
        listReviewComments: async () => {
          if (restCommentsError) throw Object.assign(new Error('comments error'), { status: 500 });
          return restComments.map(c => ({ ...c }));
        },
        createReview: async (request) => {
          calls.push(request);
          const status = errors.shift();
          if (status) throw Object.assign(new Error(`HTTP ${status}`), { status });
          const created = {
            id: 10, node_id: 'PRR_new', user: { login: 'torchxpubot' },
            state: request.event === 'REQUEST_CHANGES' ? 'CHANGES_REQUESTED' : 'COMMENTED',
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
        deleteReviewComment: async (request) => {
          calls.push({ op: 'deleteComment', ...request });
        },
      },
      issues: { createComment: async (request) => { calls.push(request); } },
    },
  };
  const warnings = [];
  const outcome = await postReview(github, { warning: m => warnings.push(m) }, {
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha, pr,
    verdict, summary: summaryText, findings,
  });
  return { calls, warnings, outcome, reviewList };
}

test('formatDiffForStageB annotates HEAD lines for modified files and deleted lines for removed files', () => {
  const { diff, filesList } = formatDiffForStageB(files);
  assert.equal(filesList, 'a.cpp\nold.cpp\n');
  assert.match(diff, /\[line 10\]  ctx/);
  assert.match(diff, /\[-\] -old/);
  assert.match(diff, /\[line 11\] \+new/);
  assert.match(diff, /\[deleted line 1\] -gone1/);
  assert.match(diff, /\[deleted line 2\] -gone2/);
});

test('sanitizeVerdict validates schema, anchors against diff, neutralizes mentions/refs, and prioritizes major', () => {
  const raw = JSON.stringify({
    verdict: 'changes_requested',
    summary: 'Ping @alice and @torchxpubot about #123 and intel/torch-xpu-ops#456, mail dev@intel.com.',
    findings: [
      { path: 'a.cpp', line: 10, severity: 'minor', message: 'Context line nit.' },
      { path: 'a.cpp', line: 11, severity: 'major', message: 'Fix overflow @bob #99.' },
      { path: 'old.cpp', line: 2, severity: 'info', message: 'Deleted line note.' },
      { path: 'a.cpp', line: 999, severity: 'major', message: 'Invalid line.' },
      { path: 'missing.cpp', line: 1, severity: 'major', message: 'Missing file.' },
    ],
  });
  const out = sanitizeVerdict(raw, files);
  assert.equal(out.status, 'succeeded');
  assert.equal(out.verdict, 'changes_requested');
  assert.equal(out.findings_dropped, 2);
  assert.equal(out.findings.length, 3);
  assert.equal(out.findings[0].severity, 'major');
  assert.equal(out.findings[0].line, 11);
  assert.equal(out.findings[2].path, 'old.cpp');
  assert.equal(out.findings[2].removed, true);
  // Mentions and issue refs are defused, emails stay intact.
  assert.match(out.summary, /@ alice/);
  assert.match(out.summary, /@ torchxpubot/);
  assert.match(out.summary, /# 123/);
  assert.match(out.summary, /intel\/torch-xpu-ops# 456/);
  assert.match(out.summary, /dev@intel\.com/);
  assert.match(out.findings[0].message, /@ bob # 99/);

  // Any surviving major finding forces changes_requested even if Stage B emitted ready_for_human_review.
  const contradictory = sanitizeVerdict({
    verdict: 'ready_for_human_review',
    summary: 'Looks fine.',
    findings: [{ path: 'a.cpp', line: 11, severity: 'major', message: 'Real bug.' }],
  }, files);
  assert.equal(contradictory.status, 'succeeded');
  assert.equal(contradictory.verdict, 'changes_requested');

  // If a major finding is dropped as unanchored, ready_for_human_review stays ready_for_human_review.
  const droppedMajor = sanitizeVerdict({
    verdict: 'ready_for_human_review',
    summary: 'Looks fine.',
    findings: [{ path: 'a.cpp', line: 999, severity: 'major', message: 'Off-diff.' }],
  }, files);
  assert.equal(droppedMajor.verdict, 'ready_for_human_review');
  assert.equal(droppedMajor.findings_dropped, 1);

  // Invalid schemas and failed model outcomes fail closed.
  assert.equal(sanitizeVerdict(raw, files, 'failure').status, 'model_error');
  assert.equal(sanitizeVerdict('', files).status, 'schema_invalid');
  assert.equal(sanitizeVerdict('{bad', files).status, 'schema_invalid');
  assert.equal(sanitizeVerdict({ verdict: 'approve', summary: 'x', findings: [] }, files).status, 'schema_invalid');
  assert.equal(sanitizeVerdict({ verdict: 'ready_for_human_review', summary: '   ', findings: [] }, files).status, 'schema_invalid');

  // Capped at 25 with major findings kept first.
  const many = Array.from({ length: 26 }, (_, i) => ({
    path: 'a.cpp', line: 11, severity: i === 25 ? 'major' : 'info', message: `Finding ${i}`,
  }));
  const capped = sanitizeVerdict({ verdict: 'changes_requested', summary: 'Many.', findings: many }, files);
  assert.equal(capped.findings.length, 25);
  assert.equal(capped.findings[0].severity, 'major');
  assert.equal(capped.findings_dropped, 1);
});

test('mergeExecutions sums Stage A and Stage B costs and propagates errors', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bot-exec-'));
  const aPath = path.join(dir, 'a.json');
  const bPath = path.join(dir, 'b.json');
  fs.writeFileSync(aPath, JSON.stringify([{
    type: 'result', subtype: 'success', is_error: false, result: 'md',
    total_cost_usd: 0.4, modelUsage: { m: { inputTokens: 100, outputTokens: 20 } },
  }]));
  fs.writeFileSync(bPath, JSON.stringify([{
    type: 'result', subtype: 'success', is_error: false, result: '{}',
    total_cost_usd: 0.1, modelUsage: { m: { inputTokens: 50, outputTokens: 10 } },
  }]));
  const [ok] = mergeExecutions(aPath, bPath);
  assert.equal(ok.is_error, false);
  assert.equal(ok.subtype, 'success');
  assert.ok(Math.abs(ok.total_cost_usd - 0.5) < 1e-9);
  assert.equal(ok.modelUsage.m.inputTokens, 150);
  assert.equal(ok.modelUsage.m.outputTokens, 30);

  const [missingB] = mergeExecutions(aPath, '');
  assert.equal(missingB.is_error, true);
  fs.rmSync(dir, { recursive: true, force: true });
});

test('blocking review in gate uses REQUEST_CHANGES; non-gate and clean use COMMENT; body has no duplicate prose', async () => {
  const { calls: [req] } = await publish([finding, { path: 'old.cpp', line: 2, severity: 'minor', removed: true, message: 'Cleanup.' }]);
  assert.equal(req.event, 'REQUEST_CHANGES');
  assert.equal(req.commit_id, sha);
  assert.equal(req.comments.length, 2);
  assert.equal(req.comments[0].side, 'RIGHT');
  assert.match(req.comments[0].body, /^\u{1f534} Use int64\.$/u);
  assert.equal(req.comments[1].side, 'LEFT');
  assert.match(req.comments[1].body, /^<p>\u26aa Non-blocking: Cleanup\.<\/p>$/);
  assert.match(req.body, /1 blocking finding is attached to the code below/);
  assert.match(req.body, /1 non-blocking finding is attached to the code below, collapsed/);
  assert.match(req.body, /`@torchxpubot review`/);

  // If verdict is changes_requested with no major findings, all findings post as blocking.
  const { calls: [promoted] } = await publish([{ path: 'a.cpp', line: 11, severity: 'minor', message: 'Must fix.' }]);
  assert.match(promoted.comments[0].body, /^\u{1f534} Must fix\./u);

  for (const opts of [{ labels: [] }, { draft: true }, { labels: [...inProgress, { name: 'ready for review' }] }]) {
    const { calls: [review] } = await publish([finding], opts);
    assert.equal(review.event, 'COMMENT');
  }
  const { calls: [clean] } = await publish([], { verdict: 'ready_for_human_review', summaryText: cleanSummary });
  assert.equal(clean.event, 'COMMENT');
  assert.equal(clean.comments, undefined);
});

test('suggestions fold multi-sentence details safely with escaped HTML and code fences', () => {
  const body = commentBody({
    message: 'Prefer `std::vector<int>` & friends.\n```cpp\nunclosed fence',
  }, false);
  assert.match(body, /^<details>\n<summary>\u26aa Non-blocking: Prefer <code>std::vector&lt;int&gt;<\/code> &amp; friends\.<\/summary>/);
  assert.match(body, /\\`\\`\\`cpp/);
  assert.match(body, /\n<\/details>$/);
});

test('findings within +/-3 lines of a replied bot comment go in body with thread link instead of duplicating inline', async () => {
  const oldBot = { id: 1, node_id: 'PRR_old', user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', commit_id: sha, body: oldReviewBody };
  const restComments = [
    { id: 101, pull_request_review_id: 1, path: 'a.cpp', line: 10, side: 'RIGHT', html_url: 'https://github.com/intel/torch-xpu-ops/pull/42#discussion_r101', user: { login: 'torchxpubot' }, reactions: { total_count: 0 } },
    { id: 102, pull_request_review_id: 1, in_reply_to_id: 101, path: 'a.cpp', line: 10, side: 'RIGHT', user: { login: 'author' }, reactions: { total_count: 0 } },
  ];
  const oldThread = makeThread({ id: 'T_DISCUSSED', rootId: 101, line: 10, commentCount: 2, reviewId: 1 });
  const distant = { path: 'a.cpp', line: 41, severity: 'major', message: 'Check bounds.' };
  const { calls } = await publish([finding, distant], {
    reviews: [oldBot], threads: [oldThread], restComments,
  });
  const posted = calls.find(c => c.event === 'REQUEST_CHANGES');
  // Line 11 is within 3 lines of replied comment on line 10 -> in body with link; line 41 -> inline.
  assert.equal(posted.comments.length, 1);
  assert.equal(posted.comments[0].line, 41);
  assert.match(posted.body, /https:\/\/github\.com\/intel\/torch-xpu-ops\/blob\//);
  assert.match(posted.body, /An earlier comment near this line has replies: https:\/\/github\.com\/intel\/torch-xpu-ops\/pull\/42#discussion_r101/);
  // Earlier review is folded, minimized, and its replied thread is resolved.
  assert.deepEqual(calls.filter(c => c.op === 'resolve').map(c => c.id), ['T_DISCUSSED']);
  assert.deepEqual(calls.filter(c => c.op === 'fold').map(c => c.review_id), [1]);
  assert.deepEqual(calls.filter(c => c.op === 'minimize').map(c => c.id), ['PRR_old']);
});

test('422 fallback tries all inline -> blocking only -> body only -> COMMENT -> issue comment', async () => {
  const minor = { path: 'a.cpp', line: 41, severity: 'minor', message: 'Rename variable.' };
  const { calls: c1 } = await publish([finding, minor], { errors: [422] });
  assert.equal(c1.length, 2);
  assert.equal(c1[0].comments.length, 2);
  assert.equal(c1[1].comments.length, 1);
  assert.match(c1[1].body, /1 non-blocking finding/);

  const { calls: c2 } = await publish([finding], { errors: [422, 422, 422] });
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
    restComments: [{ id: 101, pull_request_review_id: 1, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } }],
  });
  assert.equal(outcome.status, 'published');
  assert.deepEqual(calls.filter(c => c.op === 'dismiss').map(c => c.review_id), [1]);
  assert.deepEqual(calls.filter(c => c.op === 'deleteComment').map(c => c.comment_id), [101]);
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

test('opt-out withdrawal dismisses bot requests, spares humans, and fails if unverified', async () => {
  const reviews = [
    { id: 1, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: oldReviewBody },
    { id: 2, user: { login: 'human' }, state: 'CHANGES_REQUESTED', body: 'human' },
  ];
  const dismissed = [];
  const github = {
    paginate: async () => reviews.map(r => ({ ...r })),
    rest: {
      pulls: {
        get: async () => ({ data: { head: { sha }, labels: [{ name: 'no automated review' }] } }),
        listReviews: () => {},
        dismissReview: async ({ review_id }) => {
          dismissed.push(review_id);
          reviews.find(r => r.id === review_id).state = 'DISMISSED';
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
});

test('cleanup deletes unreplied/unreacted comments, preserves reacted/replied threads, and skips if unverified', async () => {
  const oldBot = { id: 1, node_id: 'PRR_1', user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', commit_id: sha, body: oldReviewBody };
  const tPlain = makeThread({ id: 'T_PLAIN', rootId: 201, reviewId: 1 });
  const tReacted = makeThread({ id: 'T_REACT', rootId: 202, reviewId: 1, reactions: 1 });
  const tHuman = makeThread({ id: 'T_HUMAN', rootId: 203, author: 'reviewer', reviewId: 2, reviewBodyText: 'human' });
  const restComments = [
    { id: 201, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } },
    { id: 202, user: { login: 'torchxpubot' }, reactions: { total_count: 1 } },
    { id: 203, user: { login: 'reviewer' }, reactions: { total_count: 0 } },
  ];
  const { calls } = await publish([], {
    verdict: 'ready_for_human_review', summaryText: cleanSummary,
    reviews: [oldBot], threads: [tPlain, tReacted, tHuman], restComments,
  });
  assert.deepEqual(calls.filter(c => c.op === 'deleteComment').map(c => c.comment_id), [201]);
  assert.deepEqual(calls.filter(c => c.op === 'resolve').map(c => c.id), ['T_REACT']);

  // REST or GraphQL failure skips all deletes/resolves.
  const restFail = await publish([], {
    verdict: 'ready_for_human_review', summaryText: cleanSummary,
    reviews: [oldBot], threads: [tPlain], restCommentsError: true,
  });
  assert.deepEqual(restFail.calls.filter(c => c.op === 'deleteComment' || c.op === 'resolve'), []);

  const gqlFail = await publish([], {
    verdict: 'ready_for_human_review', summaryText: cleanSummary,
    reviews: [oldBot], threads: [tPlain], restComments, graphqlErrors: ['down'],
  });
  assert.deepEqual(gqlFail.calls.filter(c => c.op === 'deleteComment' || c.op === 'resolve'), []);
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
      reviews: [oldBot], live: [{}, afterChange], threads: [oldThread, newThread],
      restComments: [
        { id: 401, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } },
        { id: 402, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } },
      ],
    });
    assert.equal(outcome.status, 'retracted');
    assert.deepEqual(calls.filter(c => c.op === 'dismiss').map(c => c.review_id), [10]);
    assert.deepEqual(calls.filter(c => c.op === 'deleteComment').map(c => c.comment_id), [402]);
    assert.deepEqual(calls.filter(c => c.op === 'minimize').map(c => c.id), ['PRR_new']);
  }
});

test('stale, opted-out and invalid verdicts never create inline threads', async () => {
  for (const opts of [
    { head: 'b'.repeat(40) },
    { labels: [{ name: 'no automated review' }] },
    { verdict: null, summaryText: '' },
  ]) {
    const { calls: [comment] } = await publish([finding], opts);
    assert.equal(comment.issue_number, 42);
    assert.equal(comment.comments, undefined);
  }
});

test('composeReviewBody trims oversized finding lists to stay under MAX_BODY', () => {
  const big = Array.from({ length: 60 }, (_, i) => ({
    path: 'a.cpp', line: 11, severity: 'minor', message: `M${i} ` + 'x'.repeat(1400),
  }));
  const body = composeReviewBody({
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha,
    verdict: 'ready_for_human_review', summary: cleanSummary, findings: big, inline: false,
  });
  assert.ok(body.length <= 60000);
  assert.match(body, /omitted due to GitHub body size limit/);

  const withDropped = composeReviewBody({
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha,
    verdict: 'changes_requested', summary, findings: [], inline: true, findingsDropped: 2,
  });
  assert.match(withDropped, /2 findings could not be anchored to the diff; see the review job\./);
});
