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
  composeReviewBody, withdrawBotChangeRequests,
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
  reactions = 0, reviewId = 1, reviewBodyText = oldReviewBody, body = 'Use int64.',
} = {}) {
  return {
    id, isResolved, path: filePath, line, diffSide: side,
    comments: {
      totalCount: commentCount,
      nodes: [{
        databaseId: rootId, body,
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
  previous_findings = [], stickyResolve = [], run = postReview, expectedDigest,
} = {}) {
  const calls = [];
  const pr = { state: 'open', draft, head: { sha: head }, labels, user: { login: 'author' } };
  const reviewList = reviews.map(r => ({ ...r }));
  let currentPr = { ...pr };
  const github = {
    graphql: async (query, vars) => {
      if (query.includes('resolveReviewThread')) {
        calls.push({ op: 'resolve', id: vars.id });
        if (!stickyResolve.includes(vars.id)) threads.find(t => t.id === vars.id).isResolved = true;
        return { resolveReviewThread: { thread: { isResolved: true } } };
      }
      if (query.includes('minimizeComment')) {
        calls.push({ op: 'minimize', id: vars.id });
        return { minimizeComment: { clientMutationId: null } };
      }
      const nextErr = graphqlErrors.shift();
      if (nextErr) throw new Error(nextErr);
      assert.match(query, /\bbody\s+updatedAt\s+pullRequestReview/);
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
        createReplyForReviewComment: async (request) => {
          calls.push({ op: 'reply', ...request });
          threads.find(t => t.comments.nodes[0].databaseId === request.comment_id).comments.totalCount++;
          restComments.push({ in_reply_to_id: request.comment_id, user: { login: 'torchxpubot' }, body: request.body });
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
    verdict, summary: summaryText, findings, previous_findings, expectedDigest,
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

const approve = `${cleanSummary}\nBOT_VERDICT: approve\n`;
const requestChanges = `${summary}\nBOT_VERDICT: request_changes\n`;
const ready = { verdict: 'ready_for_human_review', summary: cleanSummary, findings: [], previous_findings: [] };

test('sanitizeVerdict requires one exact final Stage A marker and checks the raw Stage B decision', () => {
  for (const text of [undefined, '', cleanSummary, `${approve}more`, approve + approve, requestChanges + approve,
    ' BOT_VERDICT: approve', 'BOT_VERDICT: approve ', 'BOT_VERDICT: unknown']) {
    assert.equal(sanitizeVerdict(ready, files, 'success', text).status, 'schema_invalid');
  }
  for (const text of [approve, 'Review\r\nBOT_VERDICT: needs_discussion\r\n']) {
    assert.equal(sanitizeVerdict(ready, files, 'success', text).verdict, ready.verdict);
  }
  for (const findings of [[], [finding]]) {
    assert.equal(sanitizeVerdict({ ...ready, findings }, files, 'success', requestChanges).verdict, null);
  }
});

test('sanitizeVerdict CLI reads Stage A after stepOutcome and fails closed without it', t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bot-sanitize-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const [diff, raw, out, markdown] = ['files.json', 'raw.json', 'out.json', 'review.md'].map(p => path.join(dir, p));
  fs.writeFileSync(diff, JSON.stringify(files));
  fs.writeFileSync(raw, JSON.stringify(ready));
  const run = (...args) => {
    require('node:child_process').execFileSync(process.execPath, [
      require.resolve('./bot_post_review'), '--sanitize', diff, raw, out, 'success', ...args,
    ]);
    return JSON.parse(fs.readFileSync(out, 'utf8')).status;
  };
  assert.equal(run(), 'schema_invalid');
  assert.equal(run(markdown), 'schema_invalid');
  fs.writeFileSync(markdown, approve);
  assert.equal(run(markdown), 'succeeded');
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
  const out = sanitizeVerdict(raw, files, 'success', requestChanges);
  assert.equal(out.status, 'succeeded');
  assert.equal(out.verdict, 'changes_requested');
  assert.equal(out.findings_dropped, 0);
  assert.equal(out.findings.length, 5);
  assert.equal(out.findings[0].severity, 'major');
  assert.equal(out.findings[0].line, 11);
  assert.deepEqual(out.findings.slice(1, 3), [
    { unanchored: true, severity: 'major', message: 'Invalid line.' },
    { unanchored: true, severity: 'major', message: 'Missing file.' },
  ]);
  assert.equal(out.findings[4].path, 'old.cpp');
  assert.equal(out.findings[4].removed, true);
  // Mentions and issue refs are defused, emails stay intact.
  assert.match(out.summary, /@ alice/);
  assert.match(out.summary, /@ torchxpubot/);
  assert.match(out.summary, /# 123/);
  assert.match(out.summary, /intel\/torch-xpu-ops# 456/);
  assert.match(out.summary, /dev@intel\.com/);
  assert.match(out.findings[0].message, /@ bob # 99/);
});

test('sanitizeVerdict major always blocks, even with missing or malformed coordinates', () => {
  for (const anchor of [{}, { path: [], line: '11' }, { path: 'a.cpp', line: 999 }]) {
    const item = { ...anchor, severity: 'major', message: 'Fix @bob #99.' };
    const out = sanitizeVerdict({ ...ready, findings: [item] }, files, 'success', approve);
    assert.equal(out.verdict, 'changes_requested');
    assert.deepEqual(out.findings, [{ unanchored: true, severity: 'major', message: 'Fix @ bob # 99.' }]);
  }
  assert.equal(sanitizeVerdict({ ...ready, findings: [finding] }, files, 'success', approve).verdict, 'changes_requested');
});

test('sanitizeVerdict rejects invalid schema and requests without actionable major findings', () => {
  assert.equal(sanitizeVerdict(ready, files, 'failure').status, 'model_error');
  for (const raw of ['', '{bad', { ...ready, verdict: 'approve' }, { ...ready, summary: ' ' },
    { ...ready, findings: [finding, null] }, { ...ready, findings: [{ ...finding, severity: 'high' }] },
    { ...ready, findings: [{ ...finding, message: '\x00' }] }]) {
    assert.equal(sanitizeVerdict(raw, files, 'success', approve).status, 'schema_invalid');
  }
  for (const findings of [[], [{ ...finding, severity: 'minor' }]]) {
    const raw = { verdict: 'changes_requested', summary, findings };
    assert.equal(sanitizeVerdict(raw, files, 'success', requestChanges).status, 'schema_invalid');
  }
});

test('sanitizeVerdict caps inline anchors only, keeping overflow and prioritizing major', () => {
  const many = [{ ...finding, severity: 'info' }, { severity: 'major', message: 'Missing test.' },
    ...Array.from({ length: 26 }, (_, i) => ({ ...finding, message: `Finding ${i}` }))];
  const capped = sanitizeVerdict({ verdict: 'changes_requested', summary, findings: many }, files, 'success', requestChanges);
  assert.equal(capped.findings.length, 28);
  assert.equal(capped.findings[0].severity, 'major');
  assert.equal(capped.findings.filter(f => f.severity === 'major' && !f.body_only && !f.unanchored).length, 25);
  assert.deepEqual(capped.findings[26], { ...many.at(-1), body_only: true });
  assert.equal(capped.findings_dropped, 0);
});

test('sanitizeVerdict validates previous decisions and only links still-present blockers', () => {
  const previous = ['fixed', 'still_present', 'accepted_explanation', 'downgraded', 'unverified'].map((resolution, i) =>
    ({ thread_id: `T${i}`, resolution, reason: 'See @alice #42.' }));
  const linked = { ...finding, previous_thread_id: 'T1' };
  const raw = { verdict: 'changes_requested', summary, findings: [linked], previous_findings: previous };
  const out = sanitizeVerdict(raw, files, 'success', requestChanges);
  assert.deepEqual(out.previous_findings, previous.map(p => ({ ...p, reason: 'See @ alice # 42.' })));
  assert.deepEqual(out.findings, [linked]);
  for (const previous_findings of [null, {}, [null], [...previous, previous[0]],
    [{ ...previous[1], reason: ' ' }], [{ ...previous[1], resolution: 'unknown' }], [{ ...previous[1], thread_id: 1 }]]) {
    assert.equal(sanitizeVerdict({ ...raw, previous_findings }, files, 'success', requestChanges).status, 'schema_invalid');
  }
  for (const previous_thread_id of [1, '', 'T0', 'unknown']) {
    const findings = [{ ...finding, previous_thread_id }];
    assert.equal(sanitizeVerdict({ ...raw, findings }, files, 'success', requestChanges).status, 'schema_invalid');
  }
  assert.equal(sanitizeVerdict({ ...ready, previous_findings: previous }, files, 'success', approve).verdict, null);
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
    { unanchored: true, severity: 'major', message: 'Off diff.' },
    { unanchored: true, severity: 'info', message: 'FYI.' },
  ]);
  assert.equal(bodyOnly.comments, undefined);
  assert.match(bodyOnly.body, /Off diff\.[\s\S]*FYI\./);
  assert.doesNotMatch(bodyOnly.body, /undefined|\/blob\//);
  const { calls: [removed] } = await publish([{ ...finding, removed: true }]);
  assert.equal(removed.comments[0].side, 'LEFT');
  const { calls: [overflow] } = await publish([{ ...finding, body_only: true }]);
  assert.equal(overflow.comments, undefined);
  assert.match(overflow.body, /#L11[\s\S]*Use int64/);

  for (const opts of [{ labels: [] }, { draft: true }, { labels: [...inProgress, { name: 'ready for review' }] }]) {
    const { calls: [review] } = await publish([finding], opts);
    assert.equal(review.event, 'COMMENT');
  }
  const { calls: [clean] } = await publish([], { verdict: 'ready_for_human_review', summaryText: cleanSummary });
  assert.equal(clean.event, 'COMMENT');
  assert.equal(clean.comments, undefined);
});

test('suggestions alone never create threads and keep code fences inside the fold', async () => {
  const { calls: [review] } = await publish(['minor', 'info'].map(severity => ({
    ...finding, severity, message: 'Consider this.\n```cpp\nunclosed fence',
  })), { verdict: 'ready_for_human_review' });
  assert.equal(review.comments, undefined);
  const { body } = review;
  assert.match(body, /2 non-blocking findings/);
  assert.match(body, /\\`\\`\\`cpp/);
  assert.match(body, /\n<\/details>/);
});

test('only explicit thread IDs reuse discussions; reply once and leave still-present reviews visible', async () => {
  const oldBot = { id: 1, node_id: 'PRR_old', user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', commit_id: sha, body: oldReviewBody };
  const restComments = [
    { id: 101, pull_request_review_id: 1, path: 'a.cpp', line: 10, side: 'RIGHT', html_url: 'https://github.com/intel/torch-xpu-ops/pull/42#discussion_r101', user: { login: 'torchxpubot' }, reactions: { total_count: 0 } },
    { id: 102, pull_request_review_id: 1, in_reply_to_id: 101, path: 'a.cpp', line: 10, side: 'RIGHT', user: { login: 'author' }, reactions: { total_count: 0 } },
  ];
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

test('422 fallback tries major inline -> body only -> COMMENT -> issue comment', async () => {
  const minor = { path: 'a.cpp', line: 41, severity: 'minor', message: 'Rename variable.' };
  const { calls: c1 } = await publish([finding, minor], { errors: [422] });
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
    restComments: [{ id: 101, pull_request_review_id: 1, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } }],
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

test('a new discussion during inference prevents publication and withdrawal', async () => {
  const { calls, outcome } = await publish([], {
    verdict: 'ready_for_human_review', expectedDigest: postReview.threadDigest([]),
    threads: [makeThread()], previous_findings: [{ thread_id: 'T1', resolution: 'fixed', reason: 'Fixed.' }],
  });
  assert.equal(outcome.status, 'incomplete');
  assert.equal(calls.length, 1);
  assert.match(calls[0].body, /incomplete/);
});

test('clean publication fails closed for missing decisions, unverified state and objections', async () => {
  const clean = { verdict: 'ready_for_human_review', summaryText: cleanSummary };
  const fixed = [{ thread_id: 'T1', resolution: 'fixed', reason: 'Fixed.' }];
  for (const opts of [
    {}, { graphqlErrors: ['offline'] }, { previous_findings: [{ thread_id: 'T1', resolution: 'unverified' }] },
    { previous_findings: [{ thread_id: 'T1', resolution: 'still_present' }] },
    { previous_findings: fixed, threads: [makeThread({ commentCount: 2 })], restCommentsError: true },
    { previous_findings: fixed, threads: [makeThread({ commentCount: 2 })],
      restComments: [{ in_reply_to_id: 101, user: { login: 'maintainer' } }] },
  ]) {
    const { calls, outcome } = await publish([], { ...clean, threads: [makeThread()], ...opts });
    assert.equal(outcome.status, 'incomplete');
    assert.ok(!calls.some(c => c.op));
  }
  await assert.rejects(publish([], { ...clean, threads: [makeThread()], previous_findings: fixed, stickyResolve: ['T1'] }), /resolution.*T1/);
});

test('fallback also replies to accepted explanations, resolves settled threads and verifies withdrawal', async () => {
  const { calls, outcome } = await publish([], {
    verdict: 'ready_for_human_review', summaryText: cleanSummary, errors: [422],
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

test('opt-out verifies every bot root including replied threads, never human roots, and rechecks label', async () => {
  const opts = { run: postReview.resolveOptedOutBotThreads, labels: [{ name: 'no automated review' }] };
  const threads = [makeThread({ commentCount: 3 }), makeThread({ id: 'T2', rootId: 102 }),
    makeThread({ id: 'H', author: 'maintainer' }), makeThread({ id: 'R', isResolved: true })];
  const fetched = await publish([], { run: postReview.fetchBotThreads, threads });
  assert.deepEqual(fetched.outcome[0], { id: 'T1', isResolved: false, rootCommentId: 101, reviewId: 1,
    commentCount: 3, body: 'Use int64.', path: 'a.cpp', line: 11, updatedAt: undefined });
  assert.equal(fetched.outcome.length, 3);
  const stale = await publish([], { ...opts, threads, live: [{}, { labels: [] }] });
  assert.deepEqual(stale.outcome, { resolved: 0, stale: true });
  assert.deepEqual(stale.calls, []);
  const result = await publish([], { ...opts, threads });
  assert.deepEqual(result.outcome, { resolved: 2, stale: false, discussions: [101] });
  assert.deepEqual(result.calls.map(c => c.id), ['T1', 'T2']);
  await assert.rejects(publish([], { ...opts, threads: [makeThread()], stickyResolve: ['T1'] }), /resolution.*T1/);
  await assert.rejects(publish([], { ...opts, graphqlErrors: ['offline'] }), /Could not read/);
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
      restComments: [
        { id: 401, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } },
        { id: 402, user: { login: 'torchxpubot' }, reactions: { total_count: 0 } },
      ],
    });
    assert.equal(outcome.status, 'retracted');
    assert.deepEqual(calls.filter(c => c.op === 'dismiss').map(c => c.review_id), [10]);
    assert.deepEqual(calls.filter(c => c.op === 'resolve').map(c => c.id), ['T_NEW']);
    assert.deepEqual(calls.filter(c => c.op === 'minimize').map(c => c.id), ['PRR_new']);
  }
});

test('retract a stale fallback comment and fail if stale request withdrawal is not verified', async () => {
  const changed = { head: { sha: 'b'.repeat(40) } };
  const { calls, outcome } = await publish([], {
    verdict: 'ready_for_human_review', summaryText: cleanSummary, errors: [422], live: [{}, {}, changed],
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
  assert.match(withDropped, /2 findings omitted during validation; see the review job\./);
});
