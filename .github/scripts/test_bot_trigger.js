// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');

const gate = fs.readFileSync(`${__dirname}/../workflows/bot_review_label.yml`, 'utf8');
const demoteCapture = fs.readFileSync(`${__dirname}/../workflows/bot_review_demote.yml`, 'utf8');
const bot = fs.readFileSync(`${__dirname}/../workflows/bot.yml`, 'utf8');
const workspace = path.resolve(__dirname, '../..');

// Run the actual github-script steps with a fake GitHub client.
function step(yaml, marker) {
  const script = yaml.split(marker)[1].split('script: |\n')[1].split(/\n(?= {0,10}\S)/)[0];
  const AsyncFunction = (async () => {}).constructor;
  const fn = new AsyncFunction('context', 'github', 'core', 'process', 'require', script);
  return (ctx, gh, core, proc = { env: { GITHUB_WORKSPACE: workspace } }, load = require) => fn(ctx, gh, core, proc, load);
}

const enter = step(gate, '\n  auto-enter:');
const trigger = step(gate, '\n  trigger:');
const recover = step(gate, '\n  recover:');
const { reviewInput } = require('./bot_review_input');
const demote = step(gate, '\n  demote:');
const swap = step(gate, '\n  opt-out:');
const parse = step(bot, '- name: Parse Command');
const pr = { number: 42, head: { sha: 'abc' }, state: 'open', draft: false, user: { login: 'dev' }, author_association: 'CONTRIBUTOR', labels: [] };
const repo = { owner: 'intel', repo: 'torch-xpu-ops' };
const context = { repo, payload: { pull_request: pr, repository: { default_branch: 'main' } } };
function client(data, role = 'write') {
  const writes = [];
  return { writes, paginate: async () => [], rest: {
    pulls: { get: async () => ({ data }) },
    repos: {
      listCommitStatusesForRef: async () => ({ data: [] }),
      getCollaboratorPermissionLevel: async () => {
        if (role instanceof Error) throw role;
        return { data: { role_name: role } };
      },
    },
    issues: {
      addLabels: async ({ labels }) => writes.push(['add', labels]),
      removeLabel: async ({ name }) => writes.push(['remove', name]),
    },
    actions: { createWorkflowDispatch: async request => writes.push(['dispatch', request]),
      listWorkflowRuns: async () => ({ data: { workflow_runs: [] } }) },
  } };
}
const progress = { name: 'in progress' };
const ready = { name: 'ready for review' };
const optOut = { name: 'no automated review' };

test('ready events enter the gate and dispatch on a separate review queue', () => {
  const events = gate.match(/pull_request_target:\s+types: \[([^\]]+)\]/)[1].split(/,\s*/);
  for (const event of ['opened', 'ready_for_review', 'labeled', 'synchronize', 'reopened']) {
    assert.ok(events.includes(event), event);
  }
  const auto = gate.split('\n  auto-enter:')[1].split('\n    concurrency:')[0];
  assert.ok(auto.includes(`contains(fromJSON('["opened", "ready_for_review", "synchronize", "reopened"]'), github.event.action)`));
  assert.ok(!auto.includes('author_association'), 'auto-enter if must not rely on webhook author_association');
  assert.match(bot, /\n  workflow_dispatch:\s+inputs:\s+pr_number:/);
  const parseIf = bot.split('\n  parse-command:')[1].split('\n    permissions:')[0];
  assert.ok(parseIf.includes(`(github.event_name == 'workflow_dispatch' && github.ref == format('refs/heads/{0}', github.event.repository.default_branch))`));
  const group = bot.split('\nconcurrency:\n  group: ')[1].split('\n')[0];
  assert.ok(group.includes("|| inputs.pr_number }}${{ github.event_name == 'workflow_dispatch' && '-auto-review' ||"));
  assert.ok(group.includes("startsWith(github.event.comment.body, '@torchxpubot review')"));
  assert.ok(group.includes("startsWith(github.event.comment.body, '@torchxpubot pr-review')"));
  assert.match(bot, /\nrun-name: >-\n[\s\S]*?bot review PR #\{0\}/);
  const parsePerms = bot.split('\n  parse-command:')[1].split('\n    outputs:')[0];
  assert.match(parsePerms, /\n      actions: read\b/);
  assert.match(parsePerms, /\n      statuses: read\b/);
  const reviewJob = bot.split('\n  review:\n')[1].split('\n  review-post:\n')[0];
  assert.match(reviewJob, /\n    concurrency:\n      group: bot-review-\$\{\{ needs\.parse-command\.outputs\.pr_number \}\}\n      cancel-in-progress: false\b/);
  assert.match(reviewJob, /bot_review_verdict\.js --prep-diff/);
  assert.match(reviewJob, /bot_review_verdict\.js --sanitize .*review-output\/verdict\.json .*\/tmp\/stage-a-review\.md/);
  assert.match(reviewJob, /bot_review_verdict\.js --merge-exec/);
  assert.equal((reviewJob.match(/allowed_non_write_users: \$\{\{ needs\.parse-command\.outputs\.non_write_review == 'true' && needs\.parse-command\.outputs\.actor \|\| '' \}\}/g) || []).length, 2);
  const schema = JSON.parse(reviewJob.match(/--json-schema '([^']+)'/)[1]);
  assert.ok(schema.required.includes('previous_findings'));
  assert.deepEqual(schema.properties.findings.items.properties.severity.enum, ['blocking', 'non_blocking']);
  const reviewPost = bot.split('\n  review-post:\n')[1].split('\n  ut-check:\n')[0];
  assert.match(reviewPost, /review-output\/verdict\.json/);
  assert.match(reviewPost, /group: bot-review-publish-\$\{\{ needs\.parse-command\.outputs\.pr_number \}\}/);
  assert.match(reviewPost, /if: success\(\) && steps\.post\.outputs\.status_id != ''/);
  assert.match(reviewPost, /--status-id \$\{\{ steps\.post\.outputs\.status_id \}\}/);
  assert.doesNotMatch(reviewPost, /parseGate/);
  const skill = fs.readFileSync(`${__dirname}/../../.claude/skills/pr-review/SKILL.md`, 'utf8');
  assert.doesNotMatch(skill, /<!-- bot:findings -->/);
});

test('ready for review blocks all automatic triggers in the event snapshot', () => {
  const condition = gate.split('\n  trigger:\n    if: |')[1].split('\n    concurrency:')[0];
  const normalize = text => text.trim().replace(/\s+/g, ' ');
  assert.equal(normalize(condition), normalize(`
    github.repository_owner == 'intel' && (
    (github.event_name == 'issue_comment' && github.event.issue.pull_request &&
     startsWith(github.event.comment.body, 'Review evidence:') &&
     contains(github.event.issue.labels.*.name, 'in progress') &&
     !contains(github.event.issue.labels.*.name, 'no automated review') &&
     !contains(github.event.issue.labels.*.name, 'ready for review')) ||
    (github.event_name == 'pull_request_target' &&
    !github.event.pull_request.draft &&
    !contains(github.event.pull_request.labels.*.name, 'no automated review') &&
    !contains(github.event.pull_request.labels.*.name, 'ready for review') &&
    (
      (github.event.action == 'labeled' && github.event.label.name == 'in progress') ||
      (contains(fromJSON('["synchronize", "reopened", "ready_for_review", "edited"]'), github.event.action) &&
       contains(github.event.pull_request.labels.*.name, 'in progress'))
    )))`));
});

test('eligible PR enters once and dispatches review without a comment', async () => {
  for (const role of ['triage', 'write', 'maintain', 'admin']) {
    // Private org members get CONTRIBUTOR/NONE in webhook author_association.
    const github = client({ ...pr, author_association: 'CONTRIBUTOR' }, role);
    await enter(context, github, { warning() {} });
    assert.deepEqual(github.writes, [['add', ['in progress']]], role);
  }
  const active = client({ ...pr, labels: [progress] });
  await enter(context, active, { warning() {} });
  await trigger(context, active);
  const { fingerprint } = active.writes[0][1].inputs;
  assert.match(fingerprint, /^[a-f0-9]{64}$/);
  const request = { ...repo, workflow_id: 'bot.yml', ref: 'main', inputs: { pr_number: '42', fingerprint, enter: 'false' } };
  assert.deepEqual(active.writes, [['dispatch', request]]);
  const outputs = {};
  await parse({ repo, eventName: 'workflow_dispatch', payload: request }, active, {
    setOutput: (key, value) => { outputs[key] = value; },
  });
  assert.equal(outputs.command, 'review');
  assert.equal(outputs.authorized, 'true');
  assert.equal(outputs.pr_number, '42');
});

test('description, evidence and push each dispatch once; queued and completed duplicates stop', async () => {
  const live = { ...pr, labels: [progress], body: 'Benchmark 3 ms' };
  const github = client(live);
  const edit = { repo, payload: { ...context.payload, action: 'edited', pull_request: live,
    changes: { body: { from: 'Benchmark 4 ms' } } } };
  await trigger(edit, github);
  const first = github.writes[0][1];
  const key = first.inputs.fingerprint;
  github.rest.actions.listWorkflowRuns = async () => ({ data: { workflow_runs: [{ display_title: `bot review PR #42 ${key}` }] } });
  await trigger(edit, github);
  github.rest.actions.listWorkflowRuns = client(pr).rest.actions.listWorkflowRuns;
  github.rest.repos.listCommitStatusesForRef = async () => ({ data: [
    { context: 'bot-review', creator: { login: 'torchxpubot' }, target_url: `https://job#input-42-${key}` },
  ] });
  await trigger(edit, github);
  const queued = () => parse({ repo, eventName: 'workflow_dispatch', payload: first }, github, { setOutput: assert.fail });
  await queued();
  const comment = { id: 3, user: { type: 'User', login: 'lead' }, body: 'Review evidence: 2 ms' };
  const event = { repo, payload: { repository: context.payload.repository, issue: { ...live, pull_request: {} }, comment } };
  github.paginate = async () => [comment];
  await trigger(event, { ...github, rest: { ...github.rest, repos: client(pr, 'read').rest.repos } });
  await trigger(event, github);
  await queued();
  live.head = { sha: 'def' };
  await trigger(context, github);
  live.labels.push(optOut);
  await trigger(event, github);
  assert.equal(github.writes.length, 3);
  assert.equal(new Set(github.writes.map(([, r]) => r.inputs.fingerprint)).size, 3);
});

test('external, lookup-error, draft, closed and already labeled PRs do not auto-enter', async () => {
  for (const [change, role] of [
    [{}, 'read'], [{}, ''], [{}, new Error('404')],
    [{ draft: true }, 'write'], [{ state: 'closed' }, 'write'],
    [{ labels: [optOut] }, 'write'], [{ labels: [ready] }, 'write'],
  ]) {
    const github = client({ ...pr, ...change }, role);
    await enter(context, github, { warning() {} });
    assert.deepEqual(github.writes, []);
  }
});

test('external non-draft PRs request reviewers from external_pr_triage_reviewers on opened or ready_for_review', async () => {
  const rulesYaml = fs.readFileSync(`${__dirname}/../merge_rules.yaml`, 'utf8');
  const makeGh = (data, role) => {
    const gh = client(data, role);
    gh.rest.repos.getContent = async () => ({
      data: { content: Buffer.from(rulesYaml, 'utf8').toString('base64') },
    });
    gh.rest.pulls.requestReviewers = async ({ reviewers }) => gh.writes.push(['requestReviewers', reviewers]);
    return gh;
  };
  for (const action of ['opened', 'ready_for_review']) {
    const gh = makeGh(pr, 'none');
    await enter({ ...context, payload: { ...context.payload, action } }, gh, { warning() {} });
    assert.deepEqual(gh.writes, [['requestReviewers', ['EikanWang', 'guangyey']]], action);
  }
  // Already requested, synchronize, bots, and lookup errors do not request reviewers.
  for (const [action, data, role] of [
    ['ready_for_review', { ...pr, requested_reviewers: [{ login: 'EikanWang' }, { login: 'guangyey' }] }, 'none'],
    ['synchronize', pr, 'none'],
    ['opened', { ...pr, user: { login: 'dependabot[bot]', type: 'Bot' } }, 'none'],
    ['opened', pr, new Error('500')],
  ]) {
    const gh = makeGh(data, role);
    await enter({ ...context, payload: { ...context.payload, action } }, gh, { warning() {} });
    assert.deepEqual(gh.writes, [], `${action}/${role}`);
  }
});

test('queued triggers and dispatches recheck each live gate condition', async () => {
  for (const change of [{ draft: true }, { state: 'closed' }, { labels: [] },
    { labels: [progress, optOut] }, { labels: [progress, ready] }]) {
    const github = client({ ...pr, labels: [progress], ...change });
    await trigger(context, github);
    const outputs = [];
    await parse({ eventName: 'workflow_dispatch', payload: { inputs: { pr_number: '42' } } }, github,
      { setOutput: (...args) => outputs.push(args) });
    assert.deepEqual(github.writes, []);
    assert.deepEqual(outputs, []);
  }
});

test('dual-label events neither change labels nor dispatch a review', async () => {
  const both = { ...pr, labels: [progress, ready] };
  for (const action of ['labeled', 'synchronize', 'reopened', 'ready_for_review']) {
    const event = { ...context, payload: { ...context.payload, action, pull_request: both,
      sender: { login: 'maintainer' }, label: progress } };
    const github = client(both);
    await trigger(event, github);
    assert.deepEqual(github.writes, [], action);
  }
});

const skip = step(bot, '\n  review-skip:');
const command = { repo, payload: { issue: pr, comment: { user: { login: 'writer' } } } };

function skipClient(labels, actor = 'writer', draft = false) {
  const github = client({ ...pr, labels, draft });
  github.rest.repos.getCollaboratorPermissionLevel = async ({ username }) => ({
    data: { role_name: username === 'writer' ? 'write' : 'triage' },
  });
  github.comments = [];
  github.paginate = async fn => fn();
  github.rest.issues = {
    listEvents: async () => ['writer', actor].map(login => ({ event: 'labeled', label: optOut, actor: { login } })),
    createComment: async ({ body }) => github.comments.push(body),
    addLabels: async request => labels.push(request.labels[0] === optOut.name ? optOut : ready),
    removeLabel: async ({ name }) => labels.splice(labels.findIndex(l => l.name === name), 1),
  };
  github.rest.pulls.listReviews = async () => [];
  github.threads = [];
  github.graphql = async (query, { id }) => {
    if (query.includes('resolveReviewThread')) {
      if (!github.stuck) github.threads.find(t => t.id === id).isResolved = true;
      return { resolveReviewThread: { thread: { isResolved: true } } };
    }
    return { repository: { pullRequest: { reviewThreads: {
      nodes: github.threads, pageInfo: { hasNextPage: false },
    } } } };
  };
  return github;
}

test('opt-out checks the current labeler, and rechecks commands even when already labeled', async () => {
  const core = { warning() {}, setOutput() {} };
  const labels = [progress, optOut];
  const github = skipClient(labels, 'triager');
  await swap(context, github, core);
  assert.deepEqual(labels, [progress]);
  assert.match(github.comments[0], /Removed.*write/);
  labels.push(optOut);
  await assert.rejects(skip({ repo, payload: { issue: pr, comment: { user: { login: 'triager' } } } }, github, core), /requires write/);
  assert.deepEqual(labels, [progress, optOut]);
  await skip(command, github, core);
  assert.deepEqual(labels, [optOut, ready]);
  github.rest.repos.getCollaboratorPermissionLevel = async () => { throw new Error('offline'); };
  await assert.rejects(swap(context, github, core), /offline/);
  assert.deepEqual(labels, [optOut, ready]);
});

test('opt-out withdraws bot change requests before promoting and resumes partial swaps', async () => {
  const optOutJob = gate.split('\n  opt-out:\n')[1].split('\n  remind-gate:\n')[0];
  assert.match(optOutJob, /\n    permissions:\n      contents: read\b/);
  assert.match(optOutJob, /group: bot-review-publish-\$\{\{ github\.event\.pull_request\.number \}\}\n      cancel-in-progress: false\n      queue: max/);
  assert.match(bot.split('\n  review-skip:\n')[1], /group: bot-review-publish-\$\{\{ needs\.parse-command\.outputs\.pr_number \}\}\n      cancel-in-progress: false\n      queue: max/);
  const labels = [progress, optOut];
  const reviews = [
    { id: 7, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: '<!-- bot:review -->\nblocking' },
    { id: 8, user: { login: 'human' }, state: 'CHANGES_REQUESTED', body: 'human feedback' },
  ];
  const dismissed = [];
  const github = skipClient(labels);
  github.rest.pulls.listReviews = async () => reviews.map(r => ({ ...r }));
  github.rest.pulls.dismissReview = async ({ review_id }) => {
    dismissed.push(review_id);
    reviews.find(r => r.id === review_id).state = 'DISMISSED';
  };
  const outputs = [];
  const core = { setOutput: (...args) => outputs.push(args), warning() {} };
  const remove = github.rest.issues.removeLabel;
  github.rest.issues.removeLabel = async () => { throw Object.assign(new Error(), { status: 500 }); };
  await assert.rejects(swap(context, github, core), { status: 500 });
  assert.deepEqual(dismissed, [7]);
  assert.deepEqual(outputs, []);
  github.rest.issues.removeLabel = remove;
  await swap(context, github, core);
  assert.deepEqual(labels, [optOut, ready]);
  assert.deepEqual(outputs, [['promoted', 'true']]);

  // If bot withdrawal fails on opt-out, do not promote.
  const stuckReviews = [{ id: 9, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: '<!-- bot:review -->\nx' }];
  const stuckLabels = [progress, optOut];
  const stuckGh = skipClient(stuckLabels);
  stuckGh.rest.pulls.listReviews = async () => stuckReviews;
  stuckGh.rest.pulls.dismissReview = async () => { throw Object.assign(new Error('500'), { status: 500 }); };
  await assert.rejects(swap(context, stuckGh, core), /Could not confirm withdrawal.*9/);
  assert.deepEqual(stuckLabels, [progress, optOut]);
  assert.match(stuckGh.comments[0], /Remaining blockers: .*9.*--skip/);

  // Draft PR opted out: withdraw bot request, do not add `ready for review`.
  const draftReviews = [{ id: 12, user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED', body: '<!-- bot:review -->\nx' }];
  const draftLabels = [optOut];
  const draftGh = skipClient(draftLabels, 'torchxpubot', true);
  draftGh.rest.pulls.listReviews = async () => draftReviews.map(r => ({ ...r }));
  draftGh.rest.pulls.dismissReview = async ({ review_id }) => {
    draftReviews.find(r => r.id === review_id).state = 'DISMISSED';
  };
  const draftOut = [];
  await swap(context, draftGh, { setOutput: (...a) => draftOut.push(a), warning() {} });
  assert.equal(draftReviews[0].state, 'DISMISSED');
  assert.deepEqual(draftLabels, [optOut]);
  assert.deepEqual(draftOut, []);
});

test('skip verifies threads before promotion and retries without a new label event', async () => {
  const labels = [progress];
  const github = skipClient(labels, 'torchxpubot');
  github.threads = ['torchxpubot', 'human'].map(login => ({
    id: login, isResolved: false, comments: { totalCount: 1, nodes: [{
      author: { login }, databaseId: 7, pullRequestReview: { databaseId: 8, body: '<!-- bot:review -->' },
    }] },
  }));
  const outputs = [];
  const core = { warning() {}, setOutput: (...args) => outputs.push(args) };
  github.stuck = true;
  await assert.rejects(skip(command, github, core), /resolution.*torchxpubot/);
  assert.deepEqual(labels, [progress, optOut]);
  assert.deepEqual(outputs, []);
  assert.match(github.comments[0], /torchxpubot.*Retry/);
  github.stuck = false;
  await skip(command, github, core);
  assert.deepEqual(labels, [optOut, ready]);
  assert.deepEqual(github.threads.map(t => t.isResolved), [true, false]);
  assert.match(github.comments[1], /threads resolved: 1/);
  await swap(context, github, core);
  assert.equal(github.comments.length, 2);
  assert.deepEqual(outputs, [['promoted', 'true']]);
});

test('publisher does not promote when opt-out disappears during verification', async () => {
  const { skipReview } = require('./bot_review_skip.js');
  const labels = [progress, optOut];
  const github = skipClient(labels);
  const graphql = github.graphql;
  github.graphql = async (...args) => {
    if (labels.includes(optOut)) labels.pop();
    return graphql(...args);
  };
  await skipReview(github, {}, { ...repo, pull_number: 42 });
  assert.deepEqual(labels, [progress]);
  assert.deepEqual(github.comments, []);
});

test('demotion ignores torchxpubot, retries transient errors, notifies on failed removal, and tolerates 404', async () => {
  assert.match(gate.split('\n  demote:')[1], /\n\s+retries:\s+[1-9]/);
  assert.match(demoteCapture, /github\.event\.review\.user\.login != 'torchxpubot'/);
  const run = { env: { RUN_TITLE: 'bot-review demote PR 42' } };
  const botOnly = client({ ...pr, user: { login: 'author' }, labels: [ready] });
  botOnly.paginate = async () => [{ user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED' }];
  botOnly.rest.repos = { getCollaboratorPermissionLevel: async () => ({ data: { role_name: 'write' } }) };
  await demote(context, botOnly, {}, run);
  assert.deepEqual(botOnly.writes, []);

  const github = client({ ...pr, user: { login: 'author' }, labels: [ready] });
  github.paginate = async () => [
    { user: { login: 'torchxpubot' }, state: 'CHANGES_REQUESTED' },
    { user: { login: 'reviewer' }, state: 'CHANGES_REQUESTED' },
  ];
  github.rest.repos = { getCollaboratorPermissionLevel: async () => ({ data: { role_name: 'write' } }) };
  for (const status of [404, 500]) {
    const calls = [];
    const comments = [];
    github.rest.issues = {
      addLabels: async ({ labels }) => calls.push(...labels),
      removeLabel: async ({ name }) => { calls.push(name); throw Object.assign(new Error(), { status }); },
      createComment: async ({ body }) => { calls.push('comment'); comments.push(body); },
    };
    const result = demote(context, github, { warning() {} }, run);
    if (status === 500) await assert.rejects(result, { status });
    else await result;
    assert.deepEqual(calls, [progress.name, ready.name, 'comment']);
    assert.equal(comments.length, 1);
    if (status === 500) assert.match(comments[0], /removing `ready for review` failed/);
    else assert.match(comments[0], /Address the requested changes and push/);
  }
  const warnings = [];
  github.rest.issues = {
    addLabels: async () => {},
    removeLabel: async () => { throw Object.assign(new Error('boom'), { status: 500 }); },
    createComment: async () => { throw new Error('comment failed'); },
  };
  await assert.rejects(demote(context, github, { warning: msg => warnings.push(msg) }, run), { status: 500 });
  assert.equal(warnings.length, 1);
});

test('only a verified successful publication outputs the status id for promotion', async () => {
  const post = step(bot.replaceAll('${{ needs.parse-command.outputs.pr_number }}', '42')
    .replaceAll('${{ needs.review.result }}', 'success'), '- name: Post PR review');
  for (const state of ['published', 'incomplete', 'retracted', 'model_error', 'missing']) {
    const github = client({ ...pr, head: { sha: 'abc' }, labels: [progress] });
    github.rest.actions.listJobsForWorkflowRun = async () => ({ data: { jobs: [] } });
    const statuses = [], outputs = [], failures = [];
    github.rest.repos.createCommitStatus = async s => { statuses.push(s.state); return { data: { id: 123 } }; };
    const files = {
      existsSync: () => state !== 'missing',
      readFileSync: name => JSON.stringify(name.endsWith('execution.json') ? [{ subtype: 'success', total_cost_usd: 1 }] : {
        status: state === 'model_error' ? state : 'succeeded', verdict: 'ready_for_human_review', previous_findings: [],
      }),
    };
    await post({ ...context, runId: 9001 }, github, {
      setOutput: (...args) => outputs.push(args), setFailed: msg => failures.push(msg),
    }, { env: { REVIEW_SHA: 'abc', REVIEW_INPUT: (await reviewInput(github, repo, pr)).fingerprint,
      GITHUB_WORKSPACE: workspace, THREAD_DIGEST: 'digest' } }, name => name === 'fs' ? files :
      name.endsWith('bot_review_input.js') ? require(name) : async (_, __, args) => {
      assert.deepEqual(args.previous_findings, []);
      assert.equal(args.expectedDigest, 'digest');
      assert.equal(args.runId, '9001');
      return { status: state };
    });
    assert.deepEqual(outputs, state === 'published' ? [['status_id', 123]] : state === 'retracted' ? [] : [['incomplete', 'true']]);
    assert.deepEqual(statuses, state === 'retracted' ? [] : [state === 'published' ? 'success' : 'failure']);
    assert.equal(failures.length, ['published', 'retracted'].includes(state) ? 0 : 1);
  }
});

test('recover a current cancelled run once; retry only publication after inference', async () => {
  const live = { ...pr, labels: [progress] };
  const github = client(live);
  const { fingerprint } = await reviewInput(github, repo, live);
  const run = { id: 901, display_title: `bot review PR #42 ${fingerprint}`, path: '.github/workflows/bot.yml',
    event: 'workflow_dispatch', head_branch: 'main', head_repository: { id: 17 }, run_attempt: 1, conclusion: 'cancelled' };
  const invoke = () => recover({ repo, payload: { workflow_run: run, repository: { id: 17, default_branch: 'main' } } }, github);
  const jobs = [{ name: 'review', conclusion: 'cancelled' }, { name: 'review-post', id: 33, conclusion: 'success' }];
  const actions = github.rest.actions;
  actions.listJobsForWorkflowRun = async () => ({ data: { jobs } });
  let attempt = 1;
  actions.getWorkflowRun = async () => ({ data: { run_attempt: attempt, status: 'completed' } });
  actions.reRunWorkflow = async r => { github.writes.push(r.run_id); attempt++; };
  github.request = async (route, r) => { assert.match(route, /jobs.*rerun/); github.writes.push(r.job_id); attempt++; };
  await invoke();
  await invoke();
  attempt = 1;
  run.conclusion = 'failure';
  jobs[0].conclusion = 'success';
  jobs[1].conclusion = 'failure';
  await invoke();
  run.run_attempt = 2;
  attempt = 1;
  await invoke();
  run.run_attempt = 1;
  live.labels.push(optOut);
  await invoke();
  live.labels.pop();
  live.body = 'new evidence';
  await invoke();
  live.body = '';
  live.head = { sha: 'new' };
  await invoke();
  live.head = pr.head;
  github.rest.repos.listCommitStatusesForRef = async () => ({ data: [
    { context: 'bot-review', creator: { login: 'torchxpubot' }, target_url: 'https://github.com/intel/torch-xpu-ops/actions/runs/902' },
  ] });
  await invoke();
  github.rest.repos.listCommitStatusesForRef = async () => ({ data: [] });
  actions.listWorkflowRuns = async () => ({ data: { workflow_runs: [{ ...run, id: 902 }] } });
  await invoke();
  assert.deepEqual(github.writes, [901, 33]);
});

test('retrying review-post after a failed status write reuses the review and emits status_id only after success', async () => {
  const post = step(bot.replaceAll('${{ needs.parse-command.outputs.pr_number }}', '42')
    .replaceAll('${{ needs.review.result }}', 'success'), '- name: Post PR review');
  const postReview = require('./bot_post_review.js');
  const sha = 'a'.repeat(40);
  const reviews = [], created = [];
  let failStatus = true;
  const github = {
    paginate: async fn => fn(),
    graphql: async () => ({ repository: { pullRequest: { reviewThreads: { pageInfo: { hasNextPage: false }, nodes: [] } } } }),
    rest: {
      actions: { listJobsForWorkflowRun: async () => ({ data: { jobs: [] } }) },
      pulls: {
        get: async () => ({ data: { ...pr, head: { sha }, labels: [progress] } }),
        listReviews: async () => reviews.map(r => ({ ...r })),
        listReviewComments: async () => [],
        createReview: async req => {
          created.push(req);
          const r = { id: 10 + reviews.length, node_id: 'PRR_10', user: { login: 'torchxpubot' },
            state: 'COMMENTED', commit_id: req.commit_id, body: req.body };
          reviews.push(r);
          return { data: r };
        },
      },
      issues: { listComments: async () => [] },
      repos: {
        listCommitStatusesForRef: async () => ({ data: [] }),
        createCommitStatus: async () => {
          if (failStatus) throw Object.assign(new Error('500'), { status: 500 });
          return { data: { id: 777 } };
        },
      },
    },
  };
  const files = {
    existsSync: () => true,
    readFileSync: name => JSON.stringify(name.endsWith('execution.json') ? [{ subtype: 'success', total_cost_usd: 1 }] : {
      status: 'succeeded', verdict: 'ready_for_human_review', summary: 'Looks good.', findings: [], previous_findings: [],
    }),
  };
  const outputs = [];
  const env = { env: { REVIEW_SHA: sha, REVIEW_INPUT: 'b'.repeat(64), STARTED_AT: '2026-12-25T07:00:00Z', THREAD_DIGEST: postReview.threadDigest([]), GITHUB_WORKSPACE: workspace } };
  const loader = name => name === 'fs' ? files : require(name);
  env.env.REVIEW_INPUT = (await reviewInput(github, repo, { ...pr, head: { sha } })).fingerprint;
  const core = { setOutput: (...args) => outputs.push(args), setFailed() {}, warning() {}, info() {} };
  await assert.rejects(post({ ...context, runId: 9001 }, github, core, env, loader), { status: 500 });
  assert.ok(created[0].body.includes(`<!-- bot:input:${env.env.REVIEW_INPUT} -->`));
  assert.equal(created.length, 1);
  assert.deepEqual(outputs, []);
  failStatus = false;
  await post({ ...context, runId: 9001 }, github, core, env, loader);
  assert.equal(created.length, 1);
  assert.deepEqual(outputs, [['status_id', 777]]);
  await post({ ...context, runId: 9000 }, github, core, env, loader);
  await post({ ...context, runId: 9002 }, github, core, { env: { ...env.env, REVIEW_INPUT: 'stale' } }, loader);
  assert.equal(created.length, 1);
  assert.deepEqual(outputs, [['status_id', 777]]);
  // "Re-run all jobs" keeps runId but produces a new STARTED_AT: must publish fresh.
  await post({ ...context, runId: 9001 }, github, core, { env: { ...env.env, STARTED_AT: '2026-12-25T07:10:00Z' } }, loader);
  assert.equal(created.length, 2);
});

test('manual review rejects when a review for the PR is already queued or running', async () => {
  const runParse = async ({
    body = '@torchxpubot review', assoc = 'MEMBER', commenter = 'dev', author = 'dev',
    prState = { labels: [progress] }, runId = 200, runs = [], jobsByRun = {}, role = assoc === 'MEMBER' ? 'write' : 'read',
    reviews = [], replies = [], description = 'Blocking issues found',
  } = {}) => {
    const outputs = {};
    const github = { paginate: async fn => fn(), rest: {
      repos: { ...client(pr, role).rest.repos, getCombinedStatusForRef: async () => ({ data: {
        statuses: [{ context: 'bot-review', description, created_at: '2026-12-22T00:00:01Z' }],
      } }) },
      issues: { listComments: () => [] },
      pulls: { listReviews: () => reviews, listReviewComments: () => replies,
        get: async () => ({ data: { ...pr, head: { sha: 'abc' }, user: { login: author }, ...prState } }) },
      actions: {
        listWorkflowRuns: async ({ status }) => ({ data: { workflow_runs: runs.filter(r => r.status === status) } }),
        listJobsForWorkflowRun: async ({ run_id }) => ({ data: { jobs: jobsByRun[run_id] || [] } }),
      },
    } };
    await parse({
      repo, runId, eventName: 'issue_comment',
      payload: {
        comment: { body, user: { login: commenter }, author_association: assoc },
        issue: { number: 42, state: 'open', pull_request: {}, labels: prState.labels || [], user: { login: author } },
      },
    }, github, { setOutput: (k, v) => { outputs[k] = v; } });
    return outputs;
  };
  const running = { id: 100, status: 'in_progress', display_title: 'bot review PR #42', html_url: 'https://example/run/100' };
  const queued = { id: 150, status: 'queued', display_title: 'bot review PR #42', html_url: 'https://example/run/150' };

  // Active review job -> rejected with link to the active run.
  let out = await runParse({ runs: [running], jobsByRun: { 100: [{ name: 'review', status: 'in_progress' }] } });
  assert.equal(out.command, 'invalid');
  assert.match(out.invalid_reason, /already in progress.*example\/run\/100/);

  // Queued review run -> rejected without needing jobs.
  out = await runParse({ runs: [queued] });
  assert.equal(out.command, 'invalid');
  assert.match(out.invalid_reason, /already in progress.*example\/run\/150/);

  // Self, newer concurrent run, other PR, or an earlier rejected run do not block.
  out = await runParse({
    runs: [
      { id: 200, status: 'in_progress', display_title: 'bot review PR #42', html_url: 'https://example/run/200' },
      { id: 201, status: 'in_progress', display_title: 'bot review PR #42', html_url: 'https://example/run/201' },
      { id: 10, status: 'in_progress', display_title: 'bot review PR #99', html_url: 'https://example/run/10' },
      { id: 50, status: 'in_progress', display_title: 'bot review PR #42', html_url: 'https://example/run/50' },
    ],
    jobsByRun: { 50: [{ name: 'parse-command', status: 'completed' }, { name: 'invalid-command', status: 'in_progress' }] },
  });
  assert.equal(out.command, 'review');
  assert.equal(out.authorized, 'true');
  assert.equal(out.non_write_review, 'false');

  for (const prState of [{ draft: true }, { labels: [optOut] }, { state: 'closed' }]) {
    assert.equal((await runParse({ prState })).authorized, 'false');
  }
  assert.equal((await runParse({ assoc: 'NONE', role: 'triage', prState: { labels: [ready] } })).enter_gate, 'true');
  const triageRerun = await runParse({ assoc: 'COLLABORATOR', role: 'triage', commenter: 'triager', author: 'dev' });
  assert.equal(triageRerun.authorized, 'true');
  assert.equal(triageRerun.non_write_review, 'true');
  assert.equal(triageRerun.enter_gate, 'false');
  assert.equal((await runParse({ role: 'read', commenter: 'other' })).authorized, 'false');
  const reviews = [{ state: 'CHANGES_REQUESTED', user: { login: 'torchxpubot' }, body: '<!-- bot:review -->',
    submitted_at: '2026-12-22T00:00:00Z', commit_id: 'abc' }];
  assert.match((await runParse({ reviews })).invalid_reason, /Reply to the finding/);
  assert.equal((await runParse({ reviews, description: 'Review incomplete' })).authorized, 'true');
  const replies = [{ user: { login: 'dev' }, body: 'Check the guard.', updated_at: '2026-12-22T00:00:02Z' }];
  assert.equal((await runParse({ reviews, replies })).authorized, 'true');

  // `--skip` and unauthorized comments are not turned into already-in-progress rejections.
  for (const role of ['write', 'maintain', 'admin']) {
    out = await runParse({ body: '@torchxpubot review --skip', assoc: 'NONE', role, runs: [queued] });
    assert.equal(out.authorized, 'true');
    assert.equal(out.skip_review, 'true');
  }
  for (const role of ['triage', 'read', new Error('lookup failed')]) {
    out = await runParse({ body: '@torchxpubot pr-review --skip', assoc: 'MEMBER', role });
    assert.equal(out.authorized, 'false');
    assert.match(out.invalid_reason, /requires write/);
  }

  out = await runParse({ assoc: 'CONTRIBUTOR', commenter: 'bystander', runs: [queued] });
  assert.equal(out.command, 'review');
  assert.equal(out.authorized, 'false');
  assert.equal(out.non_write_review, 'false');

  // External PR author can re-run plain `@torchxpubot review` while their PR is `in progress`.
  out = await runParse({ assoc: 'CONTRIBUTOR', commenter: 'dev', author: 'dev' });
  assert.equal(out.command, 'review');
  assert.equal(out.authorized, 'true');
  assert.equal(out.non_write_review, 'true');
  assert.equal(out.enter_gate, 'false');
  const reviewJob = bot.split('\n  review:\n')[1].split('\n  review-post:\n')[0];
  assert.match(reviewJob, /allowed_non_write_users: \$\{\{ needs\.parse-command\.outputs\.non_write_review == 'true' && needs\.parse-command\.outputs\.actor \|\| '' \}\}/);

  // External PR author still cannot `--skip` or trigger outside an active `in progress` gate.
  out = await runParse({ body: '@torchxpubot review --skip', assoc: 'CONTRIBUTOR' });
  assert.equal(out.authorized, 'false');
  assert.notEqual(out.non_write_review, 'true');
  for (const prState of [
    { labels: [] },
    { labels: [progress, ready] },
    { labels: [progress, optOut] },
    { labels: [progress], draft: true },
    { labels: [progress], state: 'closed' },
  ]) {
    out = await runParse({ assoc: 'CONTRIBUTOR', prState });
    assert.equal(out.authorized, 'false', JSON.stringify(prState));
    assert.equal(out.non_write_review, 'false', JSON.stringify(prState));
  }
});

test('dispute command is removed and directs authors to inline replies plus re-review', async () => {
  assert.doesNotMatch(bot, /\n  dispute:\n/);
  assert.doesNotMatch(bot.split('\n  review-post:\n')[1].split('\n  ut-check:\n')[0], /@torchxpubot dispute/);
  const outputs = {};
  await parse({
    repo, eventName: 'issue_comment',
    payload: {
      comment: { body: '@torchxpubot dispute not an issue', user: { login: 'author' }, author_association: 'MEMBER' },
      issue: { number: 42, state: 'open', pull_request: {}, labels: [progress], user: { login: 'author' } },
    },
  }, client(pr), { setOutput: (k, v) => { outputs[k] = v; } });
  assert.equal(outputs.command, 'invalid');
  assert.match(outputs.invalid_reason, /@torchxpubot review/);
});

test('review-enter-gate updates labels, dispatches dual-labeled PRs, and skips ineligible PRs', async () => {
  const enterGate = step(bot.replaceAll('${{ needs.parse-command.outputs.pr_number }}', '42'), '\n  review-enter-gate:');
  const runEnter = async change => {
    const github = client({ ...pr, ...change });
    github.rest.issues.createComment = async ({ body }) => github.writes.push(['comment', body]);
    await enterGate(context, github);
    return github.writes;
  };
  const fromNone = await runEnter({ labels: [] });
  assert.deepEqual(fromNone[0], ['add', ['in progress']]);
  assert.equal(fromNone.length, 2);
  assert.equal(fromNone[1][0], 'comment');
  assert.match(fromNone[1][1], /@torchxpubot review/);

  const fromReady = await runEnter({ labels: [ready] });
  assert.deepEqual(fromReady.slice(0, 2), [['remove', 'ready for review'], ['add', ['in progress']]]);
  assert.equal(fromReady.length, 3);
  assert.equal(fromReady[2][0], 'comment');

  const dual = await runEnter({ labels: [progress, ready] });
  assert.deepEqual(dual, [
    ['remove', 'ready for review'],
    ['dispatch', { ...repo, workflow_id: 'bot.yml', ref: 'main', inputs: { pr_number: '42' } }],
  ]);

  for (const change of [{ labels: [progress] }, { state: 'closed' }, { draft: true }, { labels: [optOut] }]) {
    assert.deepEqual(await runEnter(change), [], JSON.stringify(change));
  }
});

test('review job enables thinking summaries and saves redacted full session transcripts', () => {
  const reviewJob = bot.split('\n  review:\n')[1].split('\n  review-post:\n')[0];
  const stageA = reviewJob.split('- name: "Stage A: Run AI review"')[1].split('- name: "Stage A: Extract Markdown review"')[0];
  const settings = JSON.parse(stageA.match(/settings:\s*'([^']+)'/)[1]);
  assert.equal(settings.alwaysThinkingEnabled, true);
  assert.equal(settings.showThinkingSummaries, true);
  const checklistMatch = stageA.match(/--append-system-prompt-file\s+([^\s"']+)/);
  assert.ok(checklistMatch, 'Stage A must inject review-checklist.md via --append-system-prompt-file');
  assert.equal(checklistMatch[1], '.claude/skills/pr-review/references/review-checklist.md');
  assert.ok(fs.existsSync(path.join(workspace, checklistMatch[1])), 'injected review-checklist.md must exist');
  const checklist = fs.readFileSync(path.join(workspace, checklistMatch[1]), 'utf8');
  for (const [example, risk, control] of [
    ['SYCL performance', 'queue.wait()', 'host result'],
    ['Benchmark quality', 'submission', 'median'],
    ['Shared OpInfo', 'op_db', 'local copy'],
    ['Skips and xfails', 'suite', 'DecorateInfo'],
    ['Tolerance changes', 'atol', 'toleranceOverride'],
    ['Ownership headers', 'Owner(s)', 'rename'],
    ['Lint and code-generation directives', '#pragma unroll', 'source template'],
  ]) {
    const row = checklist.split('\n').find(line => line.startsWith(`| ${example} |`));
    assert.ok(row?.split('|')[2].includes(risk) && row.split('|')[3].includes(control), example);
  }
  assert.ok(stageA.indexOf('/tmp/pr-diff.txt') > 0 && stageA.indexOf('/tmp/pr-diff.txt') < stageA.indexOf('/tmp/bot-threads.json'));
  assert.match(reviewJob, /- name: Upload review transcript[\s\S]*?if: always\(\) && steps\.save-transcript\.outcome == 'success'[\s\S]*?name: review-pr-\$\{\{ needs\.parse-command\.outputs\.pr_number \}\}-transcript/);

  const script = reviewJob
    .split('- name: Save review transcript')[1]
    .split('run: |\n')[1]
    .split(/\n(?= {0,8}\S)/)[0];

  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bot-review-transcript-'));
  try {
    const home = path.join(dir, 'home');
    const runnerTemp = path.join(dir, 'temp');
    const promptDir = path.join(runnerTemp, 'claude-prompts');
    const outDir = path.join(runnerTemp, 'review-transcript');
    const proj = path.join(home, '.claude', 'projects', '-work-repo');
    const subDir = path.join(proj, 'sess-1', 'subagents');
    const toolDir = path.join(proj, 'sess-1', 'tool-results');
    fs.mkdirSync(promptDir, { recursive: true });
    fs.mkdirSync(subDir, { recursive: true });
    fs.mkdirSync(toolDir, { recursive: true });

    const awsTok = 'ABSK+raw/token$1.secret=';
    const ghTok = 'ghs_testToken12345';
    const ghB64 = Buffer.from(`x-access-token:${ghTok}`).toString('base64');

    fs.writeFileSync(path.join(promptDir, 'claude-prompt.txt'), `Use /pr-review with ${awsTok}\n`);
    fs.writeFileSync(path.join(dir, 'outside.txt'), 'secret-outside');
    fs.symlinkSync(path.join(dir, 'outside.txt'), path.join(promptDir, 'leak.txt'));
    fs.symlinkSync(path.join(dir, 'outside.txt'), path.join(proj, 'leak.jsonl'));

    const execPayload = [
      { type: 'system', subtype: 'init', session_id: 'sess-1' },
      { type: 'assistant', message: { content: [{ type: 'thinking', thinking: `Checking checklist; header ${ghB64}` }] } },
      { type: 'result', subtype: 'success', is_error: false, result: `VERDICT: Needs checklist fix (${awsTok}).\nGATE: changes_requested` },
    ];
    fs.writeFileSync(path.join(runnerTemp, 'claude-execution-output.json'), JSON.stringify(execPayload));
    fs.writeFileSync(path.join(proj, 'sess-1.jsonl'), `{"prompt":"${awsTok}"}\n`);
    fs.writeFileSync(path.join(subDir, 'agent-1.jsonl'), `{"thinking":"subagent ${ghB64}"}\n`);
    fs.writeFileSync(path.join(toolDir, 'tool-1.txt'), `diff output ${ghTok}\n`);

    // Empty TRANSCRIPT falls back to RUNNER_TEMP/claude-execution-output.json.
    execFileSync('bash', ['-c', script], {
      env: { ...process.env, HOME: home, RUNNER_TEMP: runnerTemp, OUT: outDir, TRANSCRIPT: '', PROMPT_DIR: promptDir, SECRETS: `${awsTok}\n${ghTok}\n` },
    });

    const promptOut = fs.readFileSync(path.join(outDir, 'claude-prompt.txt'), 'utf8');
    const execOut = fs.readFileSync(path.join(outDir, 'claude-execution-output.json'), 'utf8');
    const conclOut = fs.readFileSync(path.join(outDir, 'conclusion.md'), 'utf8');
    const sessOut = fs.readFileSync(path.join(outDir, 'sessions', '-work-repo', 'sess-1.jsonl'), 'utf8');
    const subOut = fs.readFileSync(path.join(outDir, 'sessions', '-work-repo', 'sess-1', 'subagents', 'agent-1.jsonl'), 'utf8');
    const toolOut = fs.readFileSync(path.join(outDir, 'sessions', '-work-repo', 'sess-1', 'tool-results', 'tool-1.txt'), 'utf8');

    for (const text of [promptOut, execOut, conclOut, sessOut, subOut, toolOut]) {
      assert.ok(!text.includes(awsTok), 'raw aws secret leaked');
      assert.ok(!text.includes(ghTok), 'raw gh secret leaked');
      assert.ok(!text.includes(ghB64), 'base64 gh secret leaked');
    }
    assert.match(promptOut, /Use \/pr-review with \*\*\*REDACTED\*\*\*/);
    assert.match(execOut, /Checking checklist; header \*\*\*REDACTED\*\*\*/);
    assert.match(conclOut, /VERDICT: Needs checklist fix \(\*\*\*REDACTED\*\*\*\)\./);
    assert.match(subOut, /subagent \*\*\*REDACTED\*\*\*/);
    assert.match(toolOut, /diff output \*\*\*REDACTED\*\*\*/);
    assert.ok(!fs.existsSync(path.join(outDir, 'leak.txt')), 'prompt symlink must be ignored');
    assert.ok(!fs.existsSync(path.join(outDir, 'sessions', '-work-repo', 'leak.jsonl')), 'session symlink must be ignored');

    // Missing perl fails closed so upload-artifact is skipped.
    const noPerlBin = path.join(dir, 'noperl');
    fs.mkdirSync(noPerlBin);
    const bashPath = execFileSync('bash', ['-c', 'command -v bash'], { encoding: 'utf8' }).trim();
    for (const cmd of ['rm', 'mkdir', 'find', 'cp', 'basename', 'dirname', 'jq']) {
      const resolved = execFileSync('bash', ['-c', `command -v ${cmd}`], { encoding: 'utf8' }).trim();
      fs.symlinkSync(resolved, path.join(noPerlBin, cmd));
    }
    assert.throws(() => execFileSync(bashPath, ['-c', script], {
      env: { PATH: noPerlBin, HOME: home, RUNNER_TEMP: runnerTemp, OUT: outDir, TRANSCRIPT: '', PROMPT_DIR: promptDir, SECRETS: `${awsTok}\n` },
      stdio: 'pipe',
      encoding: 'utf8',
    }), err => {
      assert.equal(err.status, 1);
      assert.match(String(err.stderr), /perl missing; refusing to publish unredacted artifacts/);
      return true;
    });

    // Empty run (no prompt/execution/session files) exits cleanly without creating an empty dir.
    const emptyHome = path.join(dir, 'empty-home');
    const emptyTemp = path.join(dir, 'empty-temp');
    const emptyOut = path.join(emptyTemp, 'review-transcript');
    fs.mkdirSync(emptyHome);
    fs.mkdirSync(emptyTemp);
    execFileSync('bash', ['-c', script], {
      env: { ...process.env, HOME: emptyHome, RUNNER_TEMP: emptyTemp, OUT: emptyOut, TRANSCRIPT: '', PROMPT_DIR: path.join(emptyTemp, 'claude-prompts'), SECRETS: '' },
    });
    assert.ok(!fs.existsSync(emptyOut));
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('save step records Stage B failures in execution.json and verdict.json without raw prose', () => {
  const save = bot.split('- name: Save and sanitize review output')[1].split('run: |\n')[1].split(/\n(?= {0,8}\S)/)[0];
  const stageAText = 'VERDICT: Approve.\n\nGATE: ready_for_human_review\n\nBOT_VERDICT: approve\n';
  for (const [stageB, outcome, expectedSubtype, expectedCost] of [
    [[{ type: 'result', subtype: 'error_max_turns', is_error: true, total_cost_usd: 0.1 }], 'failure', 'error_max_turns', 0.5],
    [null, 'skipped', 'error', 0.4],
  ]) {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bot-save-'));
    try {
      const tmp = path.join(dir, 'tmp');
      fs.mkdirSync(tmp);
      fs.writeFileSync(path.join(tmp, 'pr-files.json'), '[]');
      fs.writeFileSync(path.join(tmp, 'stage-a-review.md'), stageAText);
      fs.writeFileSync(path.join(tmp, 'stage-a-execution.json'), JSON.stringify([
        { type: 'result', subtype: 'success', is_error: false, result: stageAText, total_cost_usd: 0.4 },
      ]));
      const stageBPath = stageB ? path.join(tmp, 'stage-b-execution.json') : '';
      if (stageB) fs.writeFileSync(stageBPath, JSON.stringify(stageB));
      const script = save
        .replaceAll('/tmp/', `${tmp}/`)
        .replaceAll('.github/scripts/bot_review_verdict.js', path.join(workspace, '.github/scripts/bot_review_verdict.js'));
      execFileSync('bash', ['-c', script], {
        cwd: dir,
        env: { ...process.env, STAGE_B_EXEC: stageBPath, STRUCTURED_OUTPUT: '', STAGE_OUTCOME: outcome, SECRETS: '' },
      });
      const [exec] = JSON.parse(fs.readFileSync(path.join(dir, 'review-output/execution.json'), 'utf8'));
      const verdict = JSON.parse(fs.readFileSync(path.join(dir, 'review-output/verdict.json'), 'utf8'));
      assert.equal(exec.is_error, true, outcome);
      assert.equal(exec.subtype, expectedSubtype, outcome);
      assert.equal(exec.result, undefined, outcome);
      assert.ok(Math.abs(exec.total_cost_usd - expectedCost) < 1e-9, outcome);
      assert.equal(verdict.status, 'model_error', outcome);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }
});
