// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');

const gate = fs.readFileSync(`${__dirname}/../workflows/bot_review_label.yml`, 'utf8');
const bot = fs.readFileSync(`${__dirname}/../workflows/bot.yml`, 'utf8');

// Run the actual github-script steps with a fake GitHub client.
function step(yaml, marker) {
  const script = yaml.split(marker)[1].split('script: |\n')[1].split(/\n(?= {0,10}\S)/)[0];
  const AsyncFunction = (async () => {}).constructor;
  return new AsyncFunction('context', 'github', 'core', 'process', script);
}

const enter = step(gate, '\n  auto-enter:');
const trigger = step(gate, '\n  trigger:');
const demote = step(gate, '\n  demote:');
const swap = step(gate, '\n  opt-out:');
const parse = step(bot, '- name: Parse Command');
const pr = { number: 42, state: 'open', draft: false, user: { login: 'dev' }, author_association: 'CONTRIBUTOR', labels: [] };
const repo = { owner: 'intel', repo: 'torch-xpu-ops' };
const context = { repo, payload: { pull_request: pr, repository: { default_branch: 'main' } } };
function client(data, role = 'write') {
  const writes = [];
  return { writes, rest: {
    pulls: { get: async () => ({ data }) },
    repos: {
      getCollaboratorPermissionLevel: async () => {
        if (role instanceof Error) throw role;
        return { data: { role_name: role } };
      },
    },
    issues: {
      addLabels: async ({ labels }) => writes.push(['add', labels]),
      removeLabel: async ({ name }) => writes.push(['remove', name]),
    },
    actions: { createWorkflowDispatch: async request => writes.push(['dispatch', request]) },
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
  const reviewJob = bot.split('\n  review:\n')[1].split('\n  review-post:\n')[0];
  assert.match(reviewJob, /\n    concurrency:\n      group: bot-review-\$\{\{ needs\.parse-command\.outputs\.pr_number \}\}\n      cancel-in-progress: false\b/);
});

test('ready for review blocks all automatic triggers in the event snapshot', () => {
  const condition = gate.split('\n  trigger:\n    if: |')[1].split('\n    concurrency:')[0];
  const normalize = text => text.trim().replace(/\s+/g, ' ');
  assert.equal(normalize(condition), normalize(`
    github.event_name == 'pull_request_target' &&
    github.repository_owner == 'intel' &&
    !github.event.pull_request.draft &&
    !contains(github.event.pull_request.labels.*.name, 'no automated review') &&
    !contains(github.event.pull_request.labels.*.name, 'ready for review') &&
    (
      (github.event.action == 'labeled' && github.event.label.name == 'in progress') ||
      (contains(fromJSON('["synchronize", "reopened", "ready_for_review"]'), github.event.action) &&
       contains(github.event.pull_request.labels.*.name, 'in progress'))
    )`));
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
  const request = { ...repo, workflow_id: 'bot.yml', ref: 'main', inputs: { pr_number: '42' } };
  assert.deepEqual(active.writes, [['dispatch', request]]);
  const outputs = {};
  await parse({ eventName: 'workflow_dispatch', payload: request }, active, {
    setOutput: (key, value) => { outputs[key] = value; },
  });
  assert.equal(outputs.command, 'review');
  assert.equal(outputs.authorized, 'true');
  assert.equal(outputs.pr_number, '42');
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

test('opt-out resumes a partial label swap on retry', async () => {
  const labels = [progress, optOut];
  const github = client({ ...pr, labels });
  const outputs = [];
  const core = { setOutput: (...args) => outputs.push(args) };
  github.rest.issues = {
    addLabels: async () => labels.push(ready),
    removeLabel: async () => { throw Object.assign(new Error(), { status: 500 }); },
  };
  await assert.rejects(swap(context, github, core), { status: 500 });
  assert.deepEqual(outputs, []);
  github.rest.issues.removeLabel = async ({ name }) => {
    assert.equal(name, progress.name);
    labels.splice(labels.indexOf(progress), 1);
  };
  await swap(context, github, core);
  assert.deepEqual(labels, [optOut, ready]);
  assert.deepEqual(outputs, [['promoted', 'true']]);
});

test('demotion retries transient errors, notifies on failed removal, and tolerates 404', async () => {
  assert.match(gate.split('\n  demote:')[1], /\n\s+retries:\s+[1-9]/);
  const run = { env: { RUN_TITLE: 'bot-review demote PR 42' } };
  const github = client({ ...pr, user: { login: 'author' }, labels: [ready] });
  github.paginate = async () => [{ user: { login: 'reviewer' }, state: 'CHANGES_REQUESTED' }];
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

test('manual review rejects when a review for the PR is already queued or running', async () => {
  const runParse = async ({ body = '@torchxpubot review', assoc = 'MEMBER', runId = 200, runs = [], jobsByRun = {} }) => {
    const outputs = {};
    const github = { rest: {
      pulls: { get: async () => ({ data: { ...pr, labels: [progress] } }) },
      actions: {
        listWorkflowRuns: async ({ status }) => ({ data: { workflow_runs: runs.filter(r => r.status === status) } }),
        listJobsForWorkflowRun: async ({ run_id }) => ({ data: { jobs: jobsByRun[run_id] || [] } }),
      },
    } };
    await parse({
      repo, runId, eventName: 'issue_comment',
      payload: {
        comment: { body, user: { login: 'dev' }, author_association: assoc },
        issue: { number: 42, state: 'open', pull_request: {}, labels: [progress], user: { login: 'dev' } },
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

  // `--skip` and unauthorized comments are not turned into already-in-progress rejections.
  out = await runParse({ body: '@torchxpubot review --skip', runs: [queued] });
  assert.equal(out.command, 'review');
  assert.equal(out.skip_review, 'true');

  out = await runParse({ assoc: 'CONTRIBUTOR', runs: [queued] });
  assert.equal(out.command, 'review');
  assert.equal(out.authorized, 'false');
});

test('review job enables thinking summaries and saves redacted full session transcripts', () => {
  const reviewJob = bot.split('\n  review:\n')[1].split('\n  review-post:\n')[0];
  const settings = JSON.parse(reviewJob.match(/settings:\s*'([^']+)'/)[1]);
  assert.equal(settings.alwaysThinkingEnabled, true);
  assert.equal(settings.showThinkingSummaries, true);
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
