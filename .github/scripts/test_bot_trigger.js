// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const fs = require('node:fs');
const { test } = require('node:test');

// Run the actual github-script steps with a fake GitHub client.
function step(workflow, marker) {
  const yaml = fs.readFileSync(`${__dirname}/../workflows/${workflow}.yml`, 'utf8');
  const script = yaml.split(marker)[1].split('script: |\n')[1].split(/\n(?= {0,10}\S)/)[0];
  const AsyncFunction = (async () => {}).constructor;
  return new AsyncFunction('context', 'github', 'core', script);
}

const enter = step('bot_review_label', '\n  auto-enter:');
const trigger = step('bot_review_label', '\n  trigger:');
const parse = step('bot', '- name: Parse Command');
const pr = { number: 42, state: 'open', draft: false, author_association: 'MEMBER', labels: [] };
const repo = { owner: 'intel', repo: 'torch-xpu-ops' };
const context = { repo, payload: { pull_request: pr, repository: { default_branch: 'main' } } };
const client = data => ({ rest: { pulls: { get: async () => ({ data }) } } });

test('eligible PR enters once and dispatches review without a comment', async () => {
  const github = client(pr);
  const added = [];
  github.rest.issues = { addLabels: async request => added.push(request) };
  await enter(context, github);
  assert.deepEqual(added, [{ ...repo, issue_number: 42, labels: ['in progress'] }]);
  const active = client({ ...pr, labels: [{ name: 'in progress' }] });
  const dispatched = [];
  active.rest.actions = { createWorkflowDispatch: async request => dispatched.push(request) };
  await enter(context, active);
  await trigger(context, active);
  assert.deepEqual(dispatched, [{ ...repo, workflow_id: 'bot.yml', ref: 'main', inputs: { pr_number: '42' } }]);
  const outputs = {};
  await parse({ eventName: 'workflow_dispatch', payload: dispatched[0] }, active, {
    setOutput: (key, value) => { outputs[key] = value; },
  });
  assert.equal(outputs.command, 'review');
  assert.equal(outputs.authorized, 'true');
  assert.equal(outputs.pr_number, '42');
});

test('external PRs need manual entry; queued events recheck the live gate', async () => {
  await enter(context, client({ ...pr, author_association: 'CONTRIBUTOR' }));
  for (const change of [{ draft: true }, { state: 'closed' }, { labels: [{ name: 'no automated review' }] },
    { labels: [{ name: 'ready for review' }] }]) {
    const github = client({ ...pr, ...change });
    await enter(context, github);
    await trigger(context, github);
    await parse({ eventName: 'workflow_dispatch', payload: { inputs: { pr_number: '42' } } }, github, {});
  }
});
