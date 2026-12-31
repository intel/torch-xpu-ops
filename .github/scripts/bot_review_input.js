// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

function stack(pr) {
  const body = (pr.body || '').replaceAll('\r\n', '\n');
  const block = /^Stack from \[ghstack\]\(https:\/\/github\.com\/ezyang\/ghstack(?:\/tree\/[\w.-]+)?\) \(oldest at bottom\):\n(?:\* (?:__->__ )?#\d+(?:\n|$))+/.exec(body)?.[0];
  if (!block) return;
  const rows = block.trimEnd().split('\n').slice(1);
  const index = rows.indexOf(`* __->__ #${pr.number}`);
  const numbers = rows.map(row => Number(row.split('#')[1]));
  if (index < 0 || rows.filter(row => row.includes('->')).length !== 1 ||
      new Set(numbers).size !== rows.length || !numbers.every(Number.isSafeInteger)) return;
  return { numbers, index, description: body.slice(block.length) };
}

async function upperContext(github, core, repo, pr) {
  const chain = stack(pr);
  const upper = [];
  if (!chain || !pr.head.repo) return upper;
  // ghstack rebuilds base commits, so compare trees, not commit IDs.
  const tree = async commit_sha => (await github.rest.git.getCommit({ ...repo, commit_sha })).data.tree.sha;
  let lower = pr;
  try {
    for (const number of chain.numbers.slice(0, chain.index).reverse().slice(0, 3)) {
      const { data: next } = await github.rest.pulls.get({ ...repo, pull_number: number });
      const link = stack(next);
      if (!link || link.numbers[link.index + 1] !== lower.number ||
          next.state !== 'open' || next.user.id !== pr.user.id ||
          next.head.repo?.id !== pr.head.repo.id || next.base.repo.id !== pr.base.repo.id ||
          await tree(lower.head.sha) !== await tree(next.base.sha)) break;
      const { data } = await github.rest.repos.compareCommitsWithBasehead({
        ...repo, basehead: `${next.base.sha}...${next.head.sha}`, per_page: 1,
      });
      if (data.merge_base_commit.sha !== next.base.sha) break;
      const item = { number, head: next.head.sha, patches: [] };
      for (const { filename, patch } of data.files || []) {
        if (!patch) continue;
        const part = { filename, patch: patch.slice(0, 6000) };
        if (Buffer.byteLength(JSON.stringify([...item.patches, part])) > 12000) break;
        item.patches.push(part);
      }
      upper.push(item);
      lower = next;
    }
  } catch (error) {
    core.warning(`Upper stack context incomplete (HTTP ${error.status || 'error'})`);
  }
  return upper;
}

function description(pr) {
  return (stack(pr)?.description ?? pr.body ?? '').replaceAll('\r\n', '\n').trim();
}

function evidence(comment) {
  const user = comment?.user;
  if (user?.type !== 'User' || !user.login || /^(torchxpubot|github-actions)$|\[bot\]$/i.test(user.login)) return '';
  return /^review evidence:\s*([\s\S]+)/i.exec((comment.body || '').trim())?.[1].trim() || '';
}

async function reviewInput(github, repo, pr) {
  const comments = await github.paginate(github.rest.issues.listComments, {
    ...repo, issue_number: pr.number, per_page: 100,
  });
  const feedback = [];
  const roles = new Map();
  for (const comment of comments.filter(evidence).reverse()) {
    const username = comment.user.login;
    if (!roles.has(username)) {
      const { data } = await github.rest.repos.getCollaboratorPermissionLevel({ ...repo, username });
      roles.set(username, data.role_name);
    }
    if (['write', 'maintain', 'admin'].includes(roles.get(username))) {
      feedback.unshift({ id: comment.id, username, text: evidence(comment).slice(0, 4000) });
      if (feedback.length === 10) break;
    }
  }
  const input = { head: pr.head.sha, description: description(pr), feedback };
  const fingerprint = require('node:crypto').createHash('sha256').update(JSON.stringify(input)).digest('hex');
  return { ...input, fingerprint };
}

async function latestStatus(github, repo, pr) {
  // Combined statuses can omit creator. Individual statuses are newest first.
  for (let page = 1; ; page++) {
    const { data } = await github.rest.repos.listCommitStatusesForRef({ ...repo, ref: pr.head.sha, per_page: 100, page });
    const status = data.find(s => s.context === 'bot-review');
    if (status) return status.creator?.login === 'torchxpubot' ? status : null;
    if (data.length < 100) return null;
  }
}

async function reviewed(github, repo, pr, fingerprint) {
  return (await latestStatus(github, repo, pr))?.target_url?.endsWith(`#input-${pr.number}-${fingerprint}`);
}

async function currentInput(github, repo, pr, fingerprint, runId) {
  const labels = pr.labels.map(l => l.name);
  if (pr.state !== 'open' || pr.draft || !labels.includes('in progress') ||
      labels.includes('ready for review') || labels.includes('no automated review')) return false;
  if ((await reviewInput(github, repo, pr)).fingerprint !== fingerprint) return false;
  const status = await latestStatus(github, repo, pr);
  const newer = /\/actions\/runs\/(\d+)/.exec(status?.target_url)?.[1];
  return !newer || Number(newer) <= runId;
}

async function recoverReview(github, { repo, payload }) {
  const run = payload.workflow_run;
  const match = /^bot review PR #(\d+) ([a-f0-9]{64})$/.exec(run.display_title);
  if (!match || run.path !== '.github/workflows/bot.yml' || run.event !== 'workflow_dispatch' ||
      run.head_branch !== payload.repository.default_branch || run.head_repository?.id !== payload.repository.id ||
      run.run_attempt !== 1 || !['failure', 'cancelled', 'timed_out'].includes(run.conclusion)) return;
  const { data: pr } = await github.rest.pulls.get({ ...repo, pull_number: Number(match[1]) });
  if (!await currentInput(github, repo, pr, match[2], run.id)) return;
  const { data } = await github.rest.actions.listWorkflowRuns({ ...repo, workflow_id: 'bot.yml',
    event: 'workflow_dispatch', per_page: 100 });
  if (data.workflow_runs.some(r => r.display_title.startsWith(`bot review PR #${pr.number} `) && r.id > run.id)) return;
  const { data: { jobs } } = await github.rest.actions.listJobsForWorkflowRun({ ...repo, run_id: run.id, per_page: 100 });
  const review = jobs.find(j => j.name === 'review');
  const post = jobs.find(j => j.name === 'review-post');
  if (review?.conclusion === 'success' && post?.conclusion === 'success') return;
  // A partial write must reuse the original artifact and run tag, not infer again.
  const publishOnly = review?.conclusion === 'success' && post && post.conclusion !== 'skipped';
  if (!publishOnly && await reviewed(github, repo, pr, match[2])) return;
  const { data: live } = await github.rest.actions.getWorkflowRun({ ...repo, run_id: run.id });
  if (live.run_attempt !== 1 || live.status !== 'completed') return;
  if (publishOnly) {
    await github.request('POST /repos/{owner}/{repo}/actions/jobs/{job_id}/rerun', { ...repo, job_id: post.id });
  } else {
    await github.rest.actions.reRunWorkflow({ ...repo, run_id: run.id });
  }
}

async function dispatchReview(github, { repo, payload }) {
  const { pull_request, issue, comment, changes, action } = payload;
  if (comment && (!issue?.pull_request || !evidence(comment) ||
      (action === 'edited' && evidence({ ...comment, body: changes?.body?.from }) === evidence(comment)))) return;
  if (pull_request && action === 'edited' && (!changes?.body ||
      description({ ...pull_request, body: changes.body.from }) === description(pull_request))) return;
  const number = (pull_request || issue).number;
  const { data: pr } = await github.rest.pulls.get({ ...repo, pull_number: number });
  const labels = pr.labels.map(l => l.name);
  if (pr.state !== 'open' || pr.draft || !labels.includes('in progress') ||
      labels.includes('ready for review') || labels.includes('no automated review')) return;
  const { fingerprint, feedback } = await reviewInput(github, repo, pr);
  if (comment && !feedback.some(c => c.id === comment.id)) return;
  // Explicit gate entry must still work after a previous promotion.
  const enter = action === 'labeled';
  if (!enter && await reviewed(github, repo, pr, fingerprint)) return;
  for (const status of ['queued', 'in_progress', 'pending']) {
    const { data } = await github.rest.actions.listWorkflowRuns({
      ...repo, workflow_id: 'bot.yml', event: 'workflow_dispatch', status, per_page: 100,
    });
    if (data.workflow_runs.some(r => r.display_title === `bot review PR #${number} ${fingerprint}`)) return;
  }
  await github.rest.actions.createWorkflowDispatch({
    ...repo, workflow_id: 'bot.yml', ref: payload.repository.default_branch,
    inputs: { pr_number: String(number), fingerprint, enter: String(enter) },
  });
}

module.exports = { upperContext, reviewInput, reviewed, dispatchReview, currentInput, recoverReview };
