// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const optOut = 'no automated review';

async function canSkip(github, { owner, repo }, username) {
  if (!username) return false;
  const { data } = await github.rest.repos.getCollaboratorPermissionLevel({ owner, repo, username });
  return ['write', 'maintain', 'admin'].includes(data.role_name);
}

// Call under bot-review-publish-<PR>. Only a command may create the opt-out.
async function skipReview(github, core, { owner, repo, pull_number }, commandActor = null, labelSender = null) {
  const target = { owner, repo, pull_number };
  const issue = { owner, repo, issue_number: pull_number };
  const { issues, pulls } = github.rest;
  const live = async () => (await pulls.get(target)).data;
  const has = (pr, name) => pr.labels.some(l => l.name === name);
  const remove = name => issues.removeLabel({ ...issue, name }).catch(error => {
    if (error.status !== 404) throw error;
  });
  const report = body => issues.createComment({ ...issue, body });
  const pr = await live();
  const command = commandActor !== null;
  if (command && !await canSkip(github, target, commandActor)) {
    throw new Error('Skipping automated review requires write, maintain, or admin access.');
  }
  if (pr.state !== 'open') return;
  const labeled = has(pr, optOut);
  if (labeled && !command) {
    // A queued label event may refer to a previous application. Replays and
    // publishers must authorize the current labeler, not the PR author/pusher.
    const events = await github.paginate(issues.listEvents, { ...issue, per_page: 100 });
    const last = events.findLast(e => e.label?.name === optOut && ['labeled', 'unlabeled'].includes(e.event));
    const actor = last?.event === 'labeled' && last.actor?.login;
    // Trust bot labels only because this helper is the sole bot path adding them after authorization.
    if (!actor) throw new Error('Cannot verify current opt-out label. Retry with `@torchxpubot review --skip`.');
    if (actor !== 'torchxpubot' && !await canSkip(github, target, actor)) {
      await remove(optOut);
      await report('Removed `no automated review`: could not verify write, maintain, or admin access for the labeler.');
      return;
    }
  }
  if (!labeled) {
    if (!command) return;
    await issues.addLabels({ ...issue, labels: [optOut] });
  }
  const { withdrawBotChangeRequests, resolveOptedOutBotThreads } = require('./bot_post_review.js');
  let withdrawn = 'unverified';
  let resolved = 'unverified';
  let discussions = [];
  let promoted = false;
  let draft;
  try {
    const reviews = await withdrawBotChangeRequests(github, core, {
      ...target, requireOptOut: true,
      reason: 'Withdrawn: PR opted out of automated review (`no automated review`).',
    });
    if (reviews.stale) return;
    withdrawn = reviews.withdrawn;
    const threads = await resolveOptedOutBotThreads(github, core, target);
    if (threads.stale) return;
    resolved = threads.resolved;
    discussions = threads.discussions;
    const current = await live();
    if (current.state !== 'open' || !has(current, optOut)) return;
    draft = current.draft;
    if (!draft) {
      if (!has(current, 'ready for review')) {
        await issues.addLabels({ ...issue, labels: ['ready for review'] });
        promoted = true;
      }
      if (has(current, 'in progress')) {
        await remove('in progress');
        promoted = true;
      }
    }
  } catch (error) {
    await report(`Automated review opt-out incomplete. Dismissed: ${withdrawn}; resolved: ${resolved}. ` +
      `Remaining blockers: ${error.message}. Retry with \`@torchxpubot review --skip\` without removing the label.`)
      .catch(e => core.warning(`Could not report opt-out failure: ${e.message}`));
    throw error;
  }
  if (promoted) core.setOutput('promoted', 'true');
  if (command || promoted || withdrawn || resolved || (labelSender && labelSender !== 'torchxpubot')) {
    await report(`Automated review skipped. Bot change requests dismissed: ${withdrawn}; bot threads resolved: ${resolved}. ` +
      (draft ? 'Draft: promotion waits until marked ready.' : 'This PR is `ready for review`.') +
      ' Human reviews and human-created threads still apply.' +
      (discussions.length ? '\n\nResolved bot discussions with replies: ' + discussions.map(id =>
        `[${id}](https://github.com/${owner}/${repo}/pull/${pull_number}#discussion_r${id})`).join(', ') : ''));
  }
}

module.exports = { canSkip, skipReview };
