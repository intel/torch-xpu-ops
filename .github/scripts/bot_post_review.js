// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const crypto = require('node:crypto');
const {
  composeReviewBody, inlineComments, defuseBotCommands, neutralize, MAX_MESSAGE, MARKER, PREFIX, VERDICTS,
} = require('./bot_review_verdict');

const BOT_LOGIN = 'torchxpubot';
const FOLDED_PREFIX = '<details><summary>Outdated automated review';
const IN_PROGRESS = 'in progress';
const READY = 'ready for review';
const OPT_OUT = 'no automated review';

const THREADS_QUERY = `query($owner: String!, $repo: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      reviewThreads(first: 100, after: $cursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          id
          isResolved
          resolvedBy { login }
          path
          line
          comments(first: 1) {
            totalCount
            nodes {
              databaseId: fullDatabaseId
              author { login }
              body
              updatedAt
              pullRequestReview { databaseId: fullDatabaseId body }
            }
          }
        }
      }
    }
  }
}`;

const RESOLVE_MUTATION = `mutation($id: ID!) {
  resolveReviewThread(input: { threadId: $id }) {
    thread { isResolved }
  }
}`;

const UNRESOLVE_MUTATION = `mutation($id: ID!) {
  unresolveReviewThread(input: { threadId: $id }) {
    thread { isResolved }
  }
}`;

const MINIMIZE_MUTATION = `mutation($id: ID!) {
  minimizeComment(input: { subjectId: $id, classifier: OUTDATED }) {
    clientMutationId
  }
}`;

function hasLabel(pr, name) {
  return (pr.labels || []).some(label => label.name === name);
}

function isCurrentPR(pr, sha) {
  return pr.state === 'open' && pr.head.sha === sha && !hasLabel(pr, OPT_OUT);
}

function isInGatePR(pr, sha) {
  return isCurrentPR(pr, sha) && !pr.draft && hasLabel(pr, IN_PROGRESS) && !hasLabel(pr, READY);
}

function isBotReview(review) {
  return review?.user?.login === BOT_LOGIN && (review?.body || '').includes(MARKER);
}

function threadDigest(open) {
  return crypto.createHash('sha256')
    .update(JSON.stringify(open.map(({ resolvedBy, ...t }) => t)))
    .digest('hex');
}

function replySnapshot(c) {
  return { id: c.id, author: c.user?.login, body: c.body, updatedAt: c.updated_at };
}

async function fetchBotThreads(github, core, { owner, repo, pull_number }, verifyResolved) {
  if (typeof github.graphql !== 'function') return null;
  const threads = [];
  let cursor = null;
  try {
    while (true) {
      const data = await github.graphql(THREADS_QUERY, { owner, repo, number: pull_number, cursor });
      const conn = data?.repository?.pullRequest?.reviewThreads;
      if (!Array.isArray(conn?.nodes) || typeof conn.pageInfo?.hasNextPage !== 'boolean') return null;
      for (const node of conn.nodes) {
        const first = node?.comments?.nodes?.[0];
        if (!first) return null;
        if (first.author?.login !== BOT_LOGIN) continue;
        const review = first.pullRequestReview;
        if (!review?.body?.includes(MARKER)) continue;
        if (!node.id || typeof node.isResolved !== 'boolean' || !first.databaseId || !review.databaseId ||
            !Number.isInteger(node.comments.totalCount) || node.comments.totalCount < 1) return null;
        const thread = {
          id: node.id,
          isResolved: node.isResolved,
          commentCount: node.comments.totalCount,
          rootCommentId: Number(first.databaseId),
          body: first.body || '',
          path: node.path, line: node.line, updatedAt: first.updatedAt,
          reviewId: Number(review.databaseId),
        };
        if (node.isResolved && node.resolvedBy?.login) thread.resolvedBy = node.resolvedBy.login;
        threads.push(thread);
      }
      if (!conn.pageInfo.hasNextPage) break;
      if (!conn.pageInfo.endCursor || cursor === conn.pageInfo.endCursor) return null;
      cursor = conn.pageInfo.endCursor;
    }
    // Reply edits do not change the root comment or the thread's comment count.
    const discussed = new Map(threads.filter(t => (!t.isResolved || verifyResolved?.has(t.id)) && t.commentCount > 1)
      .map(t => [t.rootCommentId, t]));
    if (discussed.size) {
      const comments = await github.paginate(github.rest.pulls.listReviewComments, {
        owner, repo, pull_number, per_page: 100, sort: 'created', direction: 'asc',
      });
      for (const c of comments) {
        const thread = discussed.get(c.in_reply_to_id);
        if (thread) (thread.replies ??= []).push(replySnapshot(c));
      }
      for (const t of discussed.values()) {
        if (t.replies?.length !== t.commentCount - 1) return null;
      }
    }
    return threads;
  } catch (error) {
    core.warning(`Could not read review threads (${error.message})`);
    return null;
  }
}

async function withdrawBotChangeRequests(github, core, {
  owner, repo, pull_number, sha, olderThan, reason, requireOptOut = false, requireGate = false,
}) {
  const target = { owner, repo, pull_number };
  const { pulls } = github.rest;
  const scopeMatches = r => isBotReview(r) && r.state === 'CHANGES_REQUESTED' &&
    (olderThan == null || r.id < olderThan);
  const stillRelevant = async () => {
    const live = (await pulls.get(target)).data;
    if (sha && live.head.sha !== sha) return false;
    const matchesPR = requireGate ? isInGatePR : isCurrentPR;
    if (sha && !requireOptOut && !matchesPR(live, sha)) return false;
    if (requireOptOut && !hasLabel(live, OPT_OUT)) return false;
    return true;
  };

  if (!(await stillRelevant())) return { withdrawn: 0, stale: true };
  const standing = (await github.paginate(pulls.listReviews, { ...target, per_page: 100 }))
    .filter(scopeMatches);
  if (!standing.length) return { withdrawn: 0, stale: false };
  let withdrawn = 0;
  for (const r of standing) {
    if (!await stillRelevant()) return { withdrawn, stale: true };
    try {
      await pulls.dismissReview({ ...target, review_id: r.id, message: reason });
      withdrawn++;
    } catch (error) {
      core.warning(`Could not dismiss bot review ${r.id} (${error.status || error.message})`);
    }
  }

  // Verify withdrawal against live reviews before allowing promotion.
  const remaining = (await github.paginate(pulls.listReviews, { ...target, per_page: 100 }))
    .filter(scopeMatches);
  if (remaining.length) {
    if (!(await stillRelevant())) return { withdrawn, stale: true };
    const ids = remaining.map(r => r.id).join(', ');
    throw new Error(`Could not confirm withdrawal of automated change request(s): ${ids}`);
  }
  return { withdrawn, stale: false };
}

async function resolveThreads(github, core, target, pending, current, verifyResolved) {
  let resolved = 0;
  for (const { id } of pending) {
    if (!await current()) return { resolved, stale: true };
    try {
      const result = await github.graphql(RESOLVE_MUTATION, { id });
      if (result?.resolveReviewThread?.thread?.isResolved) resolved++;
    } catch (error) {
      core.warning(`Could not resolve bot thread ${id} (${error.message})`);
    }
  }
  const threads = await fetchBotThreads(github, core, target, verifyResolved);
  if (!await current()) return { resolved, stale: true };
  if (!threads) throw new Error('Could not verify bot review threads');
  const confirmed = new Set(threads.filter(t => t.isResolved).map(t => t.id));
  const missing = pending.filter(t => !confirmed.has(t.id));
  if (missing.length) throw new Error(`Could not confirm resolution of bot threads: ${missing.map(t => t.id).join(', ')}`);
  return { resolved: pending.length, stale: false, threads };
}

async function resolveOptedOutBotThreads(github, core, { owner, repo, pull_number }) {
  const target = { owner, repo, pull_number };
  const optedOut = async () => hasLabel((await github.rest.pulls.get(target)).data, OPT_OUT);
  if (!await optedOut()) return { resolved: 0, stale: true };
  const before = await fetchBotThreads(github, core, target);
  if (!before) throw new Error('Could not read bot review threads for opt-out');
  const { resolved, stale, threads } = await resolveThreads(github, core, target, before.filter(t => !t.isResolved), optedOut);
  if (stale) return { resolved, stale };
  const remaining = threads.filter(t => !t.isResolved);
  if (remaining.length) throw new Error(`Unresolved bot threads after opt-out: ${remaining.map(t => t.id).join(', ')}`);
  const discussions = before.filter(t => !t.isResolved && t.commentCount > 1).map(t => t.rootCommentId);
  return { resolved, stale, discussions };
}

async function foldAndMinimizeReviews(github, core, target, reviews, reason = 'a newer one replaces it') {
  for (const old of reviews) {
    const body = old.body || '';
    const alreadyFolded = body.startsWith(`${PREFIX}${FOLDED_PREFIX}`);
    if (body.startsWith(PREFIX) && !alreadyFolded) {
      const rest = body.slice(PREFIX.length).replace(/^\n+/, '');
      const sha12 = String(old.commit_id || '').slice(0, 12);
      const summary = sha12
        ? `${FOLDED_PREFIX} of ${sha12}; ${reason}</summary>`
        : `${FOLDED_PREFIX}; ${reason}</summary>`;
      try {
        await github.rest.pulls.updateReview({
          ...target, review_id: old.id,
          body: defuseBotCommands(`${PREFIX}${summary}\n\n${rest}\n\n</details>`),
        });
      } catch (error) {
        core.warning(`Could not fold review ${old.id} (${error.status || error.message})`);
      }
    }
    if (!alreadyFolded && old.node_id && typeof github.graphql === 'function') {
      try {
        await github.graphql(MINIMIZE_MUTATION, { id: old.node_id });
      } catch (error) {
        core.warning(`Could not minimize review ${old.id} (${error.message})`);
      }
    }
  }
}

async function postReview(github, core, {
  owner, repo, pull_number, sha, pr, verdict, summary, findings = [],
  header = '', jobUrl = '', previous_findings = [], expectedDigest, runId = '', fingerprint, checkInput,
}) {
  const target = { owner, repo, pull_number };
  const { pulls } = github.rest;
  const issueComment = async (body, status = 'comment') => {
    if (checkInput) {
      if (!await checkInput((await pulls.get(target)).data)) return { status: 'stale' };
      const comments = await github.paginate(github.rest.issues.listComments, { owner, repo, issue_number: pull_number, per_page: 100 });
      const marker = `<!-- bot:incomplete:${runId} -->`;
      if (comments.some(c => c.user?.login === BOT_LOGIN && c.body?.startsWith(marker))) return { status };
      body = `${marker}\n${body}`;
    }
    await github.rest.issues.createComment({ owner, repo, issue_number: pull_number, body });
    return { status };
  };

  const jobLink = jobUrl ? ` ([review job](${jobUrl}))` : '';
  if (!VERDICTS.has(verdict) || !summary || !sha) {
    return issueComment(
      `${header}**Bot review: did not finish.** No valid structured verdict was produced, so it does not count as a review. Comment \`@torchxpubot review\` to re-run it.${jobLink}`, 'incomplete'
    );
  }
  if (!isCurrentPR(pr, sha)) {
    return issueComment(
      `${header}**Bot review of ${sha.slice(0, 7)}:** The PR changed or opted out before publication. No review threads were created.${jobLink}`,
      'stale'
    );
  }

  const clean = verdict === 'ready_for_human_review';
  const inGate = isInGatePR(pr, sha);
  const author = pr.user?.login || '';
  const wantEvent = inGate && author !== BOT_LOGIN ? (clean ? 'APPROVE' : 'REQUEST_CHANGES') : 'COMMENT';
  const safeRunId = runId ? String(runId).replace(/[^A-Za-z0-9_.:-]/g, '') : '';
  const artifactHash = safeRunId ? crypto.createHash('sha256')
    .update(JSON.stringify({ verdict, summary, findings, previous_findings, expectedDigest: expectedDigest ?? null, inGate }))
    .digest('hex').slice(0, 16) : '';
  const runTag = safeRunId ? `<!-- bot:review-run:${safeRunId}:${sha}:${artifactHash} -->` : '';

  const current = async () => {
    const live = (await pulls.get(target)).data;
    if (checkInput && !await checkInput(live)) return false;
    return inGate ? isInGatePR(live, sha) : isCurrentPR(live, sha);
  };
  const incomplete = reason => issueComment(`${header}**Bot review: incomplete.** ${reason}${jobLink}`, 'incomplete');
  if (clean && findings.some(f => f.severity === 'blocking')) {
    return incomplete('The verdict contradicts a blocking finding.');
  }
  const decisions = new Map(previous_findings.map(d => [d.thread_id, d]));
  const before = await fetchBotThreads(github, core, target);
  if (!before) return incomplete('Could not read review threads. Please retry.');

  const parseBefore = body => {
    const m = /^<!-- bot:review-run:[^\n]+-->\n<!-- bot:review-before:(\d+) -->(?:\n|$)/.exec(body || '');
    return m ? Number(m[1]) : null;
  };
  let posted, request, fallback, withdrawBound;
  if (runTag) {
    const priorReviews = await github.paginate(pulls.listReviews, { ...target, per_page: 100 });
    const comments = await github.paginate(github.rest.issues.listComments, { owner, repo, issue_number: pull_number, per_page: 100 });
    // A newer publication can exist even if writing its commit status failed.
    if (checkInput && [...priorReviews, ...comments].some(r => r.user?.login === BOT_LOGIN &&
      Number(/^(?:<!-- bot:review -->\s*)?<!-- bot:review-run:(\d+):/.exec(r.body)?.[1]) > Number(runId.split(':')[0]))) {
      return { status: 'stale' };
    }
    const hasRunReview = r => r.user?.login === BOT_LOGIN && r.commit_id === sha &&
      (r.body?.startsWith(`${PREFIX}${runTag}\n`) ||
        (r.body?.startsWith(`${PREFIX}${FOLDED_PREFIX}`) && r.body.includes(`</summary>\n\n${runTag}\n`)));
    const existingReview = priorReviews.findLast(hasRunReview);
    if (existingReview) {
      const active = existingReview.body.startsWith(`${PREFIX}${runTag}\n`) &&
        (existingReview.state === 'COMMENTED' ||
          (clean ? existingReview.state === 'APPROVED' : existingReview.state === 'CHANGES_REQUESTED'));
      const superseded = !active ||
        priorReviews.some(r => r.id > existingReview.id && isBotReview(r)) ||
        comments.some(c => c.user?.login === BOT_LOGIN && (parseBefore(c.body) ?? -1) >= existingReview.id);
      if (superseded) return { status: 'stale' };
      posted = existingReview;
      withdrawBound = existingReview.id;
      const reusedEvent = existingReview.state === 'CHANGES_REQUESTED' ? 'REQUEST_CHANGES'
        : existingReview.state === 'APPROVED' ? 'APPROVE' : 'COMMENT';
      request = { event: reusedEvent, body: existingReview.body };
    } else {
      const existingComment = comments.findLast(c => c.user?.login === BOT_LOGIN && c.body?.startsWith(`${runTag}\n`));
      if (existingComment) {
        const beforeId = parseBefore(existingComment.body);
        const superseded = (beforeId != null && priorReviews.some(r => r.id > beforeId && isBotReview(r))) ||
          comments.some(c => c.id > existingComment.id && c.user?.login === BOT_LOGIN && c.body?.startsWith('<!-- bot:review-run:'));
        if (superseded) return { status: 'stale' };
        fallback = { data: existingComment };
        withdrawBound = (beforeId ?? 0) + 1;
      }
    }
  }
  const reused = Boolean(posted || fallback);

  const open = new Map(before.filter(t => !t.isResolved && t.reviewId !== posted?.id).map(t => [t.id, t]));
  const link = t => `https://github.com/${owner}/${repo}/pull/${pull_number}#discussion_r${t.rootCommentId}`;
  const annotated = findings.map(f => {
    const thread = open.get(f.previous_thread_id);
    if (!thread) return f;
    return { ...f, discussion: link(thread) };
  });
  const settled = t => ['fixed', 'accepted_explanation', 'downgraded'].includes(decisions.get(t.id)?.resolution) &&
    !findings.some(f => f.previous_thread_id === t.id && f.severity === 'blocking');
  const beforeDigest = threadDigest([...open.values()]);
  const matchesPrior = expectedDigest === undefined || (beforeDigest === expectedDigest &&
    ![...decisions.keys()].some(id => !open.has(id)));
  if (!reused && !matchesPrior) {
    return incomplete('Review threads changed during the run. Please retry against the latest discussion.');
  }
  // An objection from anyone other than the PR author needs human resolution.
  const candidates = [...open.values()].filter(t => decisions.has(t.id));
  const canResolve = t => settled(t) && (t.replies || []).every(c =>
    c.author === BOT_LOGIN || (author && c.author === author));
  if (!reused && clean) {
    const unsettled = [...open.values()].filter(t => !settled(t));
    if (unsettled.length) return incomplete(`Could not verify resolution. Please check: ${unsettled.map(link).join(' ')}`);
    const manual = candidates.filter(t => !canResolve(t));
    if (manual.length) return incomplete(`A maintainer must check and resolve these threads before retrying: ${manual.map(link).join(' ')}`);
  }

  const bodyFor = inline => {
    const body = composeReviewBody({
      owner, repo, pull_number, sha, verdict, summary, findings: annotated,
      inline, header, jobUrl, inGate, author,
    });
    const inputTag = /^[a-f0-9]{64}$/.test(fingerprint) ? `<!-- bot:input:${fingerprint} -->\n` : '';
    return runTag ? `${PREFIX}${runTag}\n${inputTag}${body.slice(PREFIX.length)}` : body;
  };

  async function retract(posted, event, postedBody, expected) {
    const reviewId = posted.id;
    const dismissable = event === 'REQUEST_CHANGES' || event === 'APPROVE';
    if (dismissable) {
      try {
        await pulls.dismissReview({
          ...target, review_id: reviewId,
          message: 'Withdrawn: PR changed or opted out before automated review publication.',
        });
      } catch (error) {
        core.warning(`Could not dismiss stale review ${reviewId}: ${error.message}`);
      }
    }
    const threads = await fetchBotThreads(github, core, target);
    const own = threads?.filter(t => t.reviewId === reviewId);
    if (!own || own.length < expected) throw new Error(`Could not verify stale review threads for ${reviewId}`);
    const result = await resolveThreads(github, core, target, own.filter(t => !t.isResolved), () => true);
    if (result.threads.some(t => t.reviewId === reviewId && !t.isResolved)) {
      throw new Error(`Unresolved threads on stale review ${reviewId}`);
    }
    if (dismissable) {
      const reviews = await github.paginate(pulls.listReviews, { ...target, per_page: 100 });
      const activeState = event === 'APPROVE' ? 'APPROVED' : 'CHANGES_REQUESTED';
      if (reviews.some(r => r.id === reviewId && r.state === activeState)) {
        const kind = event === 'APPROVE' ? 'approval' : 'change request';
        throw new Error(`Could not retract stale ${kind} ${reviewId}`);
      }
    }
    await foldAndMinimizeReviews(
      github, core, target,
      [{ id: reviewId, node_id: posted.node_id, commit_id: sha, body: postedBody }],
      'withdrawn: the PR changed while it was posted'
    );
    return { status: 'retracted', reviewId };
  }

  if (!reused) {
    const base = { ...target, commit_id: sha, event: wantEvent };
    const comments = inlineComments(annotated);
    const fallbackBody = bodyFor(false);
    const attempts = [{ ...base, body: fallbackBody }];
    if (comments.length) attempts.unshift({ ...base, comments, body: bodyFor(true) });
    if (wantEvent !== 'COMMENT') attempts.push({ ...base, event: 'COMMENT', body: fallbackBody });
    for (request of attempts) {
      if (!await current()) return { status: 'stale' };
      try {
        posted = (await pulls.createReview(request)).data;
        withdrawBound = posted.id;
        break;
      } catch (error) {
        if (error.status !== 422) throw error;
        core.warning(`GitHub rejected ${request.event} review; falling back`);
      }
    }
    if (!posted) {
      if (!await current()) return { status: 'stale' };
      const reviewsNow = await github.paginate(pulls.listReviews, { ...target, per_page: 100 });
      const maxReviewId = reviewsNow.reduce((m, r) => Math.max(m, r.id || 0), 0);
      withdrawBound = maxReviewId + 1;
      const bodyWithoutPrefix = fallbackBody.replace(PREFIX, '');
      const fallbackText = runTag
        ? `${runTag}\n<!-- bot:review-before:${maxReviewId} -->\n${bodyWithoutPrefix.slice(runTag.length + 1)}`
        : bodyWithoutPrefix;
      fallback = await github.rest.issues.createComment({
        owner, repo, issue_number: pull_number, body: fallbackText,
      });
    }
  }
  async function stale() {
    if (reused) return { status: 'stale' };
    if (posted) return retract(posted, request.event, request.body, request.comments?.length || 0);
    if (!fallback?.data?.id) return { status: 'stale' };
    await github.rest.issues.updateComment({
      owner, repo, comment_id: fallback.data.id,
      body: `${header}**Bot review of ${sha.slice(0, 7)} withdrawn:** The PR changed or opted out during publication.`,
    });
    return { status: 'retracted' };
  }
  const outcome = posted ? { status: 'published', reviewId: posted.id, event: request.event } : { status: 'comment' };

  async function markIncomplete(reason) {
    if (clean) {
      const body = `${header}**Bot review: incomplete.** ${reason} Please retry.${jobLink}`;
      if (posted) {
        if (request.event === 'APPROVE') {
          try {
            await pulls.dismissReview({ ...target, review_id: posted.id, message: `Withdrawn: ${reason}` });
          } catch (error) {
            core.warning(`Could not dismiss incomplete approval ${posted.id}: ${error.message}`);
          }
        }
        await pulls.updateReview({ ...target, review_id: posted.id, body: PREFIX + body });
      } else await github.rest.issues.updateComment({ owner, repo, comment_id: fallback.data.id, body });
    } else core.warning(`Review cleanup skipped: ${reason}`);
    return { status: 'incomplete' };
  }

  let remaining;
  async function finish() {
    if (posted) {
      try {
        const reviews = await github.paginate(pulls.listReviews, { ...target, per_page: 100 });
        const superseded = reviews.filter(old => old.id < posted.id && isBotReview(old) &&
          !remaining.some(t => t.reviewId === old.id) &&
          (old.state !== 'CHANGES_REQUESTED' || request.event === 'REQUEST_CHANGES'));
        await foldAndMinimizeReviews(github, core, target, superseded);
      } catch (error) {
        core.warning(`Could not clean earlier bot reviews (${error.message})`);
      }
    }
    return outcome;
  }

  let stage = 'PR status';
  try {
    if (!await current()) return stale();
    if (reused && !matchesPrior) {
      remaining = before.filter(t => !t.isResolved);
      if (clean) {
        if (remaining.length) return markIncomplete('Bot review threads remain unresolved.');
        stage = 'withdrawal of earlier bot change requests';
        const result = await withdrawBotChangeRequests(github, core, {
          ...target, sha, olderThan: withdrawBound, requireGate: inGate,
          reason: `Withdrawn: automated review of ${sha.slice(0, 12)} found no blocking issues.`,
        });
        stage = 'PR status';
        if (result.stale || !await current()) return stale();
      } else {
        const pendingCleanup = [...open.values()].some(t => decisions.has(t.id) && (canResolve(t) ||
          (decisions.get(t.id).resolution !== 'unverified' && neutralize(decisions.get(t.id).reason, MAX_MESSAGE) &&
            author && t.replies?.at(-1)?.author === author)));
        if (pendingCleanup) return markIncomplete('Previous review cleanup did not finish.');
      }
      return finish();
    }
    if (reused && clean) {
      const unsettled = [...open.values()].filter(t => !settled(t));
      if (unsettled.length) return markIncomplete(`Could not verify resolution. Please check: ${unsettled.map(link).join(' ')}`);
      const manual = candidates.filter(t => !canResolve(t));
      if (manual.length) return markIncomplete(`A maintainer must check and resolve these threads before retrying: ${manual.map(link).join(' ')}`);
    }
    // Never act on a discussion that changed during publication.
    const live = await fetchBotThreads(github, core, target);
    if (!live) return markIncomplete('Could not read review threads.');
    // Exclude new inline threads created by this publication.
    const existing = live.filter(t => !t.isResolved && t.reviewId !== posted?.id);
    if (threadDigest(existing) !== beforeDigest) {
      return markIncomplete('Review threads changed during publication.');
    }
    const pending = [];
    for (const t of candidates) {
      const { resolution, reason } = decisions.get(t.id);
      const body = neutralize(reason, MAX_MESSAGE);
      if (body && resolution !== 'unverified' && author && t.replies?.at(-1)?.author === author) {
        if (!await current()) return stale();
        try {
          const { data } = await pulls.createReplyForReviewComment({ ...target, comment_id: t.rootCommentId, body });
          if (!data?.id || data.user?.login !== BOT_LOGIN) return markIncomplete(`Could not verify reply to ${link(t)}.`);
          t.replies.push(replySnapshot(data));
          t.commentCount++;
        } catch (error) {
          core.warning(`Could not reply to ${t.id}: ${error.message}`);
          if (!await current()) return stale();
          if (!clean) continue;
          return markIncomplete(`Could not reply to ${link(t)}.`);
        }
      }
      if (canResolve(t)) pending.push(t);
    }
    stage = 'thread resolution';
    const ids = new Set(pending.map(t => t.id));
    const matches = (threads, isResolved) => threadDigest(threads.filter(t => ids.has(t.id))) ===
      threadDigest(pending.map(t => ({ ...t, isResolved })));
    if (pending.length) {
      const latest = await fetchBotThreads(github, core, target);
      if (!latest || !matches(latest, false)) return markIncomplete('Could not verify discussions before resolution.');
    }
    const verified = pending.length ? await resolveThreads(github, core, target, pending, current, ids) : { threads: live };
    stage = 'PR status';
    if (verified.stale || !await current()) return stale();
    if (!matches(verified.threads, true)) {
      stage = 'thread resolution';
      const byId = new Map(verified.threads.map(t => [t.id, t]));
      const changed = [];
      for (const t of pending) {
        const actual = byId.get(t.id);
        if (actual && threadDigest([actual]) === threadDigest([{ ...t, isResolved: true }])) continue;
        changed.push(t);
        if (!actual?.isResolved || actual.resolvedBy !== BOT_LOGIN) continue;
        const result = await github.graphql(UNRESOLVE_MUTATION, { id: t.id });
        if (result?.unresolveReviewThread?.thread?.isResolved !== false) {
          throw new Error(`Could not reopen bot thread ${t.id}`);
        }
      }
      const links = changed.length ? ` (${changed.map(link).join(' ')})` : '';
      return markIncomplete(`Review discussions changed during resolution${links}.`);
    }
    remaining = verified.threads.filter(t => !t.isResolved);
    if ([...open.keys()].some(id => !verified.threads.some(t => t.id === id))) return markIncomplete('A review thread disappeared.');
    if (clean) {
      if (remaining.length) return markIncomplete('Bot review threads remain unresolved.');
      stage = 'withdrawal of earlier bot change requests';
      const result = await withdrawBotChangeRequests(github, core, {
        ...target, sha, olderThan: withdrawBound, requireGate: inGate,
        reason: `Withdrawn: automated review of ${sha.slice(0, 12)} found no blocking issues.`,
      });
      stage = 'PR status';
      if (result.stale || !await current()) return stale();
    }
  } catch (error) {
    await markIncomplete(`Could not verify ${stage}.`).catch(e => core.warning(`Could not update incomplete review: ${e.message}`));
    throw error;
  }
  return finish();
}

postReview.withdrawBotChangeRequests = withdrawBotChangeRequests;
postReview.fetchBotThreads = fetchBotThreads;
postReview.threadDigest = threadDigest;
postReview.resolveOptedOutBotThreads = resolveOptedOutBotThreads;
postReview.foldAndMinimizeReviews = foldAndMinimizeReviews;
module.exports = postReview;
