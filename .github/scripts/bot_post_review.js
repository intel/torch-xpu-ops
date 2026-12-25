// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const crypto = require('node:crypto');
const {
  defuseBotCommands, MARKER, PREFIX,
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
  return review?.user?.login === BOT_LOGIN && Boolean(review.body?.includes(MARKER));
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

module.exports = { withdrawBotChangeRequests, fetchBotThreads, threadDigest, resolveOptedOutBotThreads, foldAndMinimizeReviews };
