// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const BOT_LOGIN = 'torchxpubot';
const MARKER = '<!-- bot:review -->';
const PREFIX = `${MARKER}\n`;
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
          path
          line
          diffSide
          comments(first: 1) {
            totalCount
            nodes {
              databaseId
              author { login }
              body
              reactions { totalCount }
              pullRequestReview { databaseId body }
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

const STOP_WORDS = new Set([
  'the', 'a', 'an', 'to', 'of', 'in', 'on', 'for', 'is', 'are', 'be', 'this',
  'that', 'and', 'or', 'it', 'with', 'as', 'at', 'by', 'from', 'not',
]);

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

// Only anchor additions and deletions. Context advances both line counters.
function changedLines(patch) {
  const lines = { LEFT: new Set(), RIGHT: new Set() };
  let left, right;
  for (const line of patch.split('\n')) {
    const hunk = /^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(line);
    if (hunk) {
      left = Number(hunk[1]);
      right = Number(hunk[2]);
    } else if (left !== undefined) {
      if (line.startsWith('-')) lines.LEFT.add(left++);
      if (line.startsWith('+')) lines.RIGHT.add(right++);
      if (line.startsWith(' ')) { left++; right++; }
    }
  }
  return lines;
}

function suggestion(text) {
  const first = text.split(/(?<=[.!?])\s+|\n/, 1)[0];
  if (first === text && first.length <= 150) return `**Non-blocking:** ${text}`;
  const cut = first.length > 150;
  const headline = (cut ? first.slice(0, 147) + '...' : first)
    .replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
    .replace(/`([^`]+)`/g, '<code>$1</code>');
  const rest = cut ? text : text.slice(first.length).trimStart();
  return `<details><summary>Non-blocking: ${headline}</summary>\n\n${rest}\n\n</details>`;
}

function extractCommentSeverity(body) {
  const raw = (body || '').trim();
  if (raw.startsWith('**Blocking:**')) return 'blocking';
  if (raw.startsWith('**Non-blocking:**') || raw.startsWith('<details><summary>Non-blocking:')) return 'non-blocking';
  return null;
}

function extractCommentText(body) {
  const raw = (body || '').trim();
  const plain = raw.match(/^\*\*(?:Blocking|Non-blocking):\*\*\s*([\s\S]+)$/);
  if (plain) return plain[1].trim();
  const folded = raw.match(/^<details><summary>Non-blocking:\s*([\s\S]*?)<\/summary>\s*([\s\S]*?)\s*<\/details>$/);
  if (!folded) return raw;
  const head = folded[1]
    .replace(/<\/?code>/g, '`')
    .replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&').trim();
  const rest = folded[2].trim();
  return head.endsWith('...') ? rest : `${head} ${rest}`.trim();
}

function normalizeText(text) {
  return (text || '').toLowerCase().replace(/[^a-z0-9_]+/g, ' ').trim();
}

function tokens(text) {
  return new Set(normalizeText(text).split(' ').filter(t => t.length >= 2 && !STOP_WORDS.has(t)));
}

// ponytail: Jaccard >= 0.5 on same (path, line, side) reuses rephrased findings
// while keeping distinct findings separate; embed explicit finding IDs if needed.
function findingMatchScore(existingText, newText) {
  const a = normalizeText(existingText);
  const b = normalizeText(newText);
  if (!a || !b) return 0;
  if (a === b) return 1;
  const ta = tokens(existingText);
  const tb = tokens(newText);
  if (!ta.size || !tb.size) return 0;
  let shared = 0;
  for (const t of ta) if (tb.has(t)) shared++;
  if (shared < 2) return 0;
  const jaccard = shared / (ta.size + tb.size - shared);
  return jaccard >= 0.5 ? jaccard : 0;
}

function inlineComments(files, findings, existingThreads = []) {
  const paths = new Set(findings.map(f => f?.path));
  const patches = new Map();
  for (const { filename, patch } of files) {
    if (patch && paths.has(filename)) patches.set(filename, changedLines(patch));
  }
  const seen = new Set();
  const comments = [];
  const blocking = [];
  const reusedThreadIds = new Set();
  const openThreads = existingThreads.filter(t => !t.isResolved && t.line != null);
  // Spend the inline comment budget on blocking findings first.
  const prioritized = [...findings].sort((a, b) =>
    Number(b?.severity === 'blocking') - Number(a?.severity === 'blocking'));
  for (const finding of prioritized) {
    const { path, line, side, severity, message } = finding || {};
    if (side !== 'LEFT' && side !== 'RIGHT') continue;
    if (!Number.isInteger(line) || line < 1) continue;
    const text = typeof message === 'string' ? message.trim() : '';
    if (!text) continue;
    if (severity !== 'blocking' && severity !== 'non-blocking') continue;
    const key = JSON.stringify([path, line, side, text]);
    if (seen.has(key)) continue;
    seen.add(key);

    // Match one-to-one against unresolved bot threads on the same line so a
    // persisting finding reuses its thread while distinct findings stay separate.
    let bestThread = null;
    let bestScore = 0;
    for (const thread of openThreads) {
      if (reusedThreadIds.has(thread.id)) continue;
      if (thread.path !== path || thread.line !== line || thread.side !== side || thread.severity !== severity) continue;
      const score = findingMatchScore(thread.text, text);
      if (score > bestScore) {
        bestScore = score;
        bestThread = thread;
      }
    }
    if (bestThread) {
      reusedThreadIds.add(bestThread.id);
      continue;
    }

    if (!patches.get(path)?.[side].has(line)) continue;
    if (comments.length === 25) continue;
    const body = severity === 'blocking' ? `**Blocking:** ${text}` : suggestion(text);
    const comment = { path, line, side, body };
    comments.push(comment);
    if (severity === 'blocking') blocking.push(comment);
  }
  return { comments, blocking, reusedThreadIds };
}

async function fetchBotThreads(github, core, { owner, repo, pull_number }) {
  if (typeof github.graphql !== 'function') return null;
  const threads = [];
  let cursor = null;
  try {
    while (true) {
      const data = await github.graphql(THREADS_QUERY, { owner, repo, number: pull_number, cursor });
      const conn = data?.repository?.pullRequest?.reviewThreads;
      if (!conn) return null;
      for (const node of conn.nodes || []) {
        const first = node?.comments?.nodes?.[0];
        if (!first || first.author?.login !== BOT_LOGIN) continue;
        const review = first.pullRequestReview;
        if (!review?.body?.includes(MARKER)) continue;
        threads.push({
          id: node.id,
          isResolved: Boolean(node.isResolved),
          path: node.path,
          line: node.line ?? null,
          side: node.diffSide,
          commentCount: node.comments.totalCount,
          rootCommentId: first.databaseId,
          reactionCount: first.reactions?.totalCount || 0,
          reviewId: review.databaseId,
          severity: extractCommentSeverity(first.body),
          text: extractCommentText(first.body),
        });
      }
      if (!conn.pageInfo?.hasNextPage) return threads;
      cursor = conn.pageInfo.endCursor;
    }
  } catch (error) {
    core.warning(`Could not read review threads (${error.message})`);
    return null;
  }
}

async function withdrawBotChangeRequests(github, core, {
  owner, repo, pull_number, sha, olderThan, reason, requireOptOut = false,
}) {
  const target = { owner, repo, pull_number };
  const { pulls } = github.rest;
  const scopeMatches = r => isBotReview(r) && r.state === 'CHANGES_REQUESTED' &&
    (olderThan == null || r.id < olderThan);
  const stillRelevant = async () => {
    const live = (await pulls.get(target)).data;
    if (sha && live.head.sha !== sha) return false;
    if (requireOptOut && !hasLabel(live, OPT_OUT)) return false;
    return true;
  };

  if (!(await stillRelevant())) return { withdrawn: 0, stale: true };
  const standing = (await github.paginate(pulls.listReviews, { ...target, per_page: 100 }))
    .filter(scopeMatches);
  if (!standing.length) return { withdrawn: 0, stale: false };
  // Re-check before mutating so a concurrent push or label change wins.
  if (!(await stillRelevant())) return { withdrawn: 0, stale: true };

  let withdrawn = 0;
  for (const r of standing) {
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

async function cleanSupersededThreads(github, core, {
  owner, repo, pull_number, reviewIds, reusedThreadIds,
}) {
  if (!reviewIds.size) return;
  const target = { owner, repo, pull_number };
  const { pulls } = github.rest;
  // Recheck both GraphQL thread state and REST comments right before cleanup.
  // Skip all deletion and resolution if discussion state cannot be verified.
  const threads = await fetchBotThreads(github, core, target);
  if (!threads) return;
  let restComments;
  try {
    restComments = await github.paginate(pulls.listReviewComments, { ...target, per_page: 100 });
  } catch (error) {
    core.warning(`Could not verify PR review comments (${error.status || error.message}); skipping cleanup`);
    return;
  }
  const byId = new Map();
  const repliedIds = new Set();
  for (const c of restComments) {
    byId.set(c.id, c);
    if (c.in_reply_to_id) repliedIds.add(c.in_reply_to_id);
  }

  for (const thread of threads) {
    if (!reviewIds.has(thread.reviewId) || reusedThreadIds.has(thread.id)) continue;
    const restRoot = byId.get(thread.rootCommentId);
    if (restRoot && restRoot.user?.login !== BOT_LOGIN) continue;
    const hasReply = thread.commentCount !== 1 || repliedIds.has(thread.rootCommentId);
    const hasReaction = thread.reactionCount > 0 || (restRoot?.reactions?.total_count || 0) > 0;
    if (!hasReply && !hasReaction) {
      if (!restRoot) continue;
      try {
        await pulls.deleteReviewComment({ owner, repo, comment_id: thread.rootCommentId });
      } catch (error) {
        if (error.status !== 404) {
          core.warning(`Could not delete superseded bot comment ${thread.rootCommentId} (${error.status || error.message})`);
        }
      }
      continue;
    }
    if (!thread.isResolved) {
      try {
        await github.graphql(RESOLVE_MUTATION, { id: thread.id });
      } catch (error) {
        core.warning(`Could not resolve superseded bot thread ${thread.id} (${error.message})`);
      }
    }
  }
}

async function foldReviews(github, core, target, reviews, summary = 'Previous automated review') {
  for (const old of reviews) {
    if (!old.body?.startsWith(PREFIX)) continue;
    try {
      await github.rest.pulls.updateReview({
        ...target, review_id: old.id,
        body: `<details><summary>${summary}</summary>\n\n${old.body}\n\n</details>`,
      });
    } catch (error) {
      core.warning(`Could not fold review ${old.id} (${error.status || error.message})`);
    }
  }
}

async function postReview(github, core, { owner, repo, pull_number, sha, pr, gate, text, render }) {
  // The Markdown is the complete review. The optional trailer only adds anchors.
  let findings = [];
  const marker = text.lastIndexOf('<!-- bot:findings -->');
  // Stop at the first closing fence: a quoted example may precede more review text.
  const trailer = marker > 0 && text[marker - 1] === '\n' &&
    text.slice(marker).match(/^<!-- bot:findings -->\s*```(json)?[ \t]*\r?\n([\s\S]*?)^```[ \t]*\r?$/im);
  if (trailer && text.slice(0, marker).trim() && !text.slice(marker + trailer[0].length).trim()) {
    text = text.slice(0, marker).trimEnd();
    if (trailer[1]) {
      try {
        const parsed = JSON.parse(trailer[2]);
        if (Array.isArray(parsed)) findings = parsed;
      } catch {
        core.warning('Malformed findings JSON; posting the Markdown review only');
      }
    } else {
      core.warning('Malformed findings trailer; posting the Markdown review only');
    }
  }

  const issueComment = async (stale = false) => {
    await github.rest.issues.createComment({
      owner, repo, issue_number: pull_number, body: render(text, stale),
    });
    return { status: stale ? 'stale' : 'comment' };
  };
  if (!gate || !sha) return issueComment();
  if (!isCurrentPR(pr, sha)) return issueComment(true);

  const clean = gate === 'ready_for_human_review';
  const wantRequest = gate === 'changes_requested' && isInGatePR(pr, sha);
  const target = { owner, repo, pull_number };
  const review = {
    ...target, commit_id: sha,
    event: wantRequest ? 'REQUEST_CHANGES' : 'COMMENT',
    body: PREFIX + render(text),
  };
  const { pulls } = github.rest;

  async function retract(posted, event) {
    const reviewId = posted.data.id;
    let dismissError = null;
    if (event === 'REQUEST_CHANGES') {
      try {
        await pulls.dismissReview({
          ...target, review_id: reviewId,
          message: 'Withdrawn: PR changed or opted out before automated review publication.',
        });
      } catch (error) {
        dismissError = error;
      }
    }
    await foldReviews(github, core, target, [{ id: reviewId, body: review.body }], 'Superseded automated review');
    await cleanSupersededThreads(github, core, {
      ...target, reviewIds: new Set([reviewId]), reusedThreadIds: new Set(),
    });
    if (dismissError) {
      throw new Error(`Could not retract stale change request ${reviewId}: ${dismissError.message}`);
    }
    return { status: 'retracted', reviewId };
  }

  async function publish(request, reusedThreadIds) {
    // Listing the diff and retrying rejected anchors can span a push or opt-out.
    const liveBefore = (await pulls.get(target)).data;
    if (!isCurrentPR(liveBefore, sha)) return issueComment(true);
    if (request.event === 'REQUEST_CHANGES' && !isInGatePR(liveBefore, sha)) {
      return issueComment(true);
    }

    const posted = await pulls.createReview(request);
    const liveAfter = (await pulls.get(target)).data;
    if (!isCurrentPR(liveAfter, sha) ||
        (request.event === 'REQUEST_CHANGES' && !isInGatePR(liveAfter, sha))) {
      return retract(posted, request.event);
    }

    // On a clean review, dismiss and verify withdrawal of earlier bot change
    // requests BEFORE folding or allowing promotion.
    if (clean) {
      const result = await withdrawBotChangeRequests(github, core, {
        ...target, sha, olderThan: posted.data.id,
        reason: `Withdrawn: automated review of ${sha.slice(0, 12)} found no blocking issues.`,
      });
      if (result.stale) return { status: 'stale', reviewId: posted.data.id };
    }

    // Folding and thread cleanup are best effort after a successful replacement.
    try {
      const reviews = await github.paginate(pulls.listReviews, { ...target, per_page: 100 });
      const current = reviews.findIndex(r => r.id === posted.data.id);
      const superseded = [];
      for (let i = current - 1; i >= 0; i--) {
        const old = reviews[i];
        if (!isBotReview(old)) continue;
        // Leave any still-standing change request untouched unless replaced by a new one.
        if (old.state === 'CHANGES_REQUESTED' && request.event !== 'REQUEST_CHANGES') continue;
        superseded.push(old);
      }
      await foldReviews(github, core, target, superseded);
      await cleanSupersededThreads(github, core, {
        ...target,
        reviewIds: new Set(superseded.map(r => r.id)),
        reusedThreadIds,
      });
    } catch (error) {
      core.warning(`Could not clean earlier bot reviews (${error.status || error.message})`);
    }
    return { status: 'published', reviewId: posted.data.id, event: request.event };
  }

  let reusedThreadIds = new Set();
  if (findings.length) {
    let files = [];
    try {
      files = await github.paginate(pulls.listFiles, { ...target, per_page: 100 });
    } catch (error) {
      core.warning(`Could not check diff lines (${error.status || error.message}); posting the Markdown review only`);
    }
    const existingThreads = (await fetchBotThreads(github, core, target)) || [];
    const { comments, blocking, reusedThreadIds: reused } = inlineComments(files, findings, existingThreads);
    reusedThreadIds = reused;
    const attempts = [comments];
    if (blocking.length && blocking.length < comments.length) attempts.push(blocking);
    for (const batch of attempts) {
      if (!batch.length) break;
      try {
        return await publish({ ...review, comments: batch }, reusedThreadIds);
      } catch (error) {
        if (error.status !== 422) throw error;
        core.warning(`GitHub rejected ${batch.length} inline comments; retrying with fewer or no anchors`);
      }
    }
  }
  try {
    return await publish(review, reusedThreadIds);
  } catch (error) {
    if (error.status !== 422) throw error;
    core.warning('GitHub rejected the review; posting a PR conversation comment');
    const res = await issueComment();
    if (clean) {
      const result = await withdrawBotChangeRequests(github, core, {
        ...target, sha,
        reason: `Withdrawn: automated review of ${sha.slice(0, 12)} found no blocking issues.`,
      });
      if (result.stale) return { status: 'stale' };
    }
    return res;
  }
}

postReview.withdrawBotChangeRequests = withdrawBotChangeRequests;
module.exports = postReview;
