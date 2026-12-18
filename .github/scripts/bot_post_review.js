// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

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

function inlineComments(files, findings, report) {
  const paths = new Set(findings.map(f => f?.path));
  const patches = new Map();
  for (const { filename, patch } of files) {
    if (patch && paths.has(filename)) patches.set(filename, changedLines(patch));
  }
  const seen = new Set();
  const comments = [];
  const blocking = [];
  // Spend the inline comment budget on blocking findings first.
  const prioritized = [...findings].sort((a, b) =>
    Number(b?.severity === 'blocking') - Number(a?.severity === 'blocking'));
  for (const finding of prioritized) {
    const { path, line, side, severity, message } = finding || {};
    if (side !== 'LEFT' && side !== 'RIGHT') continue;
    if (!patches.get(path)?.[side].has(line)) continue;
    const text = typeof message === 'string' ? message.trim() : '';
    if (!text) continue;
    if (severity !== 'blocking' && severity !== 'non-blocking') continue;
    const key = JSON.stringify([path, line, side, text]);
    if (seen.has(key)) continue;
    seen.add(key);
    const messageBody = severity === 'blocking' ? `**Blocking:** ${text}` : suggestion(text);
    report.searchParams.set('finding', `${path}:${line}`);
    const body = `${messageBody}\n\n<sub>[Report this finding](${report})</sub>`;
    const comment = { path, line, side, body };
    comments.push(comment);
    if (severity === 'blocking') blocking.push(comment);
    if (comments.length === 25) break;
  }
  return { comments, blocking };
}

module.exports = async function postReview(github, core, { owner, repo, pull_number, sha, pr, gate, text, render, jobUrl }) {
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
  const currentPR = p => p.state === 'open' && p.head.sha === sha &&
    !p.labels.some(label => label.name === 'no automated review');
  const issueComment = (stale = false) => github.rest.issues.createComment({
    owner, repo, issue_number: pull_number, body: render(text, stale),
  });
  if (!gate || !sha) return issueComment();
  if (!currentPR(pr)) return issueComment(true);

  const target = { owner, repo, pull_number };
  const prefix = '<!-- bot:review -->\n';
  const review = { ...target, commit_id: sha, event: 'COMMENT', body: prefix + render(text) };
  const { pulls } = github.rest;
  async function publish(request) {
    // Listing the diff and retrying rejected anchors can span a push or opt-out.
    if (!currentPR((await pulls.get(target)).data)) return issueComment(true);
    const posted = await pulls.createReview(request);
    // Folding is best effort. Never retry a successful post on a cleanup error.
    try {
      const reviews = await github.paginate(pulls.listReviews, { ...target, per_page: 100 });
      // GitHub returns reviews chronologically. Leave concurrent later reviews alone.
      const current = reviews.findIndex(r => r.id === posted.data.id);
      for (let i = current - 1; i >= 0; i--) {
        const old = reviews[i];
        if (old.user?.login !== 'torchxpubot' || old.state !== 'COMMENTED' || !old.body?.startsWith(prefix)) continue;
        try {
          await pulls.updateReview({
            ...target, review_id: old.id,
            body: `<details><summary>Previous automated review</summary>\n\n${old.body}\n\n</details>`,
          });
        } catch (error) {
          core.warning(`Could not fold review ${old.id} (${error.status})`);
        }
      }
    } catch (error) {
      core.warning(`Could not fold earlier bot reviews (${error.status})`);
    }
    return posted;
  }
  if (findings.length) {
    let files = [];
    try {
      files = await github.paginate(pulls.listFiles, { ...target, per_page: 100 });
    } catch (error) {
      core.warning(`Could not check diff lines (${error.status}); posting the Markdown review only`);
    }
    const base = `https://github.com/${owner}/${repo}`;
    const report = new URL(`${base}/issues/new`);
    report.search = new URLSearchParams({
      template: 'ai-pr-review-feedback.yml', title: `[AI PR review] ${owner}/${repo}#${pull_number}`,
      pr: `${base}/pull/${pull_number}`, commit: sha, run: jobUrl,
    });
    const { comments, blocking } = inlineComments(files, findings, report);
    const attempts = [comments];
    if (blocking.length && blocking.length < comments.length) attempts.push(blocking);
    for (const batch of attempts) {
      if (!batch.length) break;
      try {
        return await publish({ ...review, comments: batch });
      } catch (error) {
        if (error.status !== 422) throw error;
        core.warning(`GitHub rejected ${batch.length} inline comments; retrying with fewer or no anchors`);
      }
    }
  }
  try {
    return await publish(review);
  } catch (error) {
    if (error.status !== 422) throw error;
    core.warning('GitHub rejected the review; posting a PR conversation comment');
    return issueComment();
  }
};
