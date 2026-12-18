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

function inlineComments(files, findings) {
  const paths = new Set(findings.map(f => f?.path));
  const patches = new Map();
  for (const { filename, patch } of files) {
    if (patch && paths.has(filename)) patches.set(filename, changedLines(patch));
  }
  const seen = new Set();
  const comments = [];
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
    const body = severity === 'blocking'
      ? `**Blocking:** ${text}`
      : `<details><summary>Non-blocking suggestion</summary>\n\n${text}\n\n</details>`;
    comments.push({ path, line, side, body });
    if (comments.length === 30) break;
  }
  return comments;
}

module.exports = async function postReview(github, core, { owner, repo, pull_number, sha, pr, gate, text, render }) {
  // The Markdown is the complete review. The optional trailer only adds anchors.
  let findings = [];
  const marker = text.lastIndexOf('<!-- bot:findings -->');
  if (marker > 0 && text[marker - 1] === '\n' && text.slice(0, marker).trim() &&
      /^<!-- bot:findings -->\s*```(?:json)?\s/i.test(text.slice(marker))) {
    const trailer = text.slice(marker).match(/^<!-- bot:findings -->\s*```json\s*([\s\S]*?)\s*```\s*$/i);
    text = text.slice(0, marker).trimEnd();
    if (trailer) {
      try {
        const parsed = JSON.parse(trailer[1]);
        if (Array.isArray(parsed)) findings = parsed;
      } catch {
        core.warning('Malformed findings JSON; posting the Markdown review only');
      }
    } else {
      core.warning('Malformed findings trailer; posting the Markdown review only');
    }
  }
  const body = render(text);
  const issueComment = () => github.rest.issues.createComment({ owner, repo, issue_number: pull_number, body });
  if (!gate || pr.state !== 'open' || !sha || pr.head.sha !== sha ||
      pr.labels.some(label => label.name === 'no automated review')) return issueComment();

  const target = { owner, repo, pull_number };
  const review = { ...target, commit_id: sha, event: 'COMMENT', body };
  const { pulls } = github.rest;
  if (findings.length) {
    let files = [];
    try {
      files = await github.paginate(pulls.listFiles, { ...target, per_page: 100 });
    } catch (error) {
      core.warning(`Could not check diff lines (${error.status}); posting the Markdown review only`);
    }
    const comments = inlineComments(files, findings);
    if (comments.length) {
      try {
        return await pulls.createReview({ ...review, comments });
      } catch (error) {
        if (error.status !== 422) throw error;
        core.warning('GitHub rejected inline comments; retrying with the complete review body');
      }
    }
  }
  try {
    return await pulls.createReview(review);
  } catch (error) {
    if (error.status !== 422) throw error;
    core.warning('GitHub rejected the review; posting a PR conversation comment');
    return issueComment();
  }
};
