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

module.exports = { upperContext };
