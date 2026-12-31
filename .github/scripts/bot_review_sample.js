// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const { execFileSync } = require('node:child_process');
const { createHash } = require('node:crypto');
const { sha, text, positive } = require('./bot_review_history');

const digest = data => createHash('sha256').update(JSON.stringify(data)).digest('hex');
const groups = ['merged', 'reverted', 'revised'];

function time(value) {
  if (typeof value !== 'string' || !/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/.test(value) ||
      new Date(value).toISOString() !== value.replace('Z', '.000Z')) throw Error('Expected UTC seconds');
  return value;
}

function patches(base, revision) {
  const diff = (...args) => execFileSync('git', ['--literal-pathspecs', 'diff', '--no-ext-diff',
    '--no-textconv', '--no-color', '--no-renames', ...args], { encoding: 'utf8', maxBuffer: 16 << 20 });
  const names = diff('--name-status', '-z', base, revision, '--').split('\0');
  const files = [];
  for (let i = 0; i < names.length - 1; i += 2) {
    const filename = names[i + 1];
    const status = { A: 'added', D: 'removed', M: 'modified' }[names[i]];
    const raw = diff('-U3', base, revision, '--', filename);
    const start = raw.indexOf('\n@@ ');
    if (!status || start < 0 || raw.includes('\uFFFD')) throw Error(`Unsupported diff: ${filename}`);
    files.push({ filename, status, patch: raw.slice(start + 1) });
  }
  return files;
}

function verify(manifest) {
  const { cases, id } = manifest;
  if (!Array.isArray(cases) || !cases.length || digest(cases) !== id) throw Error('Invalid sample digest');
  const seen = new Set();
  for (const { pr, group, cutoff, input } of cases) {
    const { base, revision, captured, title, body, evidence, files } = input;
    if (!positive(pr) || seen.has(pr) || !groups.includes(group) || !sha(revision) || !sha(base) ||
        time(captured) >= time(cutoff) || !text(title) || typeof body !== 'string' ||
        !Array.isArray(evidence) || !evidence.every(text) || !Array.isArray(files) || !files.length ||
        !files.every(f => text(f.filename) && text(f.patch) && ['added', 'removed', 'modified'].includes(f.status))) {
      throw Error(`Invalid frozen input for PR ${pr}`);
    }
    seen.add(pr);
  }
  return manifest;
}

function sample(archive, limit, load = patches) {
  if (!positive(limit)) throw Error('Expected a positive per-group limit');
  const cases = [];
  for (const group of groups) {
    const pool = archive.filter(row => row.group === group).sort((a, b) => a.pr - b.pr);
    for (const { pr, firstHuman, snapshots, finalRevision, evidence = [] } of pool.slice(0, limit)) {
      const cutoff = time(firstHuman);
      const eligible = snapshots.filter(s => time(s.captured) < cutoff)
        .sort((a, b) => b.captured.localeCompare(a.captured));
      if (!eligible.length || eligible[0].captured === eligible[1]?.captured) throw Error(`Ambiguous snapshot: ${pr}`);
      const { base, revision, captured, title, body } = eligible[0];
      if (!sha(base) || !sha(revision) || (group === 'revised' && (!sha(finalRevision) || finalRevision === revision))) {
        throw Error(`Expected pinned pre-fix revision: ${pr}`);
      }
      const prior = evidence.filter(e => time(e.created) < cutoff && time(e.updated) < cutoff &&
        e.created <= e.updated && e.revision === revision).map(e => e.text);
      cases.push({ pr, group, cutoff, input: { base, revision, captured, title, body,
        evidence: prior, files: load(base, revision) } });
    }
  }
  return verify({ id: digest(cases), cases });
}

module.exports = { sample, verify, digest, patches };
if (require.main === module) {
  const archive = JSON.parse(require('node:fs').readFileSync(process.argv[2], 'utf8'));
  console.log(JSON.stringify(sample(archive, Number(process.argv[3]))));
}
