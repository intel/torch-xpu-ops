// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const fs = require('node:fs');
const { VERDICTS } = require('./bot_review_verdict');
const sha = value => typeof value === 'string' && /^[a-f0-9]{40}$/.test(value);
const text = value => typeof value === 'string' && value.trim().length > 0;
const positive = value => Number.isSafeInteger(value) && value > 0;

function validate(row) {
  const { pr, revision, policy, run, attempt, verdict, reason, costUsd, latencyMs, gl } = row;
  if (!positive(pr) || !sha(revision) || !text(policy) || !text(run) || !positive(attempt) ||
      !(VERDICTS.has(verdict) || verdict === null) || !text(reason) ||
      ![costUsd, latencyMs].every(v => v === null || (Number.isFinite(v) && v >= 0))) {
    throw Error('Invalid review decision');
  }
  if (gl !== undefined && (!['LAND', 'NO_LAND'].includes(gl?.status) ||
      ![gl.mode, gl.trivial_class, gl.reason].every(v => v == null || text(v)))) {
    throw Error('Invalid GreenLight decision');
  }
  return row;
}

function history(rows) {
  const latest = new Map();
  for (const row of rows) {
    validate(row);
    const key = JSON.stringify([row.pr, row.revision, row.policy, row.run]);
    const prior = latest.get(key);
    if (prior?.attempt === row.attempt && !require('node:util').isDeepStrictEqual(prior, row)) {
      throw Error('Conflicting review attempt');
    }
    if (!prior || row.attempt > prior.attempt) latest.set(key, row);
  }
  return [...latest.values()];
}

function decision(env, result, execution = {}) {
  return validate({
    pr: Number(env.PR), revision: env.REVISION, policy: env.GITHUB_SHA,
    run: env.GITHUB_RUN_ID, attempt: Number(env.GITHUB_RUN_ATTEMPT),
    verdict: result.verdict, reason: result.summary || result.status,
    costUsd: execution.measured_cost_usd ?? null, latencyMs: execution.duration_ms ?? null,
    ...(result.greenlight && { gl: result.greenlight }),
  });
}

module.exports = { decision, history, validate, sha, text, positive };

if (require.main === module) {
  const read = path => JSON.parse(fs.readFileSync(path, 'utf8'));
  const paths = process.argv.slice(2);
  console.log(JSON.stringify(paths.length ? history(paths.map(read)) :
    decision(process.env, read('review-output/verdict.json'), read('review-output/execution.json').at(-1))));
}
