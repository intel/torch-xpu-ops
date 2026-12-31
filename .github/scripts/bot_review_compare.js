// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const { history, text } = require('./bot_review_history');
const { verify } = require('./bot_review_sample');

function tally(values) {
  const counts = new Map();
  for (const v of values) counts.set(v, (counts.get(v) || 0) + 1);
  return Object.fromEntries(counts);
}

function measure(rows, select) {
  const values = rows.map(select).filter(v => v != null);
  const total = values.reduce((a, b) => a + Number(b), 0);
  return { total, n: values.length, missing: rows.length - values.length,
    mean: values.length ? total / values.length : null };
}

function compare(sample, old, next, judgments = []) {
  const { cases, id } = verify(sample);
  const pins = new Map(cases.map(c => [c.pr, c.input.revision]));
  if (old.policy === next.policy) throw Error('Expected distinct policies');
  const results = [old, next].map(({ manifest, policy, rows }) => {
    if (manifest !== id || !text(policy)) throw Error('Mismatched manifest or policy');
    const byPr = new Map();
    for (const row of history(rows)) {
      if (row.policy !== policy || row.run !== id || pins.get(row.pr) !== row.revision ||
          byPr.has(row.pr) || !Array.isArray(row.findings)) throw Error('Unmatched replay row');
      byPr.set(row.pr, row);
    }
    return byPr;
  });
  const labels = new Map();
  const count = n => Number.isSafeInteger(n) && n >= 0;
  for (const j of judgments) {
    if (!pins.has(j.pr) || pins.get(j.pr) !== j.revision || labels.has(j.pr) || !text(j.note) ||
        (j.blockers != null && !count(j.blockers)) ||
        ![j.humanGL, j.expectedGL].every(v => v == null || ['LAND', 'NO_LAND'].includes(v))) {
      throw Error('Invalid adjudication');
    }
    for (const [policy, score] of Object.entries(j.scores ?? {})) {
      const row = results[[old.policy, next.policy].indexOf(policy)]?.get(j.pr);
      if (!row?.verdict || (score.missed != null && (!count(score.missed) || !count(j.blockers) ||
          score.missed > j.blockers || (row.verdict === 'ready_for_human_review' && score.missed !== j.blockers))) ||
          (score.falsePositives != null && (!count(score.falsePositives) || score.falsePositives > row.findings.length))) {
        throw Error('Invalid finding counts');
      }
    }
    labels.set(j.pr, j);
  }

  const paired = cases.map(({ pr, group }) => ({ pr, group, label: labels.get(pr),
    old: results[0].get(pr), next: results[1].get(pr) }));
  const complete = paired.filter(c => c.old?.verdict && c.next?.verdict);
  function summarize(side, policy) {
    const rows = paired.map(c => c[side]);
    const valid = complete.map(c => ({ ...c, row: c[side], score: c.label?.scores?.[policy] }));
    const gl = valid.filter(c => c.row.gl);
    const land = gl.filter(c => c.row.gl.status === 'LAND');
    const classes = new Set(land.map(c => c.row.gl.trivial_class ?? 'unknown'));
    const missed = measure(valid, c => c.score?.missed);
    const falsePositives = measure(valid, c => c.score?.falsePositives);
    missed.blockers = measure(valid, c => c.score?.missed != null ? c.label.blockers : null).total;
    falsePositives.findings = measure(valid, c => c.score?.falsePositives != null ? c.row.findings.length : null).total;
    return {
      policy, records: rows.filter(Boolean).length, missingRows: rows.filter(r => !r).length,
      invalid: rows.filter(r => r && !r.verdict).length,
      costUsd: measure(rows, r => r?.costUsd), latencyMs: measure(rows, r => r?.latencyMs),
      missed, falsePositives,
      gl: {
        coverage: measure(valid, c => Boolean(c.row.gl)), land: measure(gl, c => c.row.gl.status === 'LAND'),
        falseLand: measure(land, c => c.label?.expectedGL ? c.label.expectedGL !== 'LAND' : null),
        humanDisagreement: measure(gl, c => c.label?.humanGL ? c.label.humanGL !== c.row.gl.status : null),
        revertsByClass: Object.fromEntries([...classes].map(name => [name, measure(
          land.filter(c => (c.row.gl.trivial_class ?? 'unknown') === name), c => c.group === 'reverted')])),
      },
    };
  }
  const transition = (a, b) => `${a ?? 'missing'} -> ${b ?? 'missing'}`;
  return {
    manifest: id, sample: cases.length, groups: tally(cases.map(c => c.group)), paired: complete.length,
    transitions: tally(paired.map(c => transition(c.old?.verdict, c.next?.verdict))),
    glTransitions: tally(paired.map(c => transition(c.old?.gl?.status, c.next?.gl?.status))),
    old: summarize('old', old.policy), next: summarize('next', next.policy),
    audit: paired.map(c => ({ pr: c.pr, revision: pins.get(c.pr),
      verdict: transition(c.old?.verdict, c.next?.verdict), gl: transition(c.old?.gl?.status, c.next?.gl?.status),
      adjudication: c.label ?? null })),
  };
}

module.exports = { compare };
if (require.main === module) {
  const files = process.argv.slice(2).map(path => JSON.parse(require('node:fs').readFileSync(path, 'utf8')));
  console.log(JSON.stringify(compare(...files), null, 2));
}
