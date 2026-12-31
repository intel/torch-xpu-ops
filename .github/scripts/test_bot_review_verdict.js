// Copyright 2026 Intel Corporation
// Licensed under the Apache License, Version 2.0

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');
const {
  sanitizeVerdict, formatDiffForStageB, mergeExecutions,
  composeReviewBody, inlineComments, feedbackUrl,
} = require('./bot_review_verdict');

const sha = 'a'.repeat(40);
const summary = 'Fix integer overflow before merging. Recommendation: Request Changes.';
const cleanSummary = 'Looks good, no blocking issues. Recommendation: Approve.';
const finding = { path: 'a.cpp', line: 11, severity: 'blocking', message: 'Use int64.' };
const files = [
  { filename: 'a.cpp', status: 'modified', patch: '@@ -9,2 +10,2 @@\n ctx\n-old\n+new\n\\ No newline at end of file\n@@ -40 +41 @@\n-x\n+y' },
  { filename: 'old.cpp', status: 'removed', patch: '@@ -1,2 +0,0 @@\n-gone1\n-gone2' },
];

test('formatDiffForStageB annotates HEAD lines for modified files and deleted lines for removed files', () => {
  const { diff, filesList } = formatDiffForStageB(files);
  assert.equal(filesList, 'a.cpp\nold.cpp\n');
  assert.match(diff, /\[line 10\]  ctx/);
  assert.match(diff, /\[-\] -old/);
  assert.match(diff, /\[line 11\] \+new/);
  assert.match(diff, /\[deleted line 1\] -gone1/);
  assert.match(diff, /\[deleted line 2\] -gone2/);
});

const approve = `${cleanSummary}\nBOT_VERDICT: approve\n`;
const requestChanges = `${summary}\nBOT_VERDICT: request_changes\n`;
const ready = { verdict: 'ready_for_human_review', summary: cleanSummary, findings: [], previous_findings: [] };

test('sanitizeVerdict requires one exact final Stage A marker and checks the raw Stage B decision', () => {
  for (const text of [undefined, '', cleanSummary, `${approve}more`, approve + approve, requestChanges + approve,
    ' BOT_VERDICT: approve', 'BOT_VERDICT: approve ', 'BOT_VERDICT: unknown']) {
    assert.equal(sanitizeVerdict(ready, files, 'success', text).status, 'schema_invalid');
  }
  for (const text of [approve, 'Review\r\nBOT_VERDICT: needs_discussion\r\n']) {
    assert.equal(sanitizeVerdict(ready, files, 'success', text).verdict, ready.verdict);
  }
  for (const findings of [[], [finding]]) {
    assert.equal(sanitizeVerdict({ ...ready, findings }, files, 'success', requestChanges).verdict, null);
  }
});

test('sanitizeVerdict CLI reads Stage A after stepOutcome and fails closed without it', t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bot-sanitize-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const [diff, raw, out, markdown] = ['files.json', 'raw.json', 'out.json', 'review.md'].map(p => path.join(dir, p));
  fs.writeFileSync(diff, JSON.stringify(files));
  fs.writeFileSync(raw, JSON.stringify(ready));
  const run = (...args) => {
    require('node:child_process').execFileSync(process.execPath, [
      require.resolve('./bot_review_verdict'), '--sanitize', diff, raw, out, 'success', ...args,
    ]);
    return JSON.parse(fs.readFileSync(out, 'utf8')).status;
  };
  assert.equal(run(), 'schema_invalid');
  assert.equal(run(markdown), 'schema_invalid');
  fs.writeFileSync(markdown, approve);
  assert.equal(run(markdown), 'succeeded');
});

test('sanitizeVerdict validates schema, anchors against diff, neutralizes mentions/refs, and prioritizes blockers', () => {
  const raw = JSON.stringify({
    verdict: 'changes_requested',
    summary: 'Ping @alice and @torchxpubot about #123 and intel/torch-xpu-ops#456, mail dev@intel.com.',
    findings: [
      { path: 'a.cpp', line: 10, severity: 'non_blocking', message: 'Context line nit.' },
      { path: 'a.cpp', line: 11, severity: 'blocking', message: 'Fix overflow @bob #99.' },
      { path: 'old.cpp', line: 2, severity: 'non_blocking', message: 'Deleted line note.' },
      { path: 'a.cpp', line: 999, severity: 'blocking', message: 'Invalid line.' },
      { path: 'missing.cpp', line: 1, severity: 'blocking', message: 'Missing file.' },
    ],
  });
  const out = sanitizeVerdict(raw, files, 'success', requestChanges);
  assert.equal(out.status, 'succeeded');
  assert.equal(out.verdict, 'changes_requested');
  assert.equal(out.findings.length, 5);
  assert.equal(out.findings[0].severity, 'blocking');
  assert.equal(out.findings[0].line, 11);
  assert.deepEqual(out.findings.slice(1, 3), [
    { unanchored: true, path: 'a.cpp', severity: 'blocking', message: 'Invalid line.' },
    { unanchored: true, severity: 'blocking', message: 'Missing file.' },
  ]);
  assert.equal(out.findings[4].path, 'old.cpp');
  assert.equal(out.findings[4].removed, true);
  // Mentions and issue refs are defused, emails stay intact.
  assert.match(out.summary, /@ alice/);
  assert.match(out.summary, /@ torchxpubot/);
  assert.match(out.summary, /# 123/);
  assert.match(out.summary, /intel\/torch-xpu-ops# 456/);
  assert.match(out.summary, /dev@intel\.com/);
  assert.match(out.findings[0].message, /@ bob # 99/);
});

test('sanitizeVerdict blockers retain severity, even with missing or malformed coordinates', () => {
  for (const anchor of [{}, { path: [], line: '11' }, { path: 'a.cpp', line: 999 }]) {
    const item = { ...anchor, severity: 'blocking', message: 'Fix @bob #99.' };
    const out = sanitizeVerdict({ ...ready, findings: [item] }, files, 'success', approve);
    assert.equal(out.verdict, 'changes_requested');
    const location = anchor.path === 'a.cpp' ? { path: 'a.cpp' } : {};
    assert.deepEqual(out.findings, [{ ...location, unanchored: true, severity: 'blocking', message: 'Fix @ bob # 99.' }]);
  }
  assert.equal(sanitizeVerdict({ ...ready, findings: [finding] }, files, 'success', approve).verdict, 'changes_requested');
});

test('unanchored blockers keep distinct locations without opening inline threads', () => {
  const patches = [{ filename: 'a.cpp' }, { filename: 'b.cpp' }];
  const findings = [finding, { ...finding, path: 'b.cpp' }, { ...finding, line: 12 }, finding];
  const out = sanitizeVerdict({ verdict: 'changes_requested', summary, findings }, patches, 'success', requestChanges);
  assert.deepEqual(out.findings.map(f => f.path), ['a.cpp', 'b.cpp', 'a.cpp']);
  assert.ok(out.findings.every(f => f.unanchored && f.severity === 'blocking' && !('line' in f)));
  assert.deepEqual(inlineComments(out.findings), []);
  const body = composeReviewBody({ ...out, sha, inline: true });
  assert.ok(body.includes('`a.cpp`') && body.includes('`b.cpp`'));
  assert.ok(!body.includes('#L'));
});

test('sanitizeVerdict rejects invalid schema and requests without actionable blocking findings', () => {
  assert.equal(sanitizeVerdict(ready, files, 'failure').status, 'model_error');
  for (const raw of ['', '{bad', { ...ready, verdict: 'approve' }, { ...ready, summary: ' ' },
    { ...ready, findings: [finding, null] }, { ...ready, findings: [{ ...finding, severity: 'high' }] },
    { ...ready, findings: [{ ...finding, message: '\x00' }] }]) {
    assert.equal(sanitizeVerdict(raw, files, 'success', approve).status, 'schema_invalid');
  }
  for (const findings of [[], [{ ...finding, severity: 'non_blocking' }]]) {
    const raw = { verdict: 'changes_requested', summary, findings };
    assert.equal(sanitizeVerdict(raw, files, 'success', requestChanges).status, 'schema_invalid');
  }
});

test('sanitizeVerdict caps inline anchors only, keeping overflow and prioritizing blockers', () => {
  const many = [{ ...finding, severity: 'non_blocking' }, { severity: 'blocking', message: 'Missing test.' },
    ...Array.from({ length: 26 }, (_, i) => ({ ...finding, message: `Finding ${i}` }))];
  const capped = sanitizeVerdict({ verdict: 'changes_requested', summary, findings: many }, files, 'success', requestChanges);
  assert.equal(capped.findings.length, 28);
  assert.equal(capped.findings[0].severity, 'blocking');
  assert.equal(capped.findings.filter(f => f.severity === 'blocking' && !f.body_only && !f.unanchored).length, 25);
  assert.deepEqual(capped.findings[26], { ...many.at(-1), body_only: true });
});

test('sanitizeVerdict validates previous decisions and only links still-present blockers', () => {
  const previous = ['fixed', 'still_present', 'accepted_explanation', 'downgraded', 'unverified'].map((resolution, i) =>
    ({ thread_id: `T${i}`, resolution, reason: 'See @alice #42.' }));
  const linked = { ...finding, previous_thread_id: 'T1' };
  const raw = { verdict: 'changes_requested', summary, findings: [linked], previous_findings: previous };
  const out = sanitizeVerdict(raw, files, 'success', requestChanges);
  assert.deepEqual(out.previous_findings, previous.map(p => ({ ...p, reason: 'See @ alice # 42.' })));
  assert.deepEqual(out.findings, [linked]);
  for (const previous_findings of [null, {}, [null], [...previous, previous[0]],
    [{ ...previous[1], reason: ' ' }], [{ ...previous[1], resolution: 'unknown' }], [{ ...previous[1], thread_id: 1 }]]) {
    assert.equal(sanitizeVerdict({ ...raw, previous_findings }, files, 'success', requestChanges).status, 'schema_invalid');
  }
  for (const previous_thread_id of [1, '', 'T0', 'unknown']) {
    const findings = [{ ...finding, previous_thread_id }];
    assert.equal(sanitizeVerdict({ ...raw, findings }, files, 'success', requestChanges).status, 'schema_invalid');
  }
  assert.equal(sanitizeVerdict({ ...ready, previous_findings: previous }, files, 'success', approve).verdict, null);
});

test('mergeExecutions keeps status and usage without raw review text', t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'bot-exec-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const aPath = path.join(dir, 'a.json');
  const bPath = path.join(dir, 'b.json');
  fs.writeFileSync(aPath, JSON.stringify([{
    type: 'result', subtype: 'success', is_error: false, result: 'md',
    total_cost_usd: 0.4, modelUsage: { m: { inputTokens: 100, outputTokens: 20 } },
  }]));
  fs.writeFileSync(bPath, JSON.stringify([{
    type: 'result', subtype: 'success', is_error: false, result: '{}',
    total_cost_usd: 0.1, modelUsage: { m: { inputTokens: 50, outputTokens: 10 } },
  }]));
  const [ok] = mergeExecutions(aPath, bPath);
  assert.equal(ok.type, 'result');
  assert.ok(!Object.hasOwn(ok, 'result'));
  assert.equal(ok.is_error, false);
  assert.equal(ok.subtype, 'success');
  assert.ok(Math.abs(ok.total_cost_usd - 0.5) < 1e-9);
  assert.equal(ok.modelUsage.m.inputTokens, 150);
  assert.equal(ok.modelUsage.m.outputTokens, 30);

  const [missingB] = mergeExecutions(aPath, '');
  assert.equal(missingB.is_error, true);
  assert.ok(!Object.hasOwn(missingB, 'result'));
});

test('quoted decorators and C++ templates use the same escaping as prose', () => {
  const { summary } = sanitizeVerdict({ ...ready,
    summary: 'Use `@parametrize` and `std::vector<int>`, @alice. <!-- </details>',
  }, files, 'success', approve);
  const body = composeReviewBody({ ...ready, sha, summary });
  assert.ok(body.includes('`@ parametrize` and `std::vector&lt;int>`, @ alice. &lt;!-- &lt;/details>'));
});

test('multiline code spans do not exempt mentions or HTML', () => {
  const message = 'x `y\nz` @alice <!-- `w';
  const data = sanitizeVerdict({ ...ready, summary: message, findings: [{ ...finding, message }],
    previous_findings: [{ thread_id: 'T1', resolution: 'fixed', reason: message }],
  }, files, 'success', approve);
  for (const text of [data.summary, data.previous_findings[0].reason, inlineComments(data.findings)[0].body,
    composeReviewBody({ ...data, sha, inline: false })]) {
    assert.ok(text.includes('@ alice &lt;!--'));
    assert.ok(!text.includes('@alice') && !text.includes('<!-- `w'));
  }
});

test('escaped or mismatched backticks do not exempt mentions or HTML', () => {
  for (const message of ['\\`@alice </details>\\`', 'x ```@alice </details>` y', '`@alice </details>``']) {
    const data = sanitizeVerdict({ ...ready, summary: message, findings: [{ ...finding, message }] },
      files, 'success', approve);
    assert.ok(data.summary.includes('@ alice'));
    const inline = inlineComments(data.findings)[0].body;
    assert.ok(inline.includes('@ alice'));
    assert.ok(inline.includes('&lt;/details>'));
    const body = composeReviewBody({ ...data, sha, inline: false });
    assert.ok(!body.includes('</details>'));
    assert.ok(body.includes('&lt;/details>'));
  }
});

test('raw HTML stays inert in inline comments, review bodies and reply reasons', () => {
  const message = 'Quoted PR text:\n<div>`@alice`</div>\n<!-- hidden';
  const data = sanitizeVerdict({ ...ready, findings: [{ ...finding, message }],
    previous_findings: [{ thread_id: 'T1', resolution: 'fixed', reason: message }],
  }, files, 'success', approve);
  for (const text of [inlineComments(data.findings)[0].body, data.previous_findings[0].reason,
    composeReviewBody({ ...data, sha, inline: false })]) {
    assert.ok(text.includes('&lt;div>`@ alice`&lt;/div>\n&lt;!-- hidden'));
  }
});

test('composeReviewBody trims oversized finding lists to stay under MAX_BODY', () => {
  const big = Array.from({ length: 60 }, (_, i) => ({
    path: 'a.cpp', line: 11, severity: 'non_blocking', message: `M${i} ` + 'x'.repeat(1400),
  }));
  const body = composeReviewBody({
    owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha,
    verdict: 'ready_for_human_review', summary: cleanSummary, findings: big, inline: false,
  });
  assert.ok(body.length <= 60000);
  assert.match(body, /omitted due to GitHub body size limit/);
});

test('only new anchored blockers open threads; all other findings stay in the body', () => {
  const findings = [finding, { ...finding, removed: true },
    { ...finding, severity: 'non_blocking', message: 'Suggestion' },
    { ...finding, unanchored: true, message: 'No anchor' },
    { ...finding, body_only: true, message: 'Overflow' },
    { ...finding, discussion: 'https://example.org/thread', message: 'Still present' }];
  assert.deepEqual(inlineComments(findings).map(c => c.side), ['RIGHT', 'LEFT']);
  const body = composeReviewBody({ owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha,
    verdict: 'changes_requested', summary, findings, inline: true });
  assert.ok(!body.includes(finding.message));
  for (const f of findings.slice(2)) assert.ok(body.includes(f.message));
});

test('sanitizeVerdict validates GreenLight Stage A/B verdicts and fails closed on precheck or mismatch', () => {
  const stageALand = 'Looks clean.\nBOT_VERDICT: approve\nBOT_GREENLIGHT: LAND documentation';
  const glLand = { status: 'LAND', reason: 'clean', trivial_class: 'documentation', summary: 'Pure docs update.' };

  const ok = sanitizeVerdict({ ...ready, greenlight: glLand }, files, 'success', stageALand, { eligible: true });
  assert.equal(ok.status, 'succeeded');
  assert.deepEqual(ok.greenlight, { status: 'LAND', reason: 'clean', trivial_class: 'documentation', summary: 'Pure docs update.' });

  // Tolerates a blank line between BOT_VERDICT and BOT_GREENLIGHT.
  const blankSep = sanitizeVerdict({ ...ready, greenlight: glLand }, files, 'success',
    'Looks clean.\nBOT_VERDICT: approve\n\nBOT_GREENLIGHT: LAND documentation', { eligible: true });
  assert.equal(blankSep.status, 'succeeded');
  assert.equal(blankSep.greenlight.status, 'LAND');

  // Deterministic precheck failure forces NO_LAND even if model says LAND.
  const blockedPre = sanitizeVerdict({ ...ready, greenlight: glLand }, files, 'success', stageALand, {
    eligible: false, reason: 'sensitive_path',
  });
  assert.equal(blockedPre.status, 'succeeded');
  assert.equal(blockedPre.greenlight.status, 'NO_LAND');
  assert.equal(blockedPre.greenlight.reason, 'ineligible');
  for (const pre of [null, {}, { eligible: 'true' }, { eligible: false, reason: 'review_error' }]) {
    const result = sanitizeVerdict({ ...ready, greenlight: glLand }, files, 'success', stageALand, pre);
    assert.equal(result.verdict, ready.verdict);
    assert.equal(result.greenlight.status, 'NO_LAND');
    assert.equal(result.greenlight.reason, 'review_error');
  }

  // Stage A NO_LAND cannot be upgraded to LAND by Stage B.
  const stageANo = 'Needs human eyes.\nBOT_VERDICT: approve\nBOT_GREENLIGHT: NO_LAND not_trivial';
  const noUpgrade = sanitizeVerdict({ ...ready, greenlight: glLand }, files, 'success', stageANo, { eligible: true });
  assert.equal(noUpgrade.greenlight.status, 'NO_LAND');
  assert.equal(noUpgrade.greenlight.reason, 'not_trivial');

  // Stage B cannot invent LAND without matching Stage A BOT_GREENLIGHT: LAND <class>.
  const invented = sanitizeVerdict({ ...ready, greenlight: glLand }, files, 'success', approve, { eligible: true });
  assert.equal(invented.greenlight.status, 'NO_LAND');
  assert.equal(invented.greenlight.reason, 'review_error');

  // Blocking findings or needs_discussion force NO_LAND.
  const withBlocker = sanitizeVerdict({
    verdict: 'changes_requested', summary, findings: [finding], previous_findings: [], greenlight: glLand,
  }, files, 'success', 'Bad.\nBOT_VERDICT: request_changes\nBOT_GREENLIGHT: LAND documentation', { eligible: true });
  assert.equal(withBlocker.greenlight.status, 'NO_LAND');

  // Duplicate GL lines invalidate only the optional tier, not the normal review.
  for (const text of [`BOT_GREENLIGHT: LAND documentation\n${stageALand}`, `${stageALand}\nBOT_GREENLIGHT: LAND documentation`]) {
    const dup = sanitizeVerdict({ ...ready, greenlight: glLand }, files, 'success', text, { eligible: true });
    assert.equal(dup.status, 'succeeded');
    assert.equal(dup.greenlight.status, 'NO_LAND');
  }
});

test('inline blockers and folded suggestions include prefilled Report this finding links matching the issue form', () => {
  const form = fs.readFileSync(`${__dirname}/../ISSUE_TEMPLATE/bot-review-feedback.yml`, 'utf8');
  assert.match(form, /labels:\s*\["bot-review-feedback"\]/);
  for (const id of ['pr', 'commit', 'review_run', 'location', 'finding', 'feedback_type', 'details']) {
    assert.match(form, new RegExp(`\\bid: ${id}\\b`));
  }

  const jobUrl = 'https://github.com/intel/torch-xpu-ops/actions/runs/9001/job/1';
  const meta = { owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha, jobUrl };
  const blocker = { path: 'src/foo(bar).cpp', line: 11, severity: 'blocking', message: 'Use int64 (avoid overflow).' };
  const suggestion = { path: 'a.cpp', line: 10, severity: 'non_blocking', message: 'Prefer const ref.' };
  const unanchored = { path: 'a.cpp', unanchored: true, severity: 'blocking', message: 'Missing test. ' + 'x'.repeat(300) };

  const [inline] = inlineComments([blocker], meta);
  const inlineMatch = /\[Report this finding\]\((https:\/\/[^)\s]+)\)/.exec(inline.body);
  assert.ok(inlineMatch, inline.body);
  assert.ok(!inlineMatch[1].includes('(') && !inlineMatch[1].includes(')'));
  const inlineUrl = new URL(inlineMatch[1]);
  assert.equal(inlineUrl.pathname, '/intel/torch-xpu-ops/issues/new');
  assert.equal(inlineUrl.searchParams.get('template'), 'bot-review-feedback.yml');
  assert.equal(inlineUrl.searchParams.get('pr'), 'https://github.com/intel/torch-xpu-ops/pull/42');
  assert.equal(inlineUrl.searchParams.get('commit'), sha);
  assert.equal(inlineUrl.searchParams.get('review_run'), jobUrl);
  assert.equal(inlineUrl.searchParams.get('location'), 'src/foo(bar).cpp:11');
  assert.equal(inlineUrl.searchParams.get('finding'), blocker.message);

  const body = composeReviewBody({
    ...meta, verdict: 'changes_requested', summary, findings: [blocker, unanchored, suggestion], inline: true,
  });
  const bodyLinks = [...body.matchAll(/\[Report this finding\]\((https:\/\/[^)\s]+)\)/g)].map(m => new URL(m[1]));
  assert.equal(bodyLinks.length, 2);
  assert.equal(bodyLinks[0].searchParams.get('location'), 'a.cpp');
  assert.ok(bodyLinks[0].searchParams.get('finding').length <= 200);
  assert.equal(bodyLinks[1].searchParams.get('location'), 'a.cpp:10');
  assert.equal(bodyLinks[1].searchParams.get('finding'), 'Prefer const ref.');
  assert.equal(feedbackUrl({}, blocker), '');
});

test('composeReviewBody degrades feedback URLs before dropping findings and preserves all 30 fallback blockers', () => {
  const jobUrl = 'https://github.com/intel/torch-xpu-ops/actions/runs/9001/job/1';
  const meta = { owner: 'intel', repo: 'torch-xpu-ops', pull_number: 42, sha, jobUrl };
  const mkBlockers = n => Array.from({ length: n }, (_, i) => ({
    path: `src/ATen/native/xpu/Kernel${i}.cpp`,
    line: 10 + i,
    severity: 'blocking',
    message: `BLOCKER_${i}: ` + 'x'.repeat(1465),
  }));

  // 28 blockers: strips finding excerpt from feedback URLs (compact stage) while keeping all 28 per-finding links.
  const b28 = composeReviewBody({
    ...meta, verdict: 'changes_requested', summary, findings: mkBlockers(28), inline: false,
  });
  assert.ok(b28.length <= 60000, `length=${b28.length}`);
  assert.doesNotMatch(b28, /omitted due to GitHub body size limit/);
  for (let i = 0; i < 28; i++) assert.ok(b28.includes(`BLOCKER_${i}:`), `missing BLOCKER_${i}`);
  const compactLinks = [...b28.matchAll(/\[Report this finding\]\((https:\/\/[^)\s]+)\)/g)].map(m => new URL(m[1]));
  assert.equal(compactLinks.length, 28);
  assert.equal(compactLinks[0].searchParams.get('finding'), null);
  assert.equal(compactLinks[0].searchParams.get('location'), 'src/ATen/native/xpu/Kernel0.cpp:10');

  // 30 blockers (~1480 chars each, 422 fallback inline=false): drops per-finding links (keeps footer link), 0 blockers lost.
  const b30 = composeReviewBody({
    ...meta, verdict: 'changes_requested', summary, findings: mkBlockers(30), inline: false,
  });
  assert.ok(b30.length <= 60000, `length=${b30.length}`);
  assert.doesNotMatch(b30, /omitted due to GitHub body size limit/);
  for (let i = 0; i < 30; i++) assert.ok(b30.includes(`BLOCKER_${i}:`), `missing BLOCKER_${i}`);
  assert.doesNotMatch(b30, /\[Report this finding\]/);
  assert.match(b30, /\[Report feedback\]\(https:\/\/github\.com\/intel\/torch-xpu-ops\/issues\/new\?[^)\s]+\)/);

  // Mixed blockers + folded suggestions: drops folded links and suggestions before any blocker.
  const mixed = [
    ...mkBlockers(30),
    ...Array.from({ length: 15 }, (_, i) => ({
      path: 'a.cpp', line: 100 + i, severity: 'non_blocking', message: `SUGGESTION_${i}: ` + 'y'.repeat(1200),
    })),
  ];
  const bMixed = composeReviewBody({
    ...meta, verdict: 'changes_requested', summary, findings: mixed, inline: false,
  });
  assert.ok(bMixed.length <= 60000, `length=${bMixed.length}`);
  for (let i = 0; i < 30; i++) assert.ok(bMixed.includes(`BLOCKER_${i}:`), `missing mixed BLOCKER_${i}`);

  // Extreme overflow (45 blockers): drops all feedback links first and links to jobUrl when truncating blockers.
  const b45 = composeReviewBody({
    ...meta, verdict: 'changes_requested', summary, findings: mkBlockers(45), inline: false,
  });
  assert.ok(b45.length <= 60000, `length=${b45.length}`);
  assert.doesNotMatch(b45, /\[Report this finding\]/);
  assert.doesNotMatch(b45, /\[Report feedback\]/);
  assert.match(b45, /omitted due to GitHub body size limit \(see the \[`review` job\]\(https:\/\/github\.com\/intel\/torch-xpu-ops\/actions\/runs\/9001\/job\/1\) for full output\)\./);
});
