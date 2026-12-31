<!-- Copyright 2026 Intel Corporation. Licensed under the Apache License, Version 2.0 -->

# Review quality

Use **Report feedback** on a review for missed blockers or incorrect GL decisions.
The issue form requires the PR and reviewed commit, not an existing finding.

Each saved inference produces a best-effort `review-decision-RUN-ATTEMPT` artifact
(90 days, subject to repository limits), not evidence of publication or authorization.
Download into separate directories and run from `.github/scripts`:

```sh
node bot_review_history.js artifacts/*/decision.json > history.json
```

Policy is the workflow checkout SHA. Cost (USD) and latency (ms) sum both model
stages, excluding queue time; incomplete measurements and failed verdicts are null.
Keep the latest attempt per PR, revision, policy and run. Separate runs are distinct.
Optional `gl` has `status` (LAND/NO_LAND), optional `mode`, `reason` and `trivial_class`.

## Freeze an archive

`node bot_review_sample.js archive.json 10 > sample.json` takes up to ten PRs per
group in PR number order. Use a trusted, single-repository export of timestamped
webhook snapshots, with both commits locally available. Each array entry needs:

```json
{"pr":42,"group":"revised","firstHuman":"2026-01-02T00:00:00Z",
 "finalRevision":"cccccccccccccccccccccccccccccccccccccccc",
 "snapshots":[{"base":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
 "revision":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
 "captured":"2026-01-01T00:00:00Z","title":"Original title","body":"Original body"}],
 "evidence":[]}
```

Use the historical merge base, not today's branch tip. Set `firstHuman` to the
earliest human review, inline or discussion feedback. Use UTC seconds; omit PRs
without reliable provenance. Evidence entries need `revision`, `created`, `updated`,
`text`; later edits are discarded. Never backfill from current PR text. Assign
`reverted` for verified reverts, otherwise `revised` for post-review fixes (include
final head), otherwise `merged`. Inspect group sizes and pins before replay. Only
text patches are supported. Keep the manifest and its digest for both policies.

## Read-only replay

Node 22+, `AWS_REGION` and an inference-only `AWS_BEARER_TOKEN_BEDROCK` are
required. `--invoke` sends the sample to Bedrock and incurs charges. No GitHub
token, checkout, tools or live context. This is a controlled two-stage prompt
comparison, not the interactive production agent. Use reviewed, self-contained
policy text (e.g. two versions of the review checklist). Pin a versioned Converse
model in `model.json`: `{"model":"MODEL_ID","usdPerMillion":{"input":1,"output":5}}`.
Replace illustrative flat rates with actual USD prices or omit `usdPerMillion`
for unknown cost. Retain the config, policies and evaluator commit alongside results.

```sh
node bot_review_replay.js sample.json model.json old.md --invoke > old.json
node bot_review_replay.js sample.json model.json new.md --invoke > new.json
```

Transport failures abort the run. Invalid verdicts remain null. GL observations
are experimental model output only, never a merge authorization.

## Compare and adjudicate

```sh
node bot_review_compare.js sample.json old.json new.json > preliminary.json
node bot_review_compare.js sample.json old.json new.json judgments.json > report.json
```

Inspect the audit and both raw finding lists against the frozen code and held-out
human evidence. Review agreements too. Record one judgment per PR/revision; use
actual policy hashes as score keys. Example `judgments.json`:

```json
[{"pr":42,"revision":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  "note":"Reproduced overflow on original head; later patch widens index.",
  "blockers":1,"humanGL":"NO_LAND","expectedGL":"NO_LAND",
  "scores":{"OLD_HASH":{"missed":1,"falsePositives":0},
            "NEW_HASH":{"missed":0,"falsePositives":0}}}]
```

Count distinct confirmed blockers missed and incorrect findings of any severity.
Omit unknown scores, not zero. `humanGL` is observed opinion; only independently
adjudicated `expectedGL` determines false LAND. Reverts alone do not imply error.
Quality uses paired valid verdicts; costs and latency include all measured attempts
after retry deduplication. `n` counts known observations, `missing` the rest, and
`mean` is per observed PR (null if none). Divide missed totals by scored blockers
and false positives by scored findings for finding-level rates. GL coverage is
observed GL / paired, LAND rate is among observed GL, and reverts are among LAND
by class (unknown if absent). Stratified sample rates are not population estimates.
