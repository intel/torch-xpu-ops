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
