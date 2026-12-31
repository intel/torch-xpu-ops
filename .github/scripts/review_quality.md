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
