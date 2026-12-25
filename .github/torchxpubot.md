# torchxpubot design

torchxpubot is the GitHub bot of this repo. Driven by `@torchxpubot <command>`
comments, it can review, approve, merge, and revert PRs as well as fix issues.
This document describes how it works. For a quick usage guide, see
[CONTRIBUTING.md](../CONTRIBUTING.md) or comment `@torchxpubot help` on a PR.

## Manage PR

The design follows pytorchbot wherever the two repos have the same needs; PRs
targeting `main` must not be merged with the GitHub merge button; only the bot
lands PRs.

- `merge`: for a regular PR, the bot squashes it into one commit on top of its
  base branch and pushes that commit. For a ghstack PR, it cherry-picks all open
  PRs from the bottom of the stack up to and including the PR onto `main`
  bottom-up and pushes them in one push.
- `revert`: for a regular PR, the bot reverts its landed commit on the branch it
  landed on and pushes the revert. For a ghstack PR, it reverts the PR and every
  landed PR stacked above it (top-down) and pushes all reverts in one push.
- `rebase`: for a regular PR, the bot rebases its branch onto the latest `main`
  and force-pushes it. For a ghstack PR, it rebases the PR and any open PRs
  below it onto `main`, dropping already-landed ones, and resubmits them with
  `ghstack`; PRs above it are untouched and must be resubmitted by their author.
- `cherry-pick`: the bot cherry-picks the PR's landed commit onto a new
  `cherry-pick-<N>-by-<actor>` branch cut from the target release branch and
  opens a regular PR against it. A ghstack PR is handled the same way: only its
  own commit is picked, so any dependent PRs below it must be cherry-picked
  first.
- `lint`: for a regular PR, the bot runs `lintrunner -a` and pushes the fixes
  as a `[torchxpubot] Fix lint` commit on top of the PR branch. For a ghstack
  PR, it amends the PR and each open PR below it with its own lint fixes (so
  each PR is lint-clean on its own) and resubmits them with `ghstack`; PRs above
  it are untouched and must be resubmitted by their author.

### ghstack model

[ghstack](https://github.com/ezyang/ghstack) creates three branches per PR:

- `gh/<user>/<N>/orig`: the author's commit, with all the commits below it in
  the stack as ancestors.
- `gh/<user>/<N>/head`, `gh/<user>/<N>/base`: synthetic branches that GitHub
  diffs to show the PR. A ghstack PR targets `base`, never `main`.

CI triggers on ghstack PRs targeting `gh/*/*/base` and builds them against
PyTorch `main`. Because a PR's `head` contains all commits below it in the
stack, CI tests the PR together with its base stack, which is the exact set of
commits that `merge` lands.

### Why ghstack PRs land by cherry-pick

Regular PRs are squashed. Squash-merging a ghstack stack PR by PR, however,
conflicts whenever two PRs modify the same lines:

```
main:  x = 0
A:     x = 1        commit a
B:     x = 2        commit b, child of a
```

After A is squashed onto `main` as a new commit `A'`, `a` is not an ancestor of
`main`. Squashing B then performs a three-way merge (base `x = 0`, ours
`x = 1`, theirs `x = 2`) and conflicts. A stack can also end up half-merged if
a later PR fails.

Cherry-picking `b` onto `A'` applies only `b`'s own diff (`1 -> 2`), so it
applies cleanly. The whole stack is then pushed together in a single push so it
lands atomically.

### Merge checks

1. The PR is open.
2. Regular PR: the PR head has not changed since the command was posted
   (verified via the PR timeline).
3. ghstack PR: the stack is determined from the commits on the PR's `orig`
   branch not yet on `main`, each resolving exactly one PR with the target PR
   at the top. Already-landed PRs are skipped, and a PR closed without landing
   fails the merge. Each remaining PR must be a ghstack PR whose `head` and
   `orig` trees match and whose `base` matches the `head` of the PR below it.
4. Every PR to land has no unresolved change requests and at least **2** human
   approvals from reviewers with write access or above, counting each reviewer's
   latest non-comment review. With `-f` (for urgent cases), **1** approval
   suffices when both the user invoking `merge -f` and an approver are in
   `force_merge_allowlist` (`.github/merge_rules.yaml`), though unresolved
   change requests still block.
5. All checks and statuses on the head of every PR to land must have completed
   and passed (`bot-review` is ignored); with `-f`, only `preci-lint-check` and
   `pr-sanity-checks` are required. If any required check is still running, the
   merge fails immediately instead of waiting.
6. No conflicts with the target branch. The bot does not rely on GitHub's
   mergeable state; any conflict fails the squash or cherry-pick at landing. For
   a ghstack PR, a dedicated mergeability check also runs on every push to
   surface conflicts early.
7. Right before landing, the PR head (and, for a ghstack PR, the stack read from
   `orig`) is re-verified against what was validated above.

### Landing commit

Each landed PR becomes one commit. For a regular PR, the author is the PR
author; for a ghstack PR, the author is kept from its `orig` commit. The commit
message is:

```
<title> (#<N>)

<PR body without the ghstack stack list and cc lines>

Pull Request resolved: https://github.com/intel/torch-xpu-ops/pull/<N>
Approved by: https://github.com/<login>, ...
ghstack dependencies: #<M>, ...

Co-authored-by: ...
```

The `Pull Request resolved:` trailer is how `revert` and `cherry-pick` find the
commit later.

### Concurrent merges

For both regular and ghstack PRs, the commits are pushed to the target branch
with a plain (fast-forward) push. If the branch moved, the push is
`[rejected]`; the bot refetches, replays the squash or cherry-picks on the new
tip, and retries up to 3 times. `[remote rejected]` errors (e.g., branch
protection rules or missing permissions) are not retried.

### Landed PR state

For each landed PR, the bot comments with the landed commit, adds the `Merged`
label (or `MergedX<n>` when re-landed after a revert), and closes the PR. If
any of these steps fail, the bot reports that the commits have already landed
and asks for the PR state and labels to be fixed manually so nobody reruns
`merge`.

On GitHub, a landed PR is therefore **Closed** with a `Merged` label rather
than **Merged**. PRs merged before this design remain in the **Merged** state,
so the bot treats both as landed. A ghstack PR merged with the merge button
only lands on its `gh/*/*/base` branch, so it does not count as landed. Tools
that count merged PRs by state must also count **Closed** PRs with a `Merged`
label.

### Known limitations

- If two stacks that share PRs are merged at the same time, the retry of the
  second can cherry-pick a commit the first already landed. The cherry-pick
  is empty and fails with a "does not apply cleanly" error; nothing wrong
  lands, and rerunning `merge` succeeds.

## PR review

Bot review determines when to request human review. It does not replace
human approvals or the [merge checks](#merge-checks). CI failures do not
block human review. Draft PRs wait until the author marks them ready.

```mermaid
flowchart TD
    PR[Open PR] --> Access{Internal contributor?}
    Access -->|Yes| Auto[Automatic trigger]
    Access -->|No| Manual["Request triage reviewers & wait for manual trigger"]
    Auto --> Review["in progress: review head commit"]
    Manual --> Review
    Review -->|Blocking findings| Wait["in progress: wait for author"]
    Wait -->|Push or explicit review request| Review
    PR -->|Skip bot review| Ready[ready for review]
    Review -->|Current head passes| Ready
    Review -->|Author disputes bot findings| Ready
    Ready --> Human[Human review]
    Human -->|Maintainer requests changes| Wait
    Human -->|Approved| Merge[Merge checks]
```

### Trigger review

- **Automatic:** [`bot_review_label.yml`](workflows/bot_review_label.yml)
  adds `in progress` for internal contributors.
  It identifies them by repository role (`triage`, `write`, `maintain`, or
  `admin`), not organization membership.
- **External PR triage:** For non-draft PRs from external contributors
  (excluding bots), [`bot_review_label.yml`](workflows/bot_review_label.yml)
  requests review from the maintainers listed in
  `external_pr_triage_reviewers` ([`merge_rules.yaml`](merge_rules.yaml)) on
  `opened` or `ready_for_review` so they can triage and trigger review.
- **Manual:** Users with `triage` access or higher (and the PR author while the
  PR is `in progress`) can comment `@torchxpubot review`. Anyone with permission
  to label the PR can also add `in progress`.
- **Re-review:** Each push while `in progress` triggers a new review.
  [`bot_review_demote.yml`](workflows/bot_review_demote.yml) captures human
  change requests (ignoring `torchxpubot`'s own review). If a maintainer's
  request is still outstanding, the label workflow restores `in progress` and
  waits for the next push or explicit command.

[`bot.yml`](workflows/bot.yml) runs the [PR review skill](../.claude/skills/pr-review/SKILL.md)
in two stages, posts inline blocking comments via
[`bot_post_review.js`](scripts/bot_post_review.js), and records `bot-review` on
the reviewed commit.
[`bot_review_promote.py`](scripts/bot_review_promote.py)
verifies the current head, status ID, and absence of standing bot or newer human
change requests before promoting.

### Skip review

For urgent PRs, users with `write`, `maintain`, or `admin` access can comment
`@torchxpubot review --skip` or add `no automated review`.
[`bot_review_skip.js`](scripts/bot_review_skip.js) verifies the actor's
permission, dismisses standing bot change requests, resolves bot-started
threads, and moves non-draft PRs to `ready for review`.

### Addressing blocking findings

If the bot reports blocking findings on an `in progress` PR, fix them and push
or reply on the inline thread explaining why a finding does not apply and
comment `@torchxpubot review` to re-evaluate without pushing. Threads with
non-author replies require a maintainer to resolve them before promotion.

## Issue triage and fix

### Issue routing

The bot listens for comments in `intel/torch-xpu-ops`. Both repositories
use the same fix pipeline, but the trigger goes on a different issue.

```mermaid
flowchart TD
    Source{Issue repository?} -->|torch-xpu-ops| Local[Comment on the issue]
    Source -->|pytorch/pytorch| Upstream{In the CI DISABLED queue?}
    Upstream -->|Yes| Queue["Automatic trigger from CI report #5490"]
    Upstream -->|No| Manual[Manual trigger]
    Queue --> Tracker["Tracking issue #5272"]
    Manual --> Tracker
    Local -->|triage| Labels[Classify and label only]
    Local -->|fix| Fix[Fix pipeline]
    Tracker -->|fix| Fix
```

**torch-xpu-ops:** Comment `@torchxpubot triage` to classify the issue without
running the reproducer, or `@torchxpubot fix` to investigate it on an XPU.

**PyTorch:** The [CI DISABLED queue](workflows/ci_disabled_queue.yml) posts
fix requests on [#5272](https://github.com/intel/torch-xpu-ops/issues/5272).
For a manual run, comment on the same issue.
Only the upstream issues listed in that comment enter the batch. For example:

```text
@torchxpubot fix
`pytorch/pytorch#197334`
```

### Fix pipeline

`fix` and `triage` share the same [text-only classification](../.claude/skills/issue-handler/references/triage.md).
For each actionable failure, [`issue-handler`](../.claude/skills/issue-handler/SKILL.md)
tries to reproduce it and identifies which repository needs the fix.

```mermaid
flowchart TD
    T[Triage] --> R{Reproduced on nightly?}
    R -->|No| Report[Report outcome on the issue]
    R -->|Yes| Cause[Identify root cause and target repository]
    Cause --> Patch[Implement candidate fix]
    Patch --> Verify{Passes on the modified build?}
    Verify -->|No, retries remain| Cause
    Verify -->|Cannot verify or attempts exhausted| Human[NEEDS_HUMAN]
    Human --> Report
    Verify -->|Yes| Candidate[Review and export verified candidate]
    Candidate --> Report
```

### Batch handling

The bot prepares the nightly environment once per batch, processes failures
sequentially, and uses separate local branches for independent fixes. If one
failure needs human help, the bot records the outcome and continues.

### Independent fix review

Verification checks whether the reproducer passes. With `--review true`,
[`bot_fix_review.py`](scripts/bot_fix_review.py) asks a second model whether
the patch addresses the root cause and the evidence supports the fix.

```mermaid
flowchart TD
    Candidate[Verified candidate] --> Enabled{Review enabled?}
    Enabled -->|No| Export[Export verified patch]
    Enabled -->|Yes| Review[Independent review]
    Review -->|Approved| Export
    Review -->|Need evidence| Check[Run missing checks]
    Review -->|Wrong root cause| Diagnose[Revisit root cause]
    Diagnose --> Revise[Revise and verify]
    Review -->|Changes requested| Revise
    Check -->|Checks pass| Review
    Check -->|Checks fail| Revise
    Revise -->|Verified| Review
    Review -->|Cannot decide or rounds exhausted| Human[NEEDS_HUMAN]
```

`FIX_REVIEW_MODEL` must differ from the fixer model. `FIX_REVIEW_MAX_ROUNDS`
limits each fix to 1, 2, or 3 review rounds (default: 3). When review is
enabled, [patch export](scripts/bot_export_fix_patch.py) checks that approval
matches the exact commits and verification attempt. An amended commit needs
fresh verification and review.

### Results and artifacts

The bot never pushes fix branches or opens PRs. The issue comment links to
the workflow run. Artifact names use the triggering issue number `<N>`
(5272 for upstream batches).

| Artifact | Contents |
|---|---|
| `fix-issue-<N>-patch` | Patch series, with unverified candidates under `unverified/`. |
| `fix-issue-<N>-result` | Target repository, base commit, verification results, and batch summary when applicable. |
| `fix-issue-<N>-transcript` | Redacted agent session for diagnosing failures. |
| `fix-issue-<N>-review` | Independent review decisions and outstanding findings, when enabled. |

### Human feedback

Record a [human verdict](https://github.com/intel/torch-xpu-ops/wiki/torchxpubot-User-Guide#how-to-post-a-review-verdict)
on the issue separately from the automated result. For batches, review each
sub-item. If the fix is sound, a human submits the PR. If the agent made a
mistake, trace it to the first incorrect stage, update that stage's instructions
with a reusable rule, and rerun a similar case after the change lands.

### Known limitations

- A failure may still occur on hardware or software not covered by the runner.
- All sub-items and review rounds share the fix job's 300-minute limit.
- Passing tests and independent review cannot replace human judgment about
  the root cause and the scope of the change.

### Fix options

Owners and members can comment `@torchxpubot fix` on an open issue.
Use the defaults or combine any of these options:

| Option | Accepted values | Default | Effect |
|---|---|---|---|
| `--on <platform>` | `bmg`, `pvc` | `bmg` | Selects the XPU runner for reproduction and verification. |
| `--with omix <version>` | `latest` or `X.Y.Z` | `latest` | Selects an `intel/omix` image published for the chosen platform. |
| `--review <boolean>` | `true`, `false` | Repository variable `FIX_REVIEW_ENABLED` (`false` if unset) | Enables or skips independent review of the patch by a second model. It does not disable test verification. |

For example, to run on PVC with a pinned OMIX version and independent review:

```text
@torchxpubot fix --on pvc --with omix 0.4.0 --review true
```
