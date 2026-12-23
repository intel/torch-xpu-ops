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
3. ghstack PR: the stack is read from the `Stack from ghstack` list in the PR
   description, from the PR down to the bottom. Already-landed PRs are skipped,
   and a PR closed without landing fails the merge. Each remaining PR must be a
   ghstack PR whose `head` and `orig` trees match and whose `base` matches the
   `head` of the PR below it.
4. Every PR to land has at least **2** approvals, counting each reviewer's latest
   non-comment review.
5. Unless `-f` is passed, all checks and statuses on the PR head must have
   completed and passed (`bot-review` is ignored). For a ghstack PR, this checks
   the head of the PR where the command was posted, which includes the entire
   stack below it. If any check is still running, the merge fails immediately
   instead of waiting.
6. No conflicts with the target branch. For a regular PR, GitHub must report it
   as mergeable. For a ghstack PR, GitHub's mergeable state only covers its
   `gh/*/*/base` branch, so a mergeability check runs as a PR check on every
   push instead: it waits until `orig` is in sync with `head`, then
   cherry-picks the PR and the open PRs below it onto `main` without pushing.
   It is enforced by check 5. Since `main` may have moved after it ran, a
   conflict can still surface when the commits are cherry-picked at landing.
7. Right before landing, the PR head is re-verified against the one validated
   above. For a ghstack PR, the stack read from `orig` must also match the stack
   from the PR description.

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
so the bot treats both as landed. Tools that count merged PRs by state must
also count Closed PRs with a `Merged` label.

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
    Access -->|No| Manual[Wait for manual trigger]
    Auto --> Review["in progress: bot reviews the head commit"]
    Manual --> Review
    Review -->|Blocking findings| Wait["in progress: wait for author"]
    Wait -->|Push or explicit review request| Review
    Review -->|Current head passes| Ready["ready for review: request human reviewers"]
    Review -->|Author disputes bot findings| Ready
    Ready -->|Maintainer requests changes| Wait
```

### Trigger review

- **Automatic:** `bot_review_label.yml` adds `in progress` for internal contributors.
  It identifies them by repository role (`triage`, `write`, `maintain`, or
  `admin`), not organization membership.
- **Manual:** An owner, member, or collaborator can comment `@torchxpubot review`.
  Anyone with permission to label the PR can also add `in progress`.
- **Re-review:** Each push while `in progress` triggers a new review. A maintainer
  requesting changes restores `in progress` but does not rerun review until
  the next push or explicit command.

`bot.yml` records `bot-review` on the reviewed commit. `bot_review_promote.py`
checks the current head so a pass on an older commit cannot promote a newer one.

### Skip review

For urgent PRs, an owner, member, or collaborator can comment
`@torchxpubot review --skip`. This adds `no automated review`. Applying the
label directly has the same effect: the PR goes straight to `ready for review`.

### Dispute blocking findings

If the bot reports blocking findings on the current head of an `in progress`
PR, the author can comment `@torchxpubot dispute <reason>` and explain why
the findings do not apply. The bot marks that commit's `bot-review` status
as successful and flags the dispute for human reviewers to judge. Unlike
`--skip`, a dispute does not opt the PR out of future reviews.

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

**PyTorch:** For a manual run, comment on [#5272](https://github.com/intel/torch-xpu-ops/issues/5272).
Only the upstream issues listed in that comment enter the batch. For example:

```text
@torchxpubot fix
`pytorch/pytorch#197334`
```

### Fix pipeline

`fix` starts with the same text-only classification as `triage`. For each
actionable failure, `issue-handler` reproduces it on the selected runner
and determines where the fix belongs, regardless of where it was reported.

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
    Verify -->|Yes| Export[Export patch and verification results]
    Export --> Report
```

### Batch handling

The bot prepares the nightly environment once per batch, processes failures
sequentially, and uses separate local branches for independent fixes. If one
failure needs human help, the bot records the outcome and continues.

### Results and artifacts

`bot.yml` publishes workflow artifacts, not remote branches or PRs. Results
identify the target repository and base commit. Unverified patches stay under
`unverified/`. A human checks the root cause, diff, and verification evidence
before submitting a PR.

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
