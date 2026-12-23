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

Bot review determines when to request human review, not whether a PR can
land. CI failures do not block human review, and a passing bot review does
not count towards the two approvals required by the [merge checks](#merge-checks).

### Review lifecycle

`bot_review_label.yml` tracks the review stage with PR labels. Draft PRs
wait until the author marks them ready. For a non-draft PR without a review
label, the author's repository access determines how review starts:

- With triage access or higher, opening or reopening the PR, pushing a commit,
  or marking the PR ready adds `in progress` automatically.
- Otherwise, a maintainer adds `in progress` or comments `@torchxpubot review`.

While the PR is `in progress`, each push triggers another review. Once the
bot replaces `in progress` with `ready for review`, pushes no longer restart
bot review. This lets the author and human reviewers iterate without waiting
for the bot on every revision.

If a maintainer requests changes, `bot_review_demote.yml` records the PR
number. A separate job in `bot_review_label.yml` checks that the request
is still outstanding before restoring `in progress`. Splitting the two steps
lets the bot update labels even for fork PRs, where the review event has no
access to repository secrets. The bot waits for the next push or explicit
review command rather than reviewing the unchanged commit again.

### Promotion to human review

Automatic and manual reviews run the same `review` job in `bot.yml`. The
`pr-review` skill examines the diff and reports findings. For a PR in the
review process, the job records the result as a `bot-review` commit status.

The labels belong to the PR, but the result belongs to the commit. If the
author pushes commit B while the bot is reviewing A, a pass on A must not
move B to human review. `bot_review_promote.py` therefore checks for a
successful `bot-review` status on the current head before changing labels.
It also requests reviewers named in the PR description's `Reviewers:` line
and re-requests reviewers with outstanding change requests.

Blocking findings keep the PR `in progress`. The author can dispute them
with `@torchxpubot dispute <reason>`. This records a successful status but
flags the dispute for human reviewers to decide. A separate opt-out,
`no automated review` or `@torchxpubot review --skip`, sends the PR directly
to human review without requiring a bot verdict.

## Issue triage and fix

`triage` and `fix` share the triage instructions in
`.claude/skills/issue-handler/references/triage.md`. Triage classifies the
issue as a single bug, a batch of failures, or a non-bug and checks the
report for a reproducer. The standalone `triage` command reports the result
and applies labels without running the reproducer. `fix` uses the same
classification to decide how to investigate the issue on an XPU runner.

### Fix triggers

For a torch-xpu-ops issue, the command goes on the issue itself. Since
`bot.yml` listens for comments in this repository, fixes for upstream
PyTorch issues go through [#5272](https://github.com/intel/torch-xpu-ops/issues/5272).
Each triggering comment identifies the upstream issues for one batch.
The bot reads the references from that comment, not the entire history of
#5272, so a new batch does not rerun previous ones. The CI DISABLED queue
uses the same entry point as a manual trigger.

### Fix pipeline

The `fix` job selects the XPU runner and OMIX image. The `issue-handler`
skill then coordinates the investigation. For a single bug:

1. **Reproduce.** Run the reproducer against a nightly PyTorch build. If
   the failure does not reproduce, report that result rather than changing
   the code. The result describes the selected environment, not every XPU
   platform.
2. **Find the root cause.** Identify the defect and the repository that owns
   the fix. A failure reported in PyTorch may require a change in
   torch-xpu-ops rather than PyTorch itself.
3. **Implement and verify.** Make the change and rerun the reproducer against
   a build from the modified source. If verification fails, the bot can
   revisit the root cause with the new evidence. If it exhausts its attempts
   or cannot verify the change, it reports `NEEDS_HUMAN`.

### Batch issues

For a batch, the bot prepares the nightly environment once and processes
sub-items sequentially. Independent fixes use separate local branches so
one change does not affect reproduction of the next failure. The bot records
each outcome separately and can continue when one sub-item needs human help.

A passing reproducer has different implications depending on the batch.
For a reported failure, the bot records `ALREADY_FIXED`. For a skipped test,
it records `STALE_SKIP`: the test now passes, but the skip still needs to be
reviewed for removal.

### Patch delivery

The bot updates a session comment on the issue as the investigation proceeds.
The branches exist only on the runner. To preserve the work after the job
ends, `bot.yml` exports patches and structured results as workflow artifacts.
The results identify the target repository and base commit for each patch.
Patches that did not pass verification are kept separately under `unverified/`.

The bot does not push the branches or open PRs. A human reviews the root
cause, diff, and verification evidence before deciding whether to submit a
patch. Passing the reproducer alone does not establish that a change fixes
the underlying defect.
