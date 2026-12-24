# Contributing

## License

Torch XPU Operators project is licensed under the terms in [LICENSE](./LICENSE). By contributing to the project, you agree to the license and copyright terms therein and release your contribution under these terms.

## Contributing to Torch XPU Operators project

Thank you for your interest in contributing to this project. Before you begin writing code, it is important that you share your intention to contribute with the team, based on the type of contribution:

1. You want to propose a new feature and implement it.
    - Post about your intended feature in a [GitHub issue](https://github.com/intel/torch-xpu-ops/issues), and we shall discuss the design and implementation. Once we agree that the plan looks good, go ahead and implement it.
2. You want to implement a feature or bug-fix for an outstanding issue.
    - Search for your issue in the [GitHub issue list](https://github.com/intel/torch-xpu-ops/issues).
    - Pick an issue and comment that you'd like to work on the feature or bug-fix.
    - If you need more context on a particular issue, ask and we shall provide.

Once you implement and test your feature or bug-fix, submit a Pull Request to https://github.com/intel/torch-xpu-ops.

## Working with torchxpubot

### Bot commands

Comment `@torchxpubot help` on a PR or issue for the full list.

| Command | What it does |
|---------|--------------|
| `@torchxpubot merge` | Lands the PR on its base branch once it is approved and CI passed, then closes it with the `Merged` label. |
| `@torchxpubot merge -f` | Same, without waiting for CI. |
| `@torchxpubot revert -m "<reason>"` | Reverts the landed PR on the branch it landed on and reopens it. |
| `@torchxpubot rebase` | Rebases the PR onto the latest `main`. |
| `@torchxpubot lint` | Fixes lint errors and pushes the fixes. |
| `@torchxpubot cherry-pick --onto release/x.xx -c <class>` | Opens a PR that cherry-picks the landed PR onto a release branch. |
| `@torchxpubot review` | Runs the bot review on the latest commit; see [Bot review before human review](#bot-review-before-human-review). |
| `@torchxpubot dispute <reason>` | PR author: the bot review's blocking findings stop blocking `ready for review`; reviewers judge the reason. |
| `@torchxpubot rerun` | Reruns the full CI. Add `failed` to rerun only failed jobs, or `-b <branch_or_commit>` to run against a PyTorch ref. |
| `@torchxpubot ut-check` | Analyzes UT results: new failures, relevance, and coverage. |
| `@torchxpubot fix` | On an issue: reproduces it on an XPU host and attempts a fix. |
| `@torchxpubot triage` | On an issue: classifies it, detects a reproducer, and applies agent labels. |
| `@torchxpubot label` | On an issue: applies its labels, type, and priority. Add `--dry-run` to only report them. |

### Bot command permissions

| Command | Who |
|---------|-----|
| `help` | Anyone |
| `merge -f`, `fix` | OWNER, MEMBER |
| `dispute` | PR author, OWNER, MEMBER, COLLABORATOR |
| Everything else | OWNER, MEMBER, COLLABORATOR |

### Bot review before human review

Draft PRs wait until you mark them ready. For a non-draft PR, check the review labels:

| Current review label | What happens next |
| --- | --- |
| None, author has triage access or higher | Opening or reopening the PR, pushing a commit, or marking a draft ready starts bot review and adds `in progress`. |
| None, author has less than triage access | A maintainer starts review by adding `in progress` or commenting `@torchxpubot review`. |
| `in progress` | The bot reviews the latest commit on each push, when the PR is reopened, or when a draft is marked ready. |
| `ready for review` | Human review can begin. Pushes do not restart bot review, even if `in progress` is also present. |
| `no automated review` | The bot skips review and moves the PR to `ready for review`. |

**Human review.** When the bot finds no blocking issues, it replaces `in progress` with `ready for review`. Add `Reviewers: @alice @bob` to the PR description to request reviewers at that point. The bot keeps existing requests without resending them, so reviewers should check the label before starting.

**Re-review.** If a maintainer requests changes, the bot restores `in progress` and waits for your next push or `@torchxpubot review` comment. To restart review yourself, remove `ready for review`, then add `in progress`. If `in progress` is already present, push or use the command instead. The bot rejects duplicate commands while a review is queued or running.

**Urgent PRs.** Comment `@torchxpubot review --skip` or add `no automated review` to go straight to human review.

CI failures do not prevent `ready for review`; reviewers still check CI. Bot review is not a merge requirement or a substitute for the two required maintainer approvals.

## Developing Torch XPU Operators project on XPU

To develop on your machine, you need to build this project as a submodule of PyTorch, after installing Intel GPU Driver and oneAPI Base Toolkit Packages.
Here are some tips:

```bash
# Setup PyTorch source project. torch-xpu-ops is included by default.
python setup.py install
```
