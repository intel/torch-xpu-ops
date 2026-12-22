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

### Bot review before human review

Draft PRs wait until you mark them ready. For a non-draft PR, check the review labels:

| Current review label | What happens next |
| --- | --- |
| None, author has triage access or higher | Opening or reopening the PR, pushing a commit, or marking a draft ready starts bot review and adds `in progress`. |
| None, author has less than triage access | A maintainer starts review by adding `in progress` or commenting `@torchxpubot review`. |
| `in progress` | The bot reviews the latest commit on each push, when the PR is reopened, or when a draft is marked ready. Blocking issues submit a `REQUEST_CHANGES` review with inline findings. |
| `ready for review` | Human review can begin. Pushes do not restart bot review, even if `in progress` is also present. |
| `no automated review` | The bot withdraws its change requests and resolves its own threads before moving a non-draft PR to `ready for review`. Future pushes skip automated review. |

Only blocking findings start inline threads. Suggestions appear in a collapsed section of the review. A blocking finding without a valid line stays blocking in the review body.

**Human review.** When the bot finds no blocking issues, it posts a `COMMENT` review (not an approval), dismisses its earlier change requests, and replaces `in progress` with `ready for review`. Add `Reviewers: @alice @bob` to the PR description to request reviewers at that point. The bot keeps existing requests without resending them, so reviewers should check the label before starting.

**Re-review.** Push a fix, or explain your reasoning in the thread and comment `@torchxpubot review` on the PR. Authors can retry while `in progress`; users with triage access or higher can also restart a ready PR. The bot keeps unresolved findings open and preserves discussion history. If a maintainer requests changes, the bot restores `in progress` and waits for a push or review command.

**Urgent PRs.** With write access or higher, comment `@torchxpubot review --skip` or add `no automated review`. This resolves all automated bot threads, including those with replies, without deleting comments. Human-created threads and human change requests remain unchanged. If cleanup fails, repeat the command. To resume automated review, remove the opt-out label and request review again.

CI failures do not prevent `ready for review`; reviewers still check CI. A clean bot review is not an approval; merging still needs two maintainer approvals.


## Developing Torch XPU Operators project on XPU


To develop on your machine, you need to build this project as a submodule of PyTorch, after installing Intel GPU Driver and oneAPI Base Toolkit Packages.
Here are some tips:

```bash
# Setup PyTorch source project. torch-xpu-ops is included by default.
python setup.py install
```
