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

Pull Requests go through an automated review by `@torchxpubot` before maintainers are asked to review:

1. For PR authors with triage access or higher, the bot adds `in progress` when a non-draft PR is opened, reopened, or updated by a push, or when a draft is marked ready. It leaves existing review labels unchanged. For external contributions, a maintainer can add `in progress` or comment `@torchxpubot review`. The bot reviews the latest head on each push while the PR is `in progress`. If a review is already in progress for the PR, `@torchxpubot review` is rejected until it finishes.
2. Once the review finds no blocking issues, the bot moves the PR to `ready for review`. CI does not gate this step; reviewers check CI failures.
3. The bot then requests reviewers listed in the PR description, e.g. a line `Reviewers: @alice @bob`. You can also request reviewers yourself at any time; the request is not withdrawn or re-sent, so reviewers check for `ready for review` themselves before reviewing.
4. If a maintainer requests changes, the PR goes back to `in progress`. The bot waits for the next push or an explicit `@torchxpubot review` command instead of reviewing the unchanged commit.

`ready for review` pauses automatic reviews even when `in progress` is also present. To restart, remove `ready for review` first, then add `in progress`. If `in progress` is already present, push or comment `@torchxpubot review` after removing `ready for review`.

For an urgent PR, comment `@torchxpubot review --skip` (or add `no automated review`) instead: the PR skips the bot review and moves straight to `ready for review`.

The bot review never blocks merging; a merge still needs two maintainer approvals.


## Developing Torch XPU Operators project on XPU


To develop on your machine, you need to build this project as a submodule of PyTorch, after installing Intel GPU Driver and oneAPI Base Toolkit Packages.
Here are some tips:

```bash
# Setup PyTorch source project. torch-xpu-ops is included by default.
python setup.py install
```
