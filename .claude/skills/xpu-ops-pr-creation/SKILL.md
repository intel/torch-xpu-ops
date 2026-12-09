---
name: xpu-ops-pr-creation
description: >
  Prepare and open a concise, review-ready pull request for intel/torch-xpu-ops.
  Use when creating or updating a PR, writing a PR description, or checking PR
  prerequisites (lint, test plan, and ai_generated reproducer rules).
---

# PR Creation — `torch-xpu-ops`

Prepare a clean branch, run lint checks, and write a concise PR description
aligned with `CLAUDE.md`.

## Step 1: Verify branch and lint

```bash
git status
git log origin/main..HEAD --oneline
git diff origin/main --stat
```

Run `lintrunner` on changed files (see `CLAUDE.md` `## Lint Commands`) and fix
any reported issues before pushing. Never push directly to `main`.

## Step 2: Compose a concise PR description

- **Why & How first (1–3 sentences)**: explain the motivation and approach; do
  not write a file-by-file recap of what the diff already shows.
- **Bug fixes**: link the issue (`Fixes #<num>`) and state the root cause in
  one sentence. If behavior differs from CUDA, note why.
- **Multi-file PRs**: optionally group key changes by logical area in one
  compact summary (do not enumerate every touched file); fold long mapping
  tables or logs into `<details>`.
- **Test Plan**: include a short `## Test Plan` with the literal commands run
  (fenced code block).
- **AI disclosure**: note `_Authored with an AI assistant._` when applicable.

Template:

````markdown
Fixes #<issue> (if applicable)

<1–3 sentences: why this change is needed and how it works>

## Test Plan

```bash
<literal commands run>
```

_Authored with an AI assistant._
````

## Step 3: `ai_generated` reproducer rule (only when labeled `ai_generated`)

Only PRs with the `ai_generated` label trigger the reproducer gate in
`.github/workflows/pull.yml` (executed from the `torch-xpu-ops` root by
`_linux_reproducer.yml`). For those PRs, provide at least one of:

1. A pytest file under `test/repro/test_<description>.py` containing
   `def test_...` or `class Test...`, **or**
2. A standalone `pytest ` command in the PR body starting at **column 0**
   (unindented, **not** wrapped in backticks; optional `VAR=value ` prefix),
   for example:

```text
pytest test/xpu/test_bar_xpu.py -k <test_name>
```

Do **not** put an upstream `pytorch` test path (e.g. `test/nn/test_foo.py`) on
a bare column-0 `pytest ` line — mention it in prose instead so the reproducer
job does not fail on a missing path.

## Step 4: Push and open the PR

```bash
git push -u origin <branch>
gh pr create -R intel/torch-xpu-ops --base main --head <branch> \
  --title "<concise imperative title>" --body-file <body.md>
```

Pass `--draft` if the PR is not yet ready for review.
