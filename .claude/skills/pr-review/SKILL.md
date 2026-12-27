---
name: pr-review
description: Review pull requests for XPU operator or backend code. Use when reviewing PRs, when asked to review code changes, or when the user mentions "review PR", "code review", or "check this PR".
---

# XPU PR Review Skill

Review torch-xpu-ops pull requests focusing on what CI cannot check: correctness against CPU/CUDA semantics, XPU-specific risks (synchronization, indexing, precision), test adequacy, and backward compatibility.

Detailed reference:
- [torch-xpu-ops-review-notes.md](references/torch-xpu-ops-review-notes.md)
- [review-checklist.md](references/review-checklist.md)
- [bc-guidelines.md](references/bc-guidelines.md)
- [pr-submission-guidelines.md](references/pr-submission-guidelines.md) — for PR authors (process & etiquette)

## Usage Modes

### No Argument

If the user invokes `/pr-review` with no arguments, **do not perform a review**. Instead, ask:

> What would you like me to review?
> - A PR number or URL (e.g., `/pr-review 12345`)
> - A local branch (e.g., `/pr-review branch`)

### Local CLI Mode

The user provides a PR number or URL:

```
/pr-review 12345
/pr-review https://github.com/intel/torch-xpu-ops/pull/12345
```

For a detailed review with line-by-line specific comments:

```
/pr-review 12345 detailed
```

Use `gh` CLI to fetch PR data:

```bash
# Get PR details
gh pr view <PR_NUMBER> --json title,body,author,baseRefName,headRefName,files,additions,deletions,commits

# Get the diff
gh pr diff <PR_NUMBER>

# Get PR comments
gh pr view <PR_NUMBER> --json comments,reviews
```

### Local Branch Mode

Review changes in the current branch that are not in `main`:

```
/pr-review branch
/pr-review branch detailed
```

Use git commands to get branch changes:

```bash
# Get current branch name
git branch --show-current

# Get list of changed files compared to main
git diff --name-only main...HEAD

# Get full diff compared to main
git diff main...HEAD

# Get commit log for the branch
git log main..HEAD --oneline

# Get diff stats (files changed, insertions, deletions)
git diff --stat main...HEAD
```

For local branch reviews:
- The "Summary" should describe what the branch changes accomplish based on commit messages and diff
- Use the current branch name in the review header instead of a PR number
- All other review criteria apply the same as PR reviews

### GitHub Actions Mode

When invoked via `@copilot /pr-review` or `@claude /pr-review` on a GitHub PR, detect this mode by the presence of `<formatted_context>`, `<pr_or_issue_body>`, and `<comments>` tags in the prompt.

The prompt already contains:
- PR metadata (title, author, branch names, additions/deletions, file count)
- PR body/description
- All comments and review comments (with file/line references)
- List of changed files with paths and change types

Use git commands to get the diff and commit history. The base branch name is in the
prompt context (look for `PR Branch: <head> -> <base>` or the `baseBranch` field).

```bash
# Get the full diff against the base branch
git diff origin/<baseBranch>...HEAD

# Get diff stats
git diff --stat origin/<baseBranch>...HEAD

# Get commit history for this PR
git log origin/<baseBranch>..HEAD --oneline

# If the base branch ref is not available, fetch it first
git fetch origin <baseBranch> --depth=1
```

Do NOT use `gh` CLI commands in this mode -- only git commands are available.
All PR metadata, comments, and reviews are already in the prompt context;
only the diff and commit log need to be fetched via git.

## Review Philosophy

A single line of code can have deep cross-cutting implications: a missing device guard causes silent data corruption on multi-GPU, a manual dtype check instead of `TensorIterator` silently skips type promotion. **Treat every line as potentially load-bearing.**

1. **Only report problems** — The review output must contain only issues, concerns, and actionable suggestions. Do NOT mention things that are done correctly, do NOT praise good decisions, do NOT explain why something is fine. If a section has no problems, omit it entirely. The reader's time is precious — every sentence must point to something that needs fixing or further discussion.
2. **Investigate, don't guess** — When uncertain whether a checklist item applies, spawn a sub-agent to read the relevant code. A reviewer who guesses wrong provides negative value.
3. **Review the design, not just the implementation** — A PR can have perfectly correct implementation of a bad design. Question side-channel communication, on/off private flags, and demand concrete interface documentation for new contracts between components.
4. **Focus on what CI cannot check** — Don't comment on formatting, linting, type errors, or CI failures. Focus on design quality, interface correctness, thread safety, BC implications, test adequacy, and pattern adherence.
5. **Separate blocking from non-blocking** — A point is blocking when the PR should not land until it is fixed: a correctness or security bug, a backward-compatibility break, a design problem that needs another look once addressed, an unaddressed maintainer comment, a performance regression on a hot path, a missing test (see Recommendation), or any section or item marked **(Blocking)** in [review-checklist.md](references/review-checklist.md) or an applicable `REVIEW.md`. Everything else worth mentioning (naming, small refactors, consistency with nearby code, wording of comments and docs) is non-blocking: write "non-blocking" in it. Do not stretch a point to make it blocking.
6. **Be specific and actionable** — Reference file paths and line numbers. Name the function/class/file the author should use.
7. **Match the immediate context** — Read how similar features are already implemented in the same file. A pattern mismatch within a file is always worth raising; it is blocking only when principle 5 says so.
8. **Assume competence** — The author knows PyTorch; explain only non-obvious context.
9. **No repetition** — Each observation appears in exactly one section of the review output.
10. **Verify CPU/CUDA parity from source** — Do not infer behavior from memory. Inspect the actual upstream implementation from `pytorch/pytorch`.

### Using sub-agents

The review checklist is large. **Spawn sub-agents** to investigate whether checklist items apply: read surrounding code, check upstream PyTorch implementation for parity, or verify tests exist. Spawn them in parallel for independent areas.

Whenever you spawn a review sub-agent, pass it the diff (or diff file path), the path to [review-checklist.md](references/review-checklist.md), and any applicable `REVIEW.md` paths. For large diffs (over 300 changed lines or when tool output is persisted to disk), spawn a dedicated checklist sub-agent to read [review-checklist.md](references/review-checklist.md) in full and check every applicable **(Blocking)** section and item against the diff, returning `file:line` evidence.

## Maintainer Comments

When reviewing a PR, check that every comment from a maintainer has been addressed. A maintainer is a user with triage access or above on the repository; the PR author, `torchxpubot` and other bots do not count. A comment is addressed when the code at HEAD fixes the specific problem it raises, or when the author replied explaining why no change is needed and no maintainer pushed back afterwards. Approvals, praise, and questions already answered in the thread need nothing. Report each unaddressed maintainer comment as a blocking finding that names the maintainer and states what they asked.

Fetch the conversation and check each commenter's access:

```bash
gh api --paginate repos/intel/torch-xpu-ops/issues/<PR_NUMBER>/comments
gh api --paginate repos/intel/torch-xpu-ops/pulls/<PR_NUMBER>/reviews
gh api --paginate repos/intel/torch-xpu-ops/pulls/<PR_NUMBER>/comments
gh api repos/intel/torch-xpu-ops/collaborators/<LOGIN>/permission --jq .role_name
```

A `role_name` of `triage`, `write`, `maintain` or `admin` means a maintainer. If the permission call fails, treat a comment whose `author_association` is `OWNER`, `MEMBER` or `COLLABORATOR` as a maintainer's. Skip this check only if you have no `gh` access, and say so in the Summary.

## Re-reviews converge

The review re-runs on every push, and the author is fixing what the last review asked for, so each round should leave fewer blocking findings, not new ones. When the PR already has an automated review:

1. **Settle the earlier blocking findings first.** Earlier automated reviews are PR reviews by `torchxpubot` with inline comments or, as a fallback, conversation comments (read `pulls/<PR_NUMBER>/reviews`, `pulls/<PR_NUMBER>/comments`, and `issues/<PR_NUMBER>/comments`), so objections to a finding may come as inline replies or top-level PR comments, and an author may comment `@torchxpubot review` to re-evaluate replies against HEAD without pushing new code. Check each finding at HEAD: report it again if still present; drop it if fixed, or if a maintainer (see "Maintainer Comments") replied that it does not apply. A reply from the author is a claim to verify at HEAD: drop the finding only if the claim holds, otherwise report it again and address the reply.
2. **Review what changed since the last review in full**, with the same scrutiny as a first review.
3. **Always read and evaluate [review-checklist.md](references/review-checklist.md).** On every round — even when HEAD has no new commits since the last review and even when another blocking issue (such as an unaddressed maintainer comment) is already found — read [review-checklist.md](references/review-checklist.md) in full and check all applicable **(Blocking)** sections and items against the diff. Do not rely on memory or assume an earlier round covered newly added or missed checklist rules.
4. **Don't move the goalposts on code the last review already covered.** A new blocking finding on unchanged code needs a concrete failure (wrong result, crash, security or BC break) — say why it was not raised before — **except** an unaddressed maintainer comment (see "Maintainer Comments") or a violation of any section or item marked **(Blocking)** in [review-checklist.md](references/review-checklist.md) or an applicable `REVIEW.md`, which always blocks whatever code it is on. Any other new point on unchanged code is non-blocking.
5. **Keep earlier non-blocking points non-blocking** unless the code changed in a way that makes them worse.

## Directory Review Guides (`REVIEW.md`)

Any directory may contain a REVIEW.md whose rules apply to every changed file under it (for renames, include guides covering both the old and new file paths). Walk each changed file's parent directories up to the repo root and read REVIEW.md from the base branch.

## Review Workflow

### Step 1: Understand Context

Before reviewing, build understanding of what the PR touches and why:
1. Identify the purpose of the change from title/description/issue
2. Group changes by type (new code, tests, config, docs)
3. Note the scope of changes (files affected, lines changed)
4. Spawn sub-agents to read the unchanged code surrounding each significantly changed file to understand existing patterns and infrastructure
5. List the `REVIEW.md` files that apply to each changed file (see "Directory Review Guides" above)
6. Read [review-checklist.md](references/review-checklist.md) in full with the Read tool — do not rely on memory, because checklist rules change over time

### Step 2: Verify Upstream Semantics

For every changed kernel or operator file, fetch and read the corresponding upstream PyTorch implementation BEFORE evaluating correctness:

- `src/ATen/native/xpu/<Op>.cpp` → read `aten/src/ATen/native/<Op>.cpp`
- `src/ATen/native/xpu/sycl/<Op>Kernels.cpp` → read `aten/src/ATen/native/cuda/<Op>.cu`
- Shared math utilities (e.g., `MathExtensions.h`) → read `aten/src/ATen/native/Math.h`

Use `gh api` or spawn a sub-agent to fetch the upstream file content. Do NOT proceed to the deep review until upstream code has been read. Quote or summarize relevant upstream patterns in your working notes before continuing.

### Step 3: Deep Review

Do NOT proceed to Step 5 (Formulate Review) until [review-checklist.md](references/review-checklist.md) has been read in this session and every applicable **(Blocking)** section and item has been evaluated against the full diff — even if you already found another blocking issue (such as an unaddressed maintainer comment) or HEAD has not changed since an earlier review. For large diffs (over 300 changed lines or persisted tool output), run the dedicated checklist sub-agent described in "Using sub-agents".

Go through **every changed line** in the diff and evaluate it against [review-checklist.md](references/review-checklist.md) and any applicable `REVIEW.md` files identified in Step 1.

If the diff adds or modifies any agent instruction files (`SKILL.md`, `AGENTS.md`, `CLAUDE.md`, `.github/copilot-instructions.md`, files under `.github/instructions/`, or files under `.claude/`), load the skill-writer skill and evaluate those changes against its guidelines. Do NOT skip this — treat it as a blocking gate for those files. CI workflows and scripts under `.github/` are not instruction files; review them as code.

Focus your review on:
- **Correctness and security:** Semantic parity with the CUDA implementation (edge cases, behavior); cross-stream races; 32/64-bit large-tensor indexing overflow; non-contiguous and channels_last layout handling; FP32 / BF16 / FP16 precision behavior (accumulation dtype, AMP impact); dispatch/fallback correctness (wrong registration, silent fallback, inconsistent path coverage); and the checklist's security items.
- **Performance and efficiency:** Consider memory access patterns (e.g., memory coalescing, bank conflicts) and potential bottlenecks, including hidden host sync / unnecessary synchronize calls and kernel efficiency (branch divergence, work-group choice, unnecessary copies).
- **Readability and maintainability:** Code clarity, structure, project conventions, Intel GPU terminology, and the checklist's code quality items.
- **Tests and infrastructure:** Test quality and coverage (tests that cannot fail or do not verify what they claim, flakiness, unexplained deleted or skipped tests), test/CI infrastructure changes, and the checklist's Test Coverage items.

### Step 4: Check Backward Compatibility

Evaluate BC implications per [bc-guidelines.md](references/bc-guidelines.md). For non-trivial BC questions, spawn a sub-agent to search for existing callers of the modified API.

### Step 5: Formulate Review

Structure your review with actionable feedback organized by category. Every finding should be traceable to a specific line in the diff.

### Step 6: Fact-Check

After drafting the review, spawn a sub-agent per reported issue (in parallel) to independently verify the claim by re-reading the relevant code, giving it the path of any `REVIEW.md` covering the finding's file. Drop invalid issues, reword uncertain ones with a note about confidence level.

## Output Format

**Omit sections where you have no problems to report.** Every sentence must identify a problem or request a change.

```markdown
VERDICT: <one sentence — the outcome and why>
GATE: <ready_for_human_review | changes_requested>

## PR Review: #<number>
<!-- Or for local branch reviews: -->
## Branch Review: <branch-name> (vs main)

### Summary
What the PR does (1 sentence), applied `REVIEW.md` files (if any), one comma-separated line of checked **(Blocking)** headings from [review-checklist.md](references/review-checklist.md) (heading names only, or `N/A`; no pass/fail commentary or praise), then the overall verdict.

### Correctness & Security
[Problems only — CUDA semantic parity, edge cases, cross-stream races, indexing/layout/precision, dispatch/fallback, CI/workflow security]

### Performance & Efficiency
[Problems only — memory access patterns, hidden host sync, kernel efficiency, unnecessary copies]

### Readability & Maintainability
[Problems only — code clarity, structure, project conventions, Intel GPU terminology, code quality]

### Tests & Infrastructure
[Problems only — missing or weak tests, flakiness, unexplained deleted/skipped tests, test/CI infrastructure]

### Backward Compatibility
[Problems only — breaking changes or risks to existing callers]

### Recommendation
**Approve** / **Request Changes** / **Needs Discussion**

Recommend **Request Changes** only for a blocking point. Recommend **Needs Discussion** when the decision depends on maintainers rather than on a fix (open design question, potentially breaking change). Otherwise, with only non-blocking points, recommend **Approve**. Missing tests (new functionality without tests, bug fixes without regression tests) and an unaddressed maintainer comment always mean **Request Changes**.

`GATE` is `changes_requested` under **Request Changes**, else `ready_for_human_review`. Keep non-blocking points out of the justification.

[Brief justification — focus on what blocks approval. IMPORTANT: Do NOT use `#N` (e.g., #1, #2, #3) to reference findings — GitHub auto-links these to real issues/PRs. Instead use descriptive references like "the step numbering issue", "the stale path in auto-labeling", or inline the file path.]
```

### Specific Comments (Detailed Review Only)

**Only include this section if the user requests a "detailed" or "in depth" review.**

When performing a detailed review, group findings by the same two levels as the rest of the review (see principle 5):
- **Blocking** — e.g. bugs, correctness issues, incorrect terminology, missing tests
- **Non-blocking** — e.g. magic numbers in logic, naming inconsistency, missing comments on non-obvious logic, style nits

For each finding, quote the offending line and provide a concrete fix.

```markdown
### Blocking (N issues)

**[Category] file.cpp:42** — <description>
  <quoted code>
  → <suggested fix>

### Non-blocking (N issues)
...
```

If there are zero issues in a level, omit that section.

## Files to Reference

When reviewing, consult these for context:
- `src/ATen/native/xpu/` — XPU operator implementations
- `src/ATen/native/xpu/sycl/` — SYCL kernel implementations
- `src/ATen/native/xpu/XPUFallback.cpp` — Fallback logic
- `test/xpu/` — XPU-specific tests
- `test/xpu/test_ops_xpu.py` — OpInfo-based XPU operator tests

If a calling workflow explicitly requires a skill marker, append this exact literal final line:
Custom skills applied: pr-review.

Otherwise, keep the reply in the requested review format and do not force an extra trailing sentence.
