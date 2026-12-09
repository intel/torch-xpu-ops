# `.claude/skills` Directory

Flat, single-level Agent Skills for `intel/torch-xpu-ops`.

- Shared non-skill reference documents live in [../knowledge/INDEX.md](../knowledge/INDEX.md).
- Architecture rules and CI guardrails (`.github/scripts/check_skills_refs.py`) are documented in [../knowledge/skill-conventions.md](../knowledge/skill-conventions.md).

## Tools (`tool-*`)

Reusable atomic skills that run standalone or are delegated to by workflows.

| Skill | Purpose |
|---|---|
| [tool-xpu-env](tool-xpu-env/SKILL.md) | Source Intel oneAPI components and select target GPU via `ZE_AFFINITY_MASK` |
| [tool-build-pytorch-xpu](tool-build-pytorch-xpu/SKILL.md) | Build PyTorch from source with XPU support and manage the `xpu.txt` dev pin override |
| [tool-tmux](tool-tmux/SKILL.md) | Launch and monitor long-running jobs in `tmux` beyond bash tool timeouts |
| [tool-unitrace](tool-unitrace/SKILL.md) | Locate or build Intel PTI-GPU `unitrace` for GPU profiling |
| [tool-asm-extract](tool-asm-extract/SKILL.md) | Extract Intel GPU ISA (SYCL AOT/JIT, Triton, oneDNN) and map offsets to source lines |

## Workflows

End-to-end task orchestrators and output contracts. Skills marked **CI** are invoked directly by GitHub Actions workflows or review gates (`PROTECTED_SKILLS` in `.github/scripts/check_skills_refs.py`).

### PR & Code Review

| Skill | CI | Purpose |
|---|:---:|---|
| [pr-review](pr-review/SKILL.md) | CI | XPU PR code review and automated `bot_review_label.yml` gate (`VERDICT:` / `GATE:`) |
| [ut-refactor-review](ut-refactor-review/SKILL.md) | CI | Review upstream PyTorch UT refactor PRs against the XPU UT checklist (`ut_refactor_review.yml`) |
| [xpu-ops-pr-creation](xpu-ops-pr-creation/SKILL.md) | | Prepare branch, reproducer test, PR body, and handoff summary for `torch-xpu-ops` PRs |
| [auto-label](auto-label/SKILL.md) | CI | Self-contained PR auto-labeling prompt for `disable_*` CI skip labels (`auto_label.yml`) |

### Issue Triage & Automated Fix Pipeline

| Skill | CI | Purpose |
|---|:---:|---|
| [issue-handler](issue-handler/SKILL.md) | CI | End-to-end automated issue fix orchestrator (`@torchxpubot fix`) |
| [issue-triage](issue-triage/SKILL.md) | CI | Lightweight issue classification and routing (`@torchxpubot triage`) |
| [label-issue](label-issue/SKILL.md) | CI | Multi-axis issue grouping and label proposal (`@torchxpubot label` + `apply_labels.py`) |
| [fix-reproduce](fix-reproduce/SKILL.md) | | Fix pipeline stage 1: three-stage reproduction (nightly, source build, CI env alignment) |
| [fix-root-cause](fix-root-cause/SKILL.md) | | Fix pipeline stage 2: domain classification, upstream cross-reference, and root-cause analysis |
| [fix-implement](fix-implement/SKILL.md) | | Fix pipeline stage 3: minimal staged patch and skip-guard check |
| [fix-verify](fix-verify/SKILL.md) | | Fix pipeline stage 4: conditional rebuild, reproducer verification, and lint |

### UT, CI Health & Upstream Alignment

| Skill | CI | Purpose |
|---|:---:|---|
| [ut-check](ut-check/SKILL.md) | CI | Analyze PR UT failures, relevance, and coverage (`@torchxpubot ut-check`) |
| [ut-issue-authoring](ut-issue-authoring/SKILL.md) | CI | Group nightly UT failures from `evidence.json` into `drafts.json` (`_ut_auto_issue.yml`) |
| [xpu-ci-health-check](xpu-ci-health-check/SKILL.md) | | Collect and root-cause failing upstream `ciflow/xpu` tests with disable-issue links |
| [xpu-alignment](xpu-alignment/SKILL.md) | CI | Scan upstream PyTorch changes for XPU parity gaps (`xpu_alignment.yml`) |

### Performance, Migration, Release & Meta

| Skill | CI | Purpose |
|---|:---:|---|
| [oob-perf-analysis](oob-perf-analysis/SKILL.md) | | T1/T2/R roofline analysis comparing XPU and CUDA OOB eager performance |
| [at-dispatch-v2](at-dispatch-v2/SKILL.md) | | Migrate `AT_DISPATCH_*` macros to `AT_DISPATCH_V2` |
| [release-branching](release-branching/SKILL.md) | | Cut a `torch-xpu-ops` release branch, tracker issue, and workflow-defaults PR |
| [xpu-release-notes](xpu-release-notes/SKILL.md) | | Generate release notes from git history |
| [skill-writer](skill-writer/SKILL.md) | CI | Authoring guide and blocking `pr-review` gate for `.claude/` and instruction file changes |
