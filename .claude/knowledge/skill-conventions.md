# `.claude/skills` Conventions

Reference conventions for organizing `.claude/skills/` and `.claude/knowledge/` in `torch-xpu-ops` (tracked in #6513). See [INDEX.md](INDEX.md) for available knowledge documents.

## 1. Three-Layer Architecture

- **Knowledge (`.claude/knowledge/`)**: Static shared facts, domain registries/rules, and newly added cross-workflow rules shared by multiple skills (e.g., review checklists and implementation). Not skills; loaded on demand via `Read`.
- **Tools (`.claude/skills/tool-*`)**: Flat, reusable atomic skills prefixed with `tool-` (e.g., `tool-xpu-env`, `tool-build-pytorch-xpu`, `tool-tmux`, `tool-unitrace`, `tool-asm-extract`). Can run standalone or be delegated to by workflows.
- **Workflows (`.claude/skills/<workflow>`)**: End-to-end task orchestration and output contracts. Keep existing CI entry names unchanged.

## 2. Source-of-Truth Boundaries

| Surface | Scope |
|---|---|
| `CLAUDE.md` (`AGENTS.md`) | Short repo-wide conventions loaded in every session |
| `<subdir>/REVIEW.md` | Directory-scoped code/API review rules maintained next to source code |
| `.github/instructions/` | Path-triggered lightweight Copilot summaries |
| `.claude/knowledge/` | Cross-directory, cross-workflow shared reference docs (`domain/`, `skill-conventions.md`, and newly added rules shared by review and implementation) |

## 3. Hard Rules (Enforced by `.github/scripts/check_skills_refs.py`)

1. **Flat skill layout**: Every directory directly under `.claude/skills/` must contain `SKILL.md`, have no nested `SKILL.md` inside subdirectories, declare YAML frontmatter `name` matching the directory name, and use a globally unique name.
2. **Relative paths only (prevent `cwd` drift)**:
   - From `SKILL.md` to knowledge: `../../knowledge/<layer>/<file>` (never hardcode `.claude/knowledge/...`).
   - From `references/*.md` to knowledge: `../../../knowledge/<layer>/<file>`.
   - Within `.claude/knowledge/`: use relative links (e.g., `../domain/<file>`). Keep UT review checklists free of outbound links so `ut_refactor_review.yml` can keep a minimal `sparse-checkout`.
   - Helper scripts inside a skill directory should be referenced relative to the skill directory.
3. **One-way dependencies**: `workflow -> tool-* / knowledge/` and `tool-* -> knowledge/`. Keep single-skill references inside their skill directory; put newly added rules shared by review and implementation under `.claude/knowledge/`. (Existing exception: `pr-review/references/review-checklist.md` remains in place per #6547 as the single SYCL kernel checklist, with direct 1-hop links from `fix-implement` and `knowledge/domain/xpu-kernel.md`.)
4. **Protected CI entries**: CI-referenced skills (`auto-label`, `issue-handler`, `issue-triage`, `label-issue`, `pr-review`, `skill-writer`, `ut-check`, `ut-issue-authoring`, `ut-refactor-review`, `xpu-alignment`) must remain present unless all workflows and `PROTECTED_SKILLS` are updated together.
5. **`sparse-checkout` closure**: Workflows using `sparse-checkout` (`auto_label.yml`, `ut_refactor_review.yml`) must include every file in their skill's transitive reference closure.
6. **Data contracts**: `.github/scripts/apply_labels.py` `LABELS_JSON` and every `reference_file` listed in the domain registry must exist on disk.

## 4. Transition Scope

Apply these conventions to newly added skills and sections modified in a PR. Do not block unrelated PRs for untouched legacy skill layout while #6513 is in progress.
