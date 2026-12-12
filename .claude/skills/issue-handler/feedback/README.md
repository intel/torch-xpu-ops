# Issue-Handler Feedback Store Policy

Maintainer and workflow policy for `.claude/skills/issue-handler/feedback/`
(tracked in #6636).

**This file is NOT loaded into the `issue-handler` prompt and is NOT writable
by automated feedback PRs.** Only [rules.md](rules.md) and
[forbidden.md](forbidden.md) are read during `root-cause` and `implement`.

## Files

| File | Loaded by `issue-handler`? | Automated PR writable? | Purpose |
|---|---|---|---|
| [rules.md](rules.md) | Yes (`root-cause`, `implement`) | Yes (Draft PR) | Approved generalizable logic/structure rules (`<= 25`) |
| [forbidden.md](forbidden.md) | Yes (`root-cause`, `implement`) | Yes (Draft PR) | Approved anti-patterns & temporary legacy-code warnings (`<= 25`) |
| [learnings.md](learnings.md) | No | Yes (Draft PR) | Append-only evidence ledger across independent fix events |
| [dismissed.md](dismissed.md) | No | Yes (Draft PR) | Rejected-edit buffer (style, one-off policy, `wontfix`) |
| `README.md` | No | **No** (human-only) | Policy and schema reference |

## Dual Write Channels (One Store)

- **Human lane (`source: human (<#PR>)`)**: Maintainers edit any file directly
  via a normal PR.
- **Automated scan lane (`source: scan (<#issue> -> <#PR>)` or `source: scan (<#PR>)`)**:
  - May write **only** to `{learnings,rules,forbidden,dismissed}.md` via a
    single human-reviewed Draft PR (never auto-merged).
  - **Never** modifies or deletes `source: human` entries.
  - Any contradiction with an existing rule freezes that rule, records
    `conflict: #<issue>` in [learnings.md](learnings.md), and opens or updates
    a conflict issue for maintainer arbitration.

## Admission Criteria & Improvement-Channel Selection

Choose the narrowest durable mechanism before adding a prompt rule:

1. Deterministic failure or statically checkable ban → regression test, CI
   check, or linter (do not duplicate in prompt text).
2. Existing rule missed because it was not loaded → fix the load path or
   routing.
3. Missing evidence, tool, or verification step → fix the tool or workflow.
4. Cross-case engineering judgment → add a scoped entry to
   [rules.md](rules.md) or [forbidden.md](forbidden.md).

Admission requirements for [rules.md](rules.md) and [forbidden.md](forbidden.md):

- **Independent fix events**: Count evidence by distinct root-cause/correction
  events, not raw PR count (companion PRs and backports for one fix count as
  one event). Default automated promotion bar: `>= 2` independent fix events,
  or 1 reproducible high-impact correctness/build defect with human approval.
- **Respect `issue-handler` hard rules**: Never codify a rule that violates
  existing stage constraints (e.g., one target repo per invocation — report
  companion-repo follow-ups rather than editing a second repo in place).
- **Explicit boundary (`Except:`)**: Every entry must state where it does not
  apply so single-case lessons do not become over-broad bans.
- **No style preferences**: Exclude personal naming, formatting, comment
  wording, and single-PR rollout choices; log recurring rejections in
  [dismissed.md](dismissed.md) so scans do not re-propose them.

## Fast-Slow Legacy Cleanup & Retirement

- When merged-PR evidence confirms the agent copied outdated or compromised
  code in `torch-xpu-ops`, add a `status: pending-cleanup` warning to
  [forbidden.md](forbidden.md) (fast loop) and track codebase cleanup
  separately (slow loop).
- Zero remaining grep matches (`rg == 0`) triggers a **retirement review
  candidate** for `status: pending-cleanup` entries; never auto-delete
  `source: human` or long-term `status: active` prohibitions without review.

## Static Guardrails

Enforced in CI by `.github/scripts/check_skills_refs.py`:

- No `SKILL.md` under `feedback/`.
- Entry caps: `rules.md <= 25`, `forbidden.md <= 25`.
- Every `###` heading outside fenced code blocks in `rules.md`,
  `forbidden.md`, and `dismissed.md` must match `### [<PREFIX>-NNN] <Title>`.
- Required metadata (`source: human|scan (<#ref>)`, `pattern_key`, and
  `status: active|pending-cleanup` for `forbidden.md`), required body fields
  (including `Except:`), unique IDs per file, and unique `pattern_key` across
  `rules.md`, `forbidden.md`, and `dismissed.md`.
