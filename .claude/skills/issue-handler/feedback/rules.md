# Issue-Handler Feedback Rules

Approved, generalizable rules for `issue-handler` (`root-cause.md` and
`implement.md`), accumulated from human contributions and merged-PR feedback
(tracked in #6636).

## Scope and Admission Criteria

- **Allowed**: Generalizable **code logic correctness** rules (edge cases,
  SymInt/meta semantics, build/header constraints, cross-repo wiring) or
  **more generalizable / maintainable structure** that applies to future,
  unfamiliar PRs.
- **Excluded**: Personal coding style, naming tastes, formatting, comment
  wording, and single-PR upstream rollout choices (record recurring rejections
  in [dismissed.md](dismissed.md)).
- **Write channels**:
  - Humans may add, edit, or delete entries directly via normal PR
    (`source: human (<PR>)`).
  - Automated feedback scans (`source: scan (<issue> -> <PR>)`) propose
    additions via a human-reviewed Draft PR only (prefer `>= 2` distinct merged
    PRs or high-impact correctness/build defects) and **never** modify or delete
    `source: human` entries. Contradictions with existing rules freeze the
    existing rule and open a `skills-conflict` issue for maintainer arbitration.
- **Capacity cap**: Keep `<= 25` active entries (enforced by
  `.github/scripts/check_skills_refs.py`). Retire or merge older entries before
  exceeding the cap.

## Entry Format

```markdown
### [R-001] Short imperative rule title

- **Meta:** `source: human (#1234)` | `pattern_key: short-kebab-key` | `evidence: #1234`
- **When:** Concrete condition or file area where this rule applies.
- **Do:** Actionable instruction for `root-cause` / `implement`.
```

## Active Rules

*(No entries yet — populated by human PRs or batch feedback runs.)*
