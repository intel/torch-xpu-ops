# Issue-Handler Dismissed Patterns

Rejected-edit buffer for `issue-handler` feedback scans (tracked in #6636).
Policy: [README.md](README.md).

## Scope and Usage

- **NOT loaded into the `issue-handler` prompt.** Offline feedback scans read
  this file before proposing updates so previously rejected patterns are never
  re-proposed.
- **What belongs here**:
  - Personal coding style, naming, formatting, or display-format preferences
    explicitly rejected during human review.
  - Single-PR upstream rollout restrictions that should not be generalized into
    repo-wide rules.
  - Legacy-code cleanup candidates closed as `wontfix` / `not planned`.
- Every entry carries a unique `pattern_key` (enforced across
  [rules.md](rules.md), [forbidden.md](forbidden.md), and this file by
  `.github/scripts/check_skills_refs.py`).

## Entry Format

```markdown
### [D-001] Short dismissed pattern title

- **Meta:** `pattern_key: short-kebab-key` | `evidence: #1234`
- **Why dismissed:** One sentence explaining why this should not become a rule or cleanup issue.
```

## Dismissed Entries

*(No entries yet.)*
