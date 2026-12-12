# Issue-Handler Forbidden Patterns

Approved anti-patterns and temporary legacy-code avoidance warnings for
`issue-handler` (`root-cause.md` and `implement.md`), tracked in #6636.

## Scope and Admission Criteria

- **Allowed**:
  1. **Harmful / workaround anti-patterns** (`status: active`) — e.g., masking
     missing implementations with conditional `xfail`/skips, adding hot-path
     workarounds for external library bugs, or fragile string parsing in tests.
  2. **Fast-loop legacy-precedent warnings** (`status: pending-cleanup`) —
     pointers to outdated or compromised code currently in `torch-xpu-ops` that
     the agent must **not** copy while a slow-loop cleanup issue is open. Remove
     the entry once the legacy code is cleaned up (`0` remaining occurrences).
- **Excluded**: Personal coding style, formatting preferences, and single-PR
  rollout restrictions (record recurring rejections in
  [dismissed.md](dismissed.md)).
- **Write channels**:
  - Humans may add, edit, or delete entries directly via normal PR
    (`source: human (<PR>)`).
  - Automated feedback scans (`source: scan (<issue> -> <PR>)`) propose updates
    via a human-reviewed Draft PR only and **never** modify or delete
    `source: human` entries. Contradictions freeze the existing rule and open a
    `skills-conflict` issue for maintainer arbitration.
- **Capacity cap**: Keep `<= 25` entries (enforced by
  `.github/scripts/check_skills_refs.py`).

## Entry Format

```markdown
### [F-001] Short prohibition title

- **Meta:** `source: scan (#1234 -> pytorch/pytorch#5678)` | `pattern_key: short-kebab-key` | `status: active` | `evidence: #1234`
- **Why:** Concrete failure mode or maintenance harm caused by this pattern.
- **Instead:** What `root-cause` / `implement` must do instead (or modern replacement for `status: pending-cleanup`).
```

## Active Forbidden Patterns

*(No entries yet — populated by human PRs or batch feedback runs.)*
