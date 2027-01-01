# Issue-Handler Forbidden Patterns

Approved anti-patterns (`status: active`) and temporary legacy-code warnings
(`status: pending-cleanup`, do not copy while cleanup is open) for
`issue-handler` (`root-cause.md` and `implement.md`), tracked in #6636. Keep
`<= 25` entries.

*(Write-channel, retirement, and conflict policy: [README.md](README.md) —
skip while fixing an issue.)*

## Entry Format

```markdown
### [F-001] Short prohibition title

- **Meta:** `source: scan (#1234 -> pytorch/pytorch#5678)` | `pattern_key: short-kebab-key` | `status: active` | `evidence: #1234`
- **Why:** Concrete failure mode or maintenance harm caused by this pattern.
- **Instead:** What `root-cause` / `implement` must do instead (or modern replacement for `status: pending-cleanup`).
- **Except:** Explicit legitimate cases where this pattern is still valid.
- **Verify:** *(optional)* Concrete check confirming the anti-pattern was avoided.
```

## Forbidden Patterns

*(No entries yet — populated by human PRs or reviewed feedback runs.)*
