# Issue-Handler Feedback Rules

Approved, generalizable logic and structure rules for `issue-handler`
(`root-cause.md` and `implement.md`), tracked in #6636. Keep `<= 25` entries.

*(Write-channel, attribution, and conflict policy: [README.md](README.md) —
skip while fixing an issue.)*

## Entry Format

```markdown
### [R-001] Short imperative rule title

- **Meta:** `source: human (#1234)` | `pattern_key: short-kebab-key` | `evidence: #1234`
- **When:** Concrete condition or file area where this rule applies.
- **Do:** Actionable instruction for `root-cause` / `implement` (must respect `issue-handler` hard rules, including single target repo per run).
- **Except:** Explicit boundary or legitimate counterexample where this rule does not apply.
- **Verify:** *(optional)* Concrete check, test, or output confirming the rule was applied.
```

## Rules

*(No entries yet — populated by human PRs or reviewed feedback runs.)*
