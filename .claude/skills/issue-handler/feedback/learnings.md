# Issue-Handler Learnings Ledger

Append-only evidence pool for non-style lessons extracted from merged PRs and
review feedback (tracked in #6636). Policy: [README.md](README.md).

## Scope and Usage

- **NOT loaded into the `issue-handler` prompt.** Exists for offline
  event-level clustering, provenance auditing, and conflict tracking without
  bloating agent context.
- **Allowed**: Concrete logic or structural observations tied to an independent
  fix event whose generalizability or best improvement channel is still under
  evaluation, plus promotion/routing/conflict history.
- **Excluded**: Personal coding style, naming tastes, formatting, comment
  phrasing, and base-commit drift.

## Status Values

- `observing` — recorded from 1 independent fix event; awaiting corroborating
  evidence or maintainer decision.
- `promoted: R-NNN` / `promoted: F-NNN` — promoted into [rules.md](rules.md) or
  [forbidden.md](forbidden.md).
- `routed: test|lint|workflow|routing` — addressed outside `feedback/` via
  tests, CI/lint, workflow, or load-path fixes.
- `conflict: #<issue>` — contradicts an existing rule; frozen pending
  maintainer arbitration.
- `retired` — obsolete or superseded (e.g., cleaned-up legacy precedent).

## Ledger

| ID | Source | Pattern Key | Independent Event (Issue / Merged PR) | Evidence | Summary (Non-Style Only) | Status |
|---|---|---|---|---|---|---|
