# Issue-Handler Learnings Ledger

Append-only evidence pool for non-style lessons extracted from merged PRs
(bot-fix proposal vs. merged PR diffs and accepted PR review threads), tracked
in #6636.

## Scope and Usage

- **NOT loaded into the `issue-handler` prompt.** This file exists for offline
  clustering, provenance auditing, and conflict tracking so single-PR
  observations do not bloat agent context.
- **Allowed**: Concrete logic or structural differences backed by a merged PR
  and review/transcript evidence whose cross-PR generalizability is still being
  evaluated, plus records of entries promoted to [rules.md](rules.md) /
  [forbidden.md](forbidden.md) or frozen in a `skills-conflict` issue.
- **Excluded**: Pure coding style, naming tastes, formatting, comment phrasing,
  and base-commit drift.

## Status Values

- `observing` — recorded from 1 merged PR; awaiting a second corroborating PR or
  human promotion.
- `promoted: R-NNN` / `promoted: F-NNN` — promoted into `rules.md` or
  `forbidden.md`.
- `conflict: #<issue>` — contradicts an existing rule; frozen pending human
  arbitration.
- `retired` — obsolete or superseded (e.g., cleaned-up legacy precedent).

## Ledger

| ID | Source | Pattern Key | Issue / Merged PR | Summary (Non-Style Only) | Status |
|---|---|---|---|---|---|
