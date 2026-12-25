# Execution Modes (shared reference)

Shared contract for the `issue-handler` orchestrator and its stage
references ([triage.md](triage.md), [reproduce.md](reproduce.md),
[root-cause.md](root-cause.md), [implement.md](implement.md),
[verify.md](verify.md)). Every stage that reports results or
touches a GitHub issue follows the mode rules below. Decide the mode
once at the start of a run and keep it for every stage.

## The two modes

- **Interactive mode (default).** The skill is loaded in a chat
  session with a human present. When a stage hits a blocker, a
  `NEEDS_HUMAN` verdict, an ambiguous classification, a failure it
  cannot reproduce, or a fix that will not verify, **ask the user
  and wait for input** instead of stopping silently. Report progress
  and results conversationally. Do **not** write status markers /
  labels into the GitHub issue body or leave comments unless the
  user explicitly asks.
- **Pipeline mode (explicit).** Selected only when the caller states
  the run is automated / non-interactive / "in the pipeline". No
  human to ask, so: write status into the issue body, advance the
  `agent:status` marker and labels, append each stage's
  `<!-- agent:<name> -->` block to the session comment, and stop when
  the pipeline reaches a terminal verdict.

Whenever a stage reference says "leave a comment and stop" or "update the
issue body", that is the **pipeline-mode** action. The
**interactive-mode** equivalent is to surface the same information
to the user and ask how to proceed.

## Issue-body status contract (pipeline mode only)

In interactive mode, do not touch the issue body, markers, or labels
unless the user asks — report to the user instead.

In pipeline mode the `issue-handler` orchestrator does this
directly — no script. To stay compatible with any tooling that still
parses issue bodies, preserve the markers defined in the agent body
templates:

- Bug issues: `.github/ISSUE_TEMPLATE/agent/agent-issue-body.yml`
- Non-bug issues: `.github/ISSUE_TEMPLATE/agent/agent-issue-body-nonbug.yml`

When updating an issue body, keep these contracts intact:

### 1. Status marker

`<!-- agent:status:STAGE -->` at the top of the body. Advance
`STAGE` through the orchestrator's pipeline:

```
DISCOVERED → TRIAGING → REPRODUCING → TRIAGED →
IMPLEMENTING → VERIFYING → DONE
```

Terminal alternates:

- `SKIPPED` — non-bug (Stage 1), no longer reproduces (Stage 2),
  reproduction_missing (Stage 1).
- `NEEDS_HUMAN` — any stage returned `NEEDS_HUMAN`, `CANNOT_VERIFY`,
  or attempts exhausted (Stage 5 loop bound).
- `DONE` — pipeline reached Stage 5 with `PASSED`.

### 2. Stage → label mapping

Apply the matching GitHub label when advancing the marker:

| Stage(s) | Label |
|----------|-------|
| DISCOVERED, TRIAGING, REPRODUCING, IMPLEMENTING, VERIFYING | `agent:active` |
| TRIAGED | `agent:triaged` |
| DONE | `agent:done` |
| SKIPPED | `agent:skipped` |
| NEEDS_HUMAN | `agent:needs-human` |

Always exactly one of these five: swap the old one for the new one,
never leave the issue with none.

The `agent:active` label sticks across all in-progress stages so
external filters (dashboards, CI monitors) can bucket "currently
being worked on" cleanly.

### 3. Action Items checklist

Check off `- [ ]` items as stages complete and fill the matching log
placeholders in the template.

**One comment per fix session (stages produce blocks, the orchestrator
posts).** Individual stages do NOT post to the issue — each produces its
`<!-- agent:<name> -->` report block (per each stage reference's
"does not post comments" contract). The `issue-handler`
orchestrator owns **a single session comment**, edits it in place as each
stage completes, and never creates a second one:

- The invoking workflow may hand over a comment it already created, in
  `$SESSION_COMMENT_ID`. When that is set, adopt it as the session
  comment; otherwise create one at Stage 1.
- Stage 1 (triage) **fills** the comment: the `<!-- agent:session -->`
  marker followed by the triage block, replacing whatever placeholder
  text it held (except under `PLATFORM_FALLBACK=true`; see below to
  preserve `<!-- agent:bmg-attempt -->`).
- Stages 3-5 (root-cause, implement, verify) each **append** their block
  to that same comment.
- Stage 6 **appends** the closing summary: verdict, branch, caveats. Its
  `**Outcome:**` line goes at the top instead, with the reason:
  `SKIPPED(no_longer_reproduces)`, never bare `SKIPPED`.
- **Same-run platform fallback (`PLATFORM_FALLBACK=true`):** the prior
  BMG attempt already folded its record under `<!-- agent:bmg-attempt -->`
  inside `$SESSION_COMMENT_ID`. Keep that `<details>` block intact,
  replace the top `**Status:**` line with the final authoritative
  `**Outcome:**` line, append the PVC stage blocks and ONE final
  `<!-- agent:summary -->`, and never create a second comment.

Edit in place by id — read the current body, append, PATCH it back:

```bash
gh api "/repos/$OWNER/$REPO/issues/comments/$SESSION_COMMENT_ID" \
  --jq .body > session_comment.md
cat next_block.md >> session_comment.md
gh api --method PATCH "/repos/$OWNER/$REPO/issues/comments/$SESSION_COMMENT_ID" \
  -F body=@session_comment.md
```

`--raw-field` would post the literal string `@session_comment.md` as the
comment; only `--field` reads the value from a file.

Keep the accumulating body under 65000 chars (the GitHub limit is 65536,
and a PATCH over it fails outright): if the diff in the implement block
would blow past it, include the key hunks only.

The comment is public and editing does not retract anything (edit history
stays visible), so it carries stage reports only — never raw command
output, environment, or credentials.

**Upstream issues and PRs go in backticks** — `` `pytorch/pytorch#197334` ``,
never a bare `pytorch/pytorch#197334`, a URL, or a markdown link. All three
render as a reference, which back-links the comment onto the upstream issue;
a code span is not linkified. Run and job log links are fine.

**References to issues in this repo stay bare** — write
intel/torch-xpu-ops#5476, not backticked. Here the back-link is wanted: it
is how a tracking issue you file gets found again.

The implement block shows the **diff** (`git diff --cached`, or the
key hunks), not a prose description of what changed — the analysis
already lives in the root-cause block above it.

### Collapse the stage blocks

Append each stage block **collapsed**, so the session comment reads as a
list of stage titles and the reader expands only the stage they care
about. Drop the block's own `##` heading line (the `<summary>` replaces
it) and keep the marker outside `<details>` so marker searches still
work:

```markdown
<!-- agent:root-cause -->

<details>
<summary><b>Root Cause</b></summary>

<the block body the stage produced, unchanged>

</details>
```

The blank line after `<summary>` and the one before `</details>` are
required — without them GitHub renders the tables and fenced diffs inside
as literal text.

The `<summary>` titles are **fixed strings** — use the table below
verbatim, do not reword them per run. The body keeps the shape defined by
the producing stage's own `## Output` template.

For re-run detection (Stage 0), locate the single session comment by
its `<!-- agent:session -->` marker; the per-stage `<!-- agent:<name> -->`
markers are sub-headings within that one comment.

Blocks in append order:

| Block within the session comment | `<summary>` title | Producing stage |
|---|---|---|
| `<!-- agent:session -->` | expanded, no `<details>` | `issue-handler` (Stage 1 intro line) |
| `<!-- agent:triage -->` | `Issue Triage` | `issue-handler` Stage 1 ([triage.md](triage.md)) |
| `<!-- agent:reproduce -->` | `Reproduce` | `issue-handler` Stage 2 ([reproduce.md](reproduce.md)) |
| `<!-- agent:root-cause -->` | `Root Cause` | `issue-handler` Stage 3 ([root-cause.md](root-cause.md)) |
| `<!-- agent:implement -->` | `Implement Result` | `issue-handler` Stage 4 ([implement.md](implement.md)) (diff, not prose) |
| `<!-- agent:verify -->` | `Verify` | `issue-handler` Stage 5 ([verify.md](verify.md)) |
| `<!-- agent:batch-fanout -->` | `Batch fan-out results` | `issue-handler` (batch runs only, skip-list or heterogeneous) |
| `<!-- agent:summary -->` | `Summary` | `issue-handler` (Stage 6 closing summary) |
| `<!-- agent:review -->` | `Review` | the `fix` workflow — the template a human fills in to review the fix |

This skill produces `batch-fanout` and `summary` itself, so it writes those
two collapsed directly — templates in `SKILL.md`, sign-off included.

### 4. Canonical section headings

Stage 1 (`triage.md`) lays out the skeleton headings; their
content is filled across later stages. Bug issues use exactly:
`Description, Reproducer, Error Log, Environment, Test Info, Root
Cause Analysis, Proposed Fix Strategy, Target Repository,
Additional Context` — where `Root Cause Analysis`, `Proposed Fix
Strategy`, and `Target Repository` are filled at Stage 3 (root
cause), not at Stage 1. Non-bug issues use: `Description,
Objective, Current Status`.

## Per-stage ownership summary

- **Stage 1** (`triage.md`) owns: the `<!-- agent:triage -->`
  report block (returned to the orchestrator, which fills the session
  comment with it); the `agent:status:DISCOVERED → TRIAGING`
  transition; section-heading skeleton.
- **Stage 2** (`reproduce.md`) owns: the `<!-- agent:reproduce -->`
  report block (returned to the orchestrator, which appends it to the
  session comment); the `refined_command` extracted for downstream
  stages; the `agent:status:REPRODUCING → TRIAGED` transition (via the
  orchestrator's reading of the reproduce verdict).
- **Stage 3** (`root-cause.md`) owns: the `<!-- agent:root-cause -->`
  report block (returned to the orchestrator, which appends it to the
  session comment); `Root Cause Analysis`, `Proposed
  Fix Strategy`, `Target Repository` sections filled in the issue
  body.
- **Stage 4** (`implement.md`) owns: the `<!-- agent:implement -->`
  report block — a **diff**, not prose — returned to the orchestrator,
  which appends it to the session comment.
- **Stage 5** (`verify.md`) owns: the `<!-- agent:verify -->` block.
- **Stage 6** (the orchestrator's own wrap-up) owns: advancing
  `agent:status` to the terminal value; final Action Items check; the
  `<!-- agent:summary -->` closing block appended to the session comment;
  in batch fan-out runs (Stage 1u), the `<!-- agent:batch-fanout -->`
  summary comment.

## Reset-between-entries recipe (batched fan-out)

Stage 1u fans out over independent entries. Each entry is a separate
sub-bug and can triage to a different `target_repo`, so a prior entry's
staged diff must not bleed into the next.

Capture the two independent base SHAs **once**, before entering the
loop:

```bash
pytorch_base=$(git -C $PYTORCH_DIR rev-parse HEAD)
xpu_ops_base=$(git -C $PYTORCH_DIR/third_party/torch-xpu-ops rev-parse HEAD)
```

Track them as two separate variables — a torch-xpu-ops fix bases off
`xpu_ops_base` while `pytorch_base` stays pinned for the pytorch tree,
and a pytorch fix does the reverse. Do not conflate them.

Reset **both** checkouts before each entry:

```bash
git -C $PYTORCH_DIR reset --hard $pytorch_base
git -C $PYTORCH_DIR clean -fdx
if [ -d "$PYTORCH_DIR/third_party/torch-xpu-ops/.git" ]; then
    git -C $PYTORCH_DIR/third_party/torch-xpu-ops reset --hard $xpu_ops_base
    git -C $PYTORCH_DIR/third_party/torch-xpu-ops clean -fdx
fi
```

Loop bound inside a single entry (Stage 4 <-> Stage 5 retry):
**maximum 3 fix attempts**, matching the legacy pipeline's
`max_agent_attempts`. On attempts exhausted, record
`NEEDS_HUMAN(reason=attempts_exhausted)` for that entry and continue;
do not abort the whole loop on any single entry's failure.

## Re-run gate (pipeline mode)

`agent:active` issues get re-triggered often. The orchestrator's Stage 0
decides first-run vs re-run using two comment queries, shared here so the
"who is the bot" and "what counts as new" rules stay in one place:

- **Last agent comment timestamp** — the most recent comment whose body
  matches `<!-- agent:`. Empty → first run (run the full pipeline).
- **New human feedback** — any comment authored by a login other than
  the bot account (`$BOT_LOGIN`, the author of the `agent:*` comments)
  **and** created after the last agent comment. Its presence makes the
  run a **human-feedback re-run**: read the feedback verbatim and
  prepend it to the failure description handed to Stage 3 (`root-cause.md`)
  (no new stage input — Stage 3 already takes a free-form description),
  then run the full pipeline (no skip fast-paths). Human feedback
  outranks any cached verdict.

When there is no new human feedback, it is a **bare re-run**: run only
Stage 1 (triage) + Stage 2 (reproduce), then lean on Stage 3 (`root-cause.md`)'s
`<!-- agent:root-cause -->` `analyzed_sha` fast-path — if reproduce is
identical and `target_repo` HEAD sha equals the recorded `analyzed_sha`,
Stage 3 re-emits the prior verdict and the orchestrator stops. Reproduce
differing, or the sha having moved, resumes the pipeline from Stage 3.
This is the only cross-run "skip redundant work" mechanism; it reuses
Stage 3's existing sha check rather than adding orchestrator-side caching.
