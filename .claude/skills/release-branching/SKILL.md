---
name: release-branching
description: >
  Use when setting up a new torch-xpu-ops release branch corresponding to a
  PyTorch release. Covers branch creation, release tracker issue, workflow
  default changes PR, and tracker comment.
---

# XPU Release Branching

Set up torch-xpu-ops for a new PyTorch release cycle: create the release
branch, open the tracker issue, submit the workflow-defaults PR, and post
the initial tracker comment.

Since 2.16, PyTorch release branches consume the torch-xpu-ops release
branch directly: `third_party/xpu.txt` on PyTorch `release/X.Y` contains
`release/X.Y` instead of a SHA, so hotfixes merged into the torch-xpu-ops
release branch need no PyTorch pin-update PR. See
https://github.com/pytorch/pytorch/issues/202621.

**Invocation:** `/release-branching release/X.Y`

## Terminology

Given `release/2.12`:
- `BRANCH` = `release/2.12`
- `MAJOR_MINOR` = `2.12`
- `VERSION` = `v.2.12.0`

## Step 1 — Verify PyTorch Release Branch

Confirm the pytorch release branch exists and locate the release tracker
issue:

```bash
# Branch must exist
gh api repos/pytorch/pytorch/branches/release/MAJOR_MINOR --jq '.name'

# Find the pytorch release tracker issue
gh issue list -R pytorch/pytorch -s all \
  --search "[v.MAJOR_MINOR.0] Release Tracker in:title" \
  --json number,title,url -L 1
```

Read the pytorch release tracker issue body to extract:
- **Phase 1 deadline** (e.g. "until 27/4/26")
- **Phase 2 start** (e.g. "after 27/4/26")

These dates are needed for the torch-xpu-ops tracker issue.

## Step 2 — Create torch-xpu-ops Release Branch

The torch-xpu-ops release branch must start from the XPU pin recorded at
the PyTorch branch cut. It may already exist (created by the release team,
or a retry after a partial failure); if so, skip creation and only verify.

```bash
gh api repos/intel/torch-xpu-ops/branches/release/MAJOR_MINOR --jq '.commit.sha'
```

Otherwise, find the pin. On PyTorch `release/MAJOR_MINOR`, `xpu.txt` is
either a SHA (old process) or `release/MAJOR_MINOR` (new process). In the
latter case, read `xpu.txt` at the branch-cut commit, i.e. the merge base
of `release/MAJOR_MINOR` and `main`:

```bash
read_pin() {
  gh api "repos/pytorch/pytorch/contents/third_party/xpu.txt?ref=$1" \
    --jq '.content' | base64 -d | tr -d '[:space:]'
}
PINNED=$(read_pin release/MAJOR_MINOR)
if [[ ! "$PINNED" =~ ^[0-9a-f]{40}$ ]]; then
  CUT=$(gh api repos/pytorch/pytorch/compare/main...release/MAJOR_MINOR \
    --jq '.merge_base_commit.sha')
  PINNED=$(read_pin "$CUT")
fi
echo "$PINNED"   # must be a 40-char SHA; stop and ask if not

gh api repos/intel/torch-xpu-ops/git/refs \
  -f ref=refs/heads/release/MAJOR_MINOR -f sha="$PINNED"
```

Verify the branch was created:
```bash
gh api repos/intel/torch-xpu-ops/branches/release/MAJOR_MINOR --jq '.name'
```

## Step 3 — Create Release Tracker Issue

Create a milestone `PTMAJOR_MINOR` in torch-xpu-ops if it does not exist yet:

```bash
# Check if milestone exists (open or closed); create if not
[ -n "$(gh api "repos/intel/torch-xpu-ops/milestones?state=all&per_page=100" \
  --jq '.[] | select(.title == "PTMAJOR_MINOR") | .title')" ] \
  || gh api repos/intel/torch-xpu-ops/milestones -f title="PTMAJOR_MINOR" -f state=open
```

Open the tracker issue with this exact body template:

```
Title: [VERSION] Release Tracker
Milestone: PTMAJOR_MINOR
```

**Issue body** (replace placeholders):

```markdown
We cut a [release branch](https://github.com/intel/torch-xpu-ops/tree/BRANCH) for the MAJOR_MINOR.0 release.

Our plan from this point is roughly:

- Phase 1 (until <PHASE1_DEADLINE>): work on finalizing the release branch

- Phase 2 (after <PHASE2_START>): perform extended integration/stability/performance testing based on Release Candidate builds.

This issue is for tracking cherry-picks to the release branch.

Refer <PYTORCH_TRACKER_URL>
```

Where:
- `<PHASE1_DEADLINE>` / `<PHASE2_START>` come from the pytorch tracker (Step 1)
- `<PYTORCH_TRACKER_URL>` is `https://github.com/pytorch/pytorch/issues/<NUMBER>`

```bash
gh issue create -R intel/torch-xpu-ops \
  --title "[VERSION] Release Tracker" \
  --milestone "PTMAJOR_MINOR" \
  --body "$(cat <<'EOF'
<body from template above>
EOF
)"
```

Record the created issue number for Step 5.

## Step 4 — Create Release-Only Changes PR

This PR changes the default branch parameters in workflow files from `main`
to `BRANCH`.

### 4a. Create a working branch

```bash
git fetch origin BRANCH
git checkout -b release_MAJOR_MINOR_change origin/BRANCH
```

(Branch naming convention: `release_X.Y_change`, e.g. `release_2.12_change`)

### 4b. Edit workflow files

The set of workflows changes over time, so find them instead of relying on
a fixed list:

```bash
grep -rn -A3 -E "^      (pytorch|torch_xpu_ops):" .github/workflows/ | grep "default:"
```

Rules:
- Every `pytorch` input with `default: 'main'` -> `'BRANCH'`.
- `torch_xpu_ops` inputs with `default: 'main'` -> `'BRANCH'`.
- Leave `torch_xpu_ops` inputs with `default: 'pinned'` unchanged: with
  `pytorch` on `BRANCH`, `pinned` already resolves to `BRANCH` via `xpu.txt`.
- If a `description` says `main by default`, change it to `BRANCH by default`.

Example:

```yaml
# Before
      pytorch:
        ...
        default: 'main'
        description: Pytorch main by default, ...
      torch_xpu_ops:
        ...
        default: 'main'
        description: Torch-xpu-ops main by default, ...

# After
      pytorch:
        ...
        default: 'BRANCH'
        description: Pytorch BRANCH by default, ...
      torch_xpu_ops:
        ...
        default: 'BRANCH'
        description: Torch-xpu-ops BRANCH by default, ...
```

Do not touch any other fields. Check with `git diff` that only `default:`
and `description:` lines changed.

### 4c. Commit and push

```bash
git add .github/workflows
git commit -m "[RELEASE MAJOR_MINOR] Release only changes"
git push origin release_MAJOR_MINOR_change
```

### 4d. Open the PR

```bash
gh pr create -R intel/torch-xpu-ops \
  --base BRANCH \
  --head release_MAJOR_MINOR_change \
  --title "[RELEASE MAJOR_MINOR] Release only changes" \
  --body ""
```

No description body is needed (`--body ""` is required when non-interactive).

## Step 5 — Comment on Release Tracker Issue

Post the cherry-pick tracking comment on the torch-xpu-ops tracker issue
created in Step 3:

```bash
gh issue comment <ISSUE_NUMBER> -R intel/torch-xpu-ops --body "$(cat <<'EOF'
Link to landed trunk PR (if applicable):
* NA

Link to release branch PR:
* <PR_URL>

Criteria Category:
* Release only changes
EOF
)"
```

Where `<PR_URL>` is the URL from Step 4d.

## Checklist

- [ ] PyTorch release branch exists and tracker issue located
- [ ] torch-xpu-ops release branch exists at the branch-cut XPU pin
- [ ] Release tracker issue created with correct milestone and dates
- [ ] Workflow defaults PR opened against release branch
- [ ] Tracker comment posted with PR link
