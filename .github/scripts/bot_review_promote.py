#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Bot review gate: move a PR from `in progress` to `ready for review`.

After JS confirms thread resolution, verify this run's successful `bot-review`
status on the PR head, standing bot requests and newer human change requests.

CI does not gate promotion: human reviewers judge CI. Comparing failures with
nightly could not tell flaky or crashed jobs from real regressions, so it held
back PRs with unrelated failures. Usage:

    bot_review_promote.py --repo intel/torch-xpu-ops --pr 123 \
        --sha SHA --status-id 456 --started-at 2026-11-20T07:00:00Z
"""

import argparse
import json
import re
import subprocess
import sys
import urllib.parse
from datetime import datetime

IN_PROGRESS, READY, OPT_OUT = "in progress", "ready for review", "no automated review"
STATUS_CONTEXT = "bot-review"
MAINTAINER_ROLES = {"triage", "write", "maintain", "admin"}
UNKNOWN_ROLE = "unknown"  # permission lookup failed
BOT_LOGINS = {"torchxpubot"}
MAX_REVIEWERS = 5  # from the description; the author picks them, keep it to a few


# --------------------------------------------------------------------------- #
# Pure decisions (unit tested)
# --------------------------------------------------------------------------- #

def reviewers_to_request(body, reviews, author):
    """Logins to ask once the PR is ready: the description's `Reviewers:` line
    plus anyone whose latest review still requests changes (to re-review)."""
    wanted = []
    for m in re.finditer(r"^\s*Reviewers?:(.*)$", body or "", re.I | re.M):
        for token in re.split(r"[\s,]+", m.group(1)):
            token = token.strip(".;")
            if re.fullmatch(r"@?[A-Za-z0-9][A-Za-z0-9-]*", token):  # teams (org/team) are skipped
                wanted.append(token.lstrip("@"))
    latest = {}
    for r in reviews:
        if r.get("user") and r["state"] != "COMMENTED":
            latest[r["user"]["login"]] = r["state"]
    wanted += [u for u, state in latest.items() if state == "CHANGES_REQUESTED"]
    out = []
    for u in wanted:
        if u != author and u not in BOT_LOGINS and u.lower() not in {o.lower() for o in out}:
            out.append(u)
    return out


LEGACY_BOT_REVIEW_RE = re.compile(r"^(?:> Replying to [^\n]+\n\n)?\*\*Bot review:")


def has_standing_bot_change_request(reviews):
    """Whether any automated bot review still stands as CHANGES_REQUESTED."""
    return any(
        (r.get("user") or {}).get("login") in BOT_LOGINS
        and r.get("state") == "CHANGES_REQUESTED"
        and ("<!-- bot:review -->" in (r.get("body") or "") or LEGACY_BOT_REVIEW_RE.match(r.get("body") or ""))
        for r in reviews
    )


# --------------------------------------------------------------------------- #
# GitHub I/O
# --------------------------------------------------------------------------- #

def gh(*args, check=True):
    r = subprocess.run(["gh", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit(f"gh {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def api(path):
    return json.loads(gh("api", path))


def api_items(path, jq=".[]"):
    out = gh("api", "--paginate", path, "--jq", jq)
    return [json.loads(line) for line in out.splitlines() if line.strip()]


class Repo:
    def __init__(self, name):
        self.name = name

    def role(self, login):
        r = subprocess.run(["gh", "api", f"repos/{self.name}/collaborators/{login}/permission",
                            "--jq", ".role_name"], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else UNKNOWN_ROLE


def request_reviewers(repo, pr, reviews=None):
    """Ask reviewers now that the PR is ready; only collaborators who can review."""
    if reviews is None:
        reviews = api_items(f"repos/{repo.name}/pulls/{pr['number']}/reviews?per_page=100")
    candidates = reviewers_to_request(pr.get("body"), reviews, pr["user"]["login"])
    logins = [u for u in candidates[:MAX_REVIEWERS] if repo.role(u) in MAINTAINER_ROLES]
    if logins:
        gh("api", f"repos/{repo.name}/pulls/{pr['number']}/requested_reviewers",
           *[arg for u in logins for arg in ("-f", f"reviewers[]={u}")], check=False)
    return logins


def comment_once(repo, pr, sha, kind, body):
    # Marker last: a bot command in `body` must start the comment.
    marker = f"<!-- bot-review-promote:{kind}:{sha} -->"
    existing = api_items(f"repos/{repo.name}/issues/{pr}/comments?per_page=100")
    if any(marker in (c.get("body") or "") for c in existing):
        return
    gh("api", f"repos/{repo.name}/issues/{pr}/comments", "-f", f"body={body}\n{marker}")


def promote(repo, pr_number, sha, status_id, started_at):
    pull = f"repos/{repo.name}/pulls/{pr_number}"
    pr = api(pull)
    if pr["head"]["sha"] != sha:
        print("PR head changed; skipping promotion")
        return
    labels = {label["name"] for label in pr["labels"]}
    if pr["state"] != "open" or pr["draft"] or IN_PROGRESS not in labels or labels & {READY, OPT_OUT}:
        print("not an `in progress` PR in the gate; nothing to do")
        return
    # The combined status holds the latest status per context.
    status = next((s for s in api(f"repos/{repo.name}/commits/{sha}/status")["statuses"]
                   if s["context"] == STATUS_CONTEXT), None)
    if not status or status["state"] != "success" or status.get("id") != status_id:
        print(f"bot-review status {status_id} is not the current success on {sha}")
        return
    reviews = api_items(f"{pull}/reviews?per_page=100")
    if has_standing_bot_change_request(reviews):
        sys.exit("automated bot change request still stands; refusing to promote")
    start = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
    for review in reviews:
        user = review.get("user") or {}
        if (review["state"] == "CHANGES_REQUESTED" and user.get("login") not in BOT_LOGINS
                and user.get("type") != "Bot"
                and datetime.fromisoformat(review["submitted_at"].replace("Z", "+00:00")) > start):
            print("human requested changes after review started; skipping promotion")
            return

    live = api(pull)
    labels = {label["name"] for label in live["labels"]}
    if (live["head"]["sha"] != sha or live["state"] != "open" or live["draft"]
            or IN_PROGRESS not in labels or labels & {READY, OPT_OUT}):
        print("PR head or review state changed before promotion")
        return
    path = f"repos/{repo.name}/issues/{pr_number}/labels"
    gh("api", path, "-f", f"labels[]={READY}")
    # Label writes cannot be conditional on the head. Undo an unverified swap.
    removed = confirmed = False
    try:
        gh("api", "-X", "DELETE", f"{path}/{urllib.parse.quote(IN_PROGRESS)}")
        removed = True
        confirmed = api(pull)["head"]["sha"] == sha
        if not confirmed:
            print("PR head changed during promotion; restoring labels")
            return
    finally:
        if not confirmed:
            gh("api", "-X", "DELETE", f"{path}/{urllib.parse.quote(READY)}")
            if removed:
                gh("api", path, "-f", f"labels[]={IN_PROGRESS}")
    asked = request_reviewers(repo, pr, reviews)
    note = f" Requested review from {', '.join('@' + u for u in asked)}." if asked else ""
    comment_once(repo, pr_number, sha, "promoted",
                 f"Bot review passed: moved to `{READY}` for maintainers.{note}")
    print("promoted")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--pr", type=int, required=True)
    parser.add_argument("--sha")
    parser.add_argument("--status-id", type=int)
    parser.add_argument("--started-at")
    parser.add_argument("--request-reviewers", action="store_true",
                        help="only request reviewers (for PRs promoted by the opt-out label)")
    args = parser.parse_args()
    repo = Repo(args.repo)
    if args.request_reviewers:
        print(request_reviewers(repo, api(f"repos/{repo.name}/pulls/{args.pr}")))
    else:
        if not (args.sha and args.status_id and args.started_at):
            parser.error("promotion requires --sha, --status-id and --started-at")
        promote(repo, args.pr, args.sha, args.status_id, args.started_at)


if __name__ == "__main__":
    main()
