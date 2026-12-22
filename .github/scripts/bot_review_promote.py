#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Bot review gate: move a PR from `in progress` to `ready for review`.

Promotes once the bot review passed on the PR's head commit (`bot-review`
commit status is success) and no automated bot change request still stands.

CI does not gate promotion: human reviewers judge CI. Comparing failures with
nightly could not tell flaky or crashed jobs from real regressions, so it held
back PRs with unrelated failures. Usage:

    bot_review_promote.py --repo intel/torch-xpu-ops --pr 123
"""

import argparse
import json
import re
import subprocess
import sys
import urllib.parse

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


def has_standing_bot_change_request(reviews):
    """Whether any automated bot review still stands as CHANGES_REQUESTED."""
    return any(
        (r.get("user") or {}).get("login") in BOT_LOGINS
        and r.get("state") == "CHANGES_REQUESTED"
        and "<!-- bot:review -->" in (r.get("body") or "")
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


def promote(repo, pr_number):
    pr = api(f"repos/{repo.name}/pulls/{pr_number}")
    labels = {label["name"] for label in pr["labels"]}
    if pr["state"] != "open" or pr["draft"] or IN_PROGRESS not in labels or labels & {READY, OPT_OUT}:
        print("not an `in progress` PR in the gate; nothing to do")
        return
    sha = pr["head"]["sha"]
    # The combined status holds the latest status per context.
    status = next((s for s in api(f"repos/{repo.name}/commits/{sha}/status")["statuses"]
                   if s["context"] == STATUS_CONTEXT), None)
    if not status or status["state"] != "success":
        print(f"bot review has not passed on {sha}")
        return
    reviews = api_items(f"repos/{repo.name}/pulls/{pr_number}/reviews?per_page=100")
    if has_standing_bot_change_request(reviews):
        sys.exit("automated bot change request still stands; refusing to promote")
    gh("api", f"repos/{repo.name}/issues/{pr_number}/labels", "-f", f"labels[]={READY}")
    gh("api", "-X", "DELETE",
       f"repos/{repo.name}/issues/{pr_number}/labels/{urllib.parse.quote(IN_PROGRESS)}", check=False)
    asked = request_reviewers(repo, pr, reviews)
    note = f" Requested review from {', '.join('@' + u for u in asked)}." if asked else ""
    comment_once(repo, pr_number, sha, "promoted",
                 f"Bot review passed: moved to `{READY}` for maintainers.{note}")
    print("promoted")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--pr", type=int, required=True)
    parser.add_argument("--request-reviewers", action="store_true",
                        help="only request reviewers (for PRs promoted by the opt-out label)")
    args = parser.parse_args()
    repo = Repo(args.repo)
    if args.request_reviewers:
        print(request_reviewers(repo, api(f"repos/{repo.name}/pulls/{args.pr}")))
    else:
        promote(repo, args.pr)


if __name__ == "__main__":
    main()
