#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Select the initial XPU runner platform (bmg or pvc) for `@torchxpubot fix`.

Pure Python stdlib so `parse-command` on `ubuntu-latest` can run it with zero
install overhead. Inspects the issue / triggering comment, linked
`pytorch/pytorch` issues, and linked PyTorch Actions CI job metadata to decide:

  - `platform`: "bmg" | "pvc"
  - `pvc_fallback_allowed`: whether a non-reproducing BMG run should
    automatically continue on PVC within the same workflow run
  - `reason`: concise explanation surfaced in the session comment
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request

DEFAULT_LABELS_JSON = ".claude/skills/label-issue/reference/labels.json"

# Fallback hardware keyword map used only when labels.json is unavailable.
_FALLBACK_HW_KEYWORDS = {
    "PVC": [
        "ponte vecchio",
        "data center gpu max",
        "gpu max 1550",
        "gpu max 1100",
        "max 1550",
        "max 1100",
        "pvc",
        "0x0bd5",
        "0x0bd6",
        "0x0bd9",
        "0x0bda",
        "0x0bdb",
    ],
    "BMG": [
        "battlemage",
        "arc pro b60",
        "arc pro b70",
        "b580",
        "b570",
        "b60",
        "b70",
        "bmg",
        "0xe20b",
        "0xe20c",
        "0xe223",
    ],
    "ARC": ["alchemist", "a770", "a750", "a380", "arc a", "arc graphics"],
    "ARL": ["arrow lake", "arl"],
    "LNL": ["lunar lake", "lnl"],
    "MTL": ["meteor lake", "mtl"],
    "CRI": ["crescent island", "cri"],
    "PTL": ["panther lake", "ptl"],
}

# Bare numeric model IDs in labels.json (e.g. "1550", "1100") collide with
# shapes and line numbers in free-form logs; require explicit model context.
_UNSAFE_BARE_KEYWORDS = frozenset({"1550", "1100", "arc"})

# Extra BMG Pro card tokens not always listed in labels.json. Leave CI runner
# labels (`linux.idc.xpu`, `linux.client.xpu`, `pvc_card`, `bmg_card`) to
# `classify_ci_job` so pasting a `linux.idc.xpu` job name in an ordinary bug
# still goes through the 6b/6c PVC-sensitivity split instead of skipping BMG.
_EXTRA_HW_KEYWORDS = {
    "PVC": [],
    "BMG": ["arc pro b60", "arc pro b70", "b60", "b70"],
}

_UPSTREAM_ISSUE_RE = re.compile(
    r"(?:https://github\.com/pytorch/pytorch/issues/|pytorch/pytorch#)(\d+)"
)
_PYTORCH_JOB_RE = re.compile(
    r"https://github\.com/pytorch/pytorch/actions/runs/\d+/job/(\d+)"
)
_BRACKET_TAG_RE = re.compile(r"\[([^\[\]]{1,32})\]")

# Strip bot/CLI boilerplate lines so `--on bmg|pvc` or `TORCH_XPU_ARCH_LIST`
# never triggers a false hardware match.
_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:@torchxpubot\b|>\s*\*\*Environment\b|TORCH_XPU_ARCH_LIST\b)",
    re.I,
)

# Signals indicating a `linux.idc.xpu` (PVC) PyTorch CI failure is likely
# sensitive to PVC's hardware characteristics (high VRAM, native FP64,
# multi-GPU/XCCL, or PVC driver/compiler behavior).
# Use `(?<![a-z0-9])...(?![a-z0-9])` rather than `\b` so snake_case pytest
# names like `test_split_reduction_with_int64_size_xpu` match cleanly.
_PVC_SENSITIVE_PATTERNS = [
    ("oom/memory", re.compile(
        r"(?<![a-z0-9])(?:out of memory|xpu oom|oom|peak_memory|memory_usage|large_tensor|"
        r"int64_size|mem_get_info|max_memory_allocated)(?![a-z0-9])",
        re.I,
    )),
    ("fp64/double", re.compile(
        r"(?<![a-z0-9])(?:float64|complex128|fp64|torch\.double|torch\.float64)(?![a-z0-9])",
        re.I,
    )),
    ("distributed/xccl", re.compile(
        r"(?<![a-z0-9])(?:xccl|c10d|processgroup|symm_mem|all_reduce|allreduce|all_gather|"
        r"allgather|multigpu|multi-gpu|world_size)(?![a-z0-9])",
        re.I,
    )),
    ("driver/igc", re.compile(
        r"(?<![a-z0-9])(?:device_lost|out_of_resources|ze_result_error|ur_result_error|"
        r"illegal instruction|igc)(?![a-z0-9])",
        re.I,
    )),
]

_CONTRAST_FAIL_ONLY_RE = re.compile(
    r"\b(?:only(?:\s+(?:fails?|reproduces?|occurs?|happens?|on))?"
    r"|fails?\s+only\s+on|reproduces?\s+only\s+on)\s+(?:a\s+|an\s+|the\s+)?(pvc|bmg)\b"
    r"|\b(pvc|bmg)[-\s]+only\b",
    re.I,
)
_CONTRAST_PAIR_RE = re.compile(
    r"\b(?:pass(?:es|ed|ing)?|works?|worked|ok|green)\s+on\s+(?:a\s+|an\s+|the\s+)?(pvc|bmg)\b"
    r"[^.\n]{0,80}\b(?:fail(?:s|ed|ing)?|broken|reproduces?|oom|crash(?:es|ed)?|hangs?)\s+on\s+(?:a\s+|an\s+|the\s+)?(pvc|bmg)\b",
    re.I,
)
_CONTRAST_PAIR_REV_RE = re.compile(
    r"\b(?:fail(?:s|ed|ing)?|broken|reproduces?|oom|crash(?:es|ed)?|hangs?)\s+on\s+(?:a\s+|an\s+|the\s+)?(pvc|bmg)\b"
    r"[^.\n]{0,80}\b(?:pass(?:es|ed|ing)?|works?|worked|ok|green)\s+on\s+(?:a\s+|an\s+|the\s+)?(pvc|bmg)\b",
    re.I,
)


def load_hw_keywords(labels_json_path=None):
    """Load hardware code -> keyword list from labels.json with safe fallback."""
    path = labels_json_path or DEFAULT_LABELS_JSON
    kw_map = {}
    if path and os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            for entry in data.get("categories", {}).get("hw", {}).get("labels", []):
                code = str(entry.get("code", "")).upper()
                if not code:
                    continue
                kws = [
                    k.lower()
                    for k in entry.get("keywords", [])
                    if k and k.lower() not in _UNSAFE_BARE_KEYWORDS
                ]
                kw_map[code] = kws
        except (OSError, json.JSONDecodeError):
            kw_map = {}

    if not kw_map:
        kw_map = {code: list(kws) for code, kws in _FALLBACK_HW_KEYWORDS.items()}

    for code, extras in _EXTRA_HW_KEYWORDS.items():
        existing = kw_map.setdefault(code, [])
        for kw in extras:
            if kw not in existing:
                existing.append(kw)
    return kw_map


def _keyword_matches(text_lower, keyword):
    """Match multi-word/delimited keywords by substring and short codes by whole word."""
    if " " in keyword or "_" in keyword or "." in keyword:
        return keyword in text_lower
    return re.search(rf"(?<![a-z0-9]){re.escape(keyword)}(?![a-z0-9])", text_lower) is not None


def _strip_boilerplate(text):
    if not text:
        return ""
    return "\n".join(
        line for line in text.splitlines() if not _BOILERPLATE_LINE_RE.match(line)
    )


def detect_hw_in_text(text, hw_keywords):
    """Return ordered list of hardware codes matched in `text`."""
    cleaned = _strip_boilerplate(text).lower()
    if not cleaned:
        return []
    matched = []
    for code, keywords in hw_keywords.items():
        if any(_keyword_matches(cleaned, kw) for kw in keywords):
            matched.append(code)
    return matched


def detect_title_tag(title, hw_keywords):
    """Detect an explicit bracketed platform tag like `[PVC]`, `[BMG]`, `[PTL]`, `[Win]`."""
    if not title:
        return None, None
    tags = [m.group(1).strip().lower() for m in _BRACKET_TAG_RE.finditer(title)]
    for tag in tags:
        if tag in ("win", "windows", "win32", "wsl"):
            return "os", tag.upper()
        for code, keywords in hw_keywords.items():
            if tag == code.lower() or any(tag == kw for kw in keywords):
                return "hw", code
    return None, None


def detect_contrast_platform(text):
    """Detect explicit single-platform or two-platform contrast statements.

    When two platforms disagree ("passes on BMG, fails on PVC"), return the
    FAILING platform.
    """
    cleaned = _strip_boilerplate(text)
    if not cleaned:
        return None, None
    m = _CONTRAST_PAIR_RE.search(cleaned)
    if m and m.group(1).lower() != m.group(2).lower():
        return m.group(2).lower(), m.group(0).strip()
    m = _CONTRAST_PAIR_REV_RE.search(cleaned)
    if m and m.group(1).lower() != m.group(2).lower():
        return m.group(1).lower(), m.group(0).strip()
    m = _CONTRAST_FAIL_ONLY_RE.search(cleaned)
    if m:
        plat = (m.group(1) or m.group(2)).lower()
        return plat, m.group(0).strip()
    return None, None


def detect_pvc_sensitive_signal(text):
    """Return the first PVC-sensitive signal name matched in `text`, or None."""
    cleaned = _strip_boilerplate(text)
    if not cleaned:
        return None
    for name, pattern in _PVC_SENSITIVE_PATTERNS:
        if pattern.search(cleaned):
            return name
    # Large GiB allocation numbers (>= 20 GiB) exceed typical single BMG VRAM.
    for m in re.finditer(r"\b(\d+(?:\.\d+)?)\s*(?:GiB|GB)\b", cleaned, re.I):
        try:
            if float(m.group(1)) >= 20.0:
                return f"large-memory ({m.group(0)})"
        except ValueError:
            continue
    return None


def classify_ci_job(job_data):
    """Classify a PyTorch Actions job dict into 'pvc' | 'bmg' | 'windows' | 'unknown'."""
    labels = [str(x).lower() for x in (job_data.get("labels") or [])]
    name = str(job_data.get("name") or "").lower()
    runner = str(job_data.get("runner_name") or "").lower()

    if (
        any("linux.idc.xpu" in lb for lb in labels)
        or "linux.idc.xpu" in name
        or "_pvc_" in runner
        or "pvc_card" in runner
    ):
        return "pvc"
    if (
        any("linux.client.xpu" in lb for lb in labels)
        or "linux.client.xpu" in name
        or "-client" in name
        or "_bmg_" in runner
        or "bmg_card" in runner
    ):
        return "bmg"
    if any("windows" in lb for lb in labels) or name.startswith("win-"):
        return "windows"
    return "unknown"


def extract_upstream_issues(text, limit=5):
    seen = []
    for num in _UPSTREAM_ISSUE_RE.findall(text or ""):
        if num not in seen:
            seen.append(num)
            if len(seen) >= limit:
                break
    return seen


def extract_pytorch_job_ids(text, limit=5):
    seen = []
    for jid in _PYTORCH_JOB_RE.findall(text or ""):
        if jid not in seen:
            seen.append(jid)
            if len(seen) >= limit:
                break
    return seen


def github_get(path, token=""):
    """GET a GitHub REST API path, returning decoded JSON or None on error.

    If a repo-scoped token (e.g. a fine-grained PAT scoped to intel/torch-xpu-ops)
    returns HTTP 401/403 for a public cross-repo resource like pytorch/pytorch,
    retry once unauthenticated before failing open.
    """
    base_headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "torchxpubot-platform-selector",
    }
    url = "https://api.github.com" + path

    def _fetch(use_token):
        headers = dict(base_headers)
        if use_token:
            headers["Authorization"] = f"Bearer {use_token}"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.load(resp)

    try:
        return _fetch(token)
    except urllib.error.HTTPError as exc:
        if token and exc.code in (401, 403):
            try:
                return _fetch("")
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as retry_exc:
                print(f"warning: GitHub API {path} failed (unauth retry): {retry_exc}", file=sys.stderr)
                return None
        print(f"warning: GitHub API {path} failed: {exc}", file=sys.stderr)
        return None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"warning: GitHub API {path} failed: {exc}", file=sys.stderr)
        return None


def decide_platform(
    *,
    requested_platform="auto",
    local_labels=None,
    local_title="",
    local_text="",
    upstream_texts=None,
    ci_jobs=None,
    hw_keywords=None,
):
    """Pure decision function; separated from I/O for thorough unit testing."""
    req = (requested_platform or "auto").strip().lower()
    if req in ("bmg", "pvc"):
        return {
            "platform": req,
            "pvc_fallback_allowed": False,
            "reason": f"explicit --on {req}",
            "signals": [f"cli:--on {req}"],
        }

    kw_map = hw_keywords if hw_keywords is not None else load_hw_keywords()
    labels = [str(lb) for lb in (local_labels or [])]
    labels_lower = {lb.lower() for lb in labels}
    upstream_list = list(upstream_texts or [])
    jobs = list(ci_jobs or [])
    all_text = "\n\n".join(filter(None, [local_title, local_text, *upstream_list]))
    signals = []

    # Priority 1: Explicit hw:/os: labels on the local issue.
    has_pvc_label = "hw: pvc" in labels_lower
    has_bmg_label = "hw: bmg" in labels_lower
    if has_pvc_label and not has_bmg_label:
        return {
            "platform": "pvc",
            "pvc_fallback_allowed": False,
            "reason": "issue label `hw: PVC`",
            "signals": ["label:hw: PVC"],
        }
    if has_bmg_label and not has_pvc_label:
        return {
            "platform": "bmg",
            "pvc_fallback_allowed": False,
            "reason": "issue label `hw: BMG`",
            "signals": ["label:hw: BMG"],
        }
    other_hw_labels = [
        lb for lb in labels
        if (lb.lower().startswith("hw:") and lb.lower() not in ("hw: pvc", "hw: bmg"))
        or lb.lower() == "os: windows"
    ]
    if other_hw_labels and not has_pvc_label and not has_bmg_label:
        tag = ", ".join(other_hw_labels)
        return {
            "platform": "bmg",
            "pvc_fallback_allowed": False,
            "reason": f"non-BMG/PVC label ({tag}); running on BMG without PVC fallback",
            "signals": [f"label:{lb}" for lb in other_hw_labels],
        }

    # Priority 2: Explicit bracketed tag in local issue title (e.g. `[PVC]`, `[PTL]`).
    tag_kind, tag_code = detect_title_tag(local_title, kw_map)
    if tag_kind == "hw":
        if tag_code == "PVC":
            return {
                "platform": "pvc",
                "pvc_fallback_allowed": False,
                "reason": "title tag `[PVC]`",
                "signals": ["title_tag:PVC"],
            }
        if tag_code == "BMG":
            return {
                "platform": "bmg",
                "pvc_fallback_allowed": False,
                "reason": "title tag `[BMG]`",
                "signals": ["title_tag:BMG"],
            }
        return {
            "platform": "bmg",
            "pvc_fallback_allowed": False,
            "reason": f"non-BMG/PVC title tag `[{tag_code}]`; running on BMG without PVC fallback",
            "signals": [f"title_tag:{tag_code}"],
        }
    if tag_kind == "os":
        return {
            "platform": "bmg",
            "pvc_fallback_allowed": False,
            "reason": f"non-Linux title tag `[{tag_code}]`; running on BMG without PVC fallback",
            "signals": [f"title_tag:{tag_code}"],
        }

    # Priority 3: Explicit contrast or single-platform statement in issue text.
    contrast_plat, phrase = detect_contrast_platform(all_text)
    if contrast_plat in ("pvc", "bmg"):
        return {
            "platform": contrast_plat,
            "pvc_fallback_allowed": False,
            "reason": f"issue states failure is {contrast_plat.upper()}-specific (`{phrase}`)",
            "signals": [f"contrast:{contrast_plat}"],
        }

    # Priority 4: Hardware mentions / collect_env / runner hostnames in text.
    hw_hits = detect_hw_in_text(all_text, kw_map)
    if hw_hits:
        signals.extend(f"text_hw:{c}" for c in hw_hits)
        if "PVC" in hw_hits and "BMG" not in hw_hits:
            return {
                "platform": "pvc",
                "pvc_fallback_allowed": False,
                "reason": "PVC hardware mentioned in issue content",
                "signals": signals,
            }
        if "BMG" in hw_hits and "PVC" not in hw_hits:
            return {
                "platform": "bmg",
                "pvc_fallback_allowed": False,
                "reason": "BMG hardware mentioned in issue content",
                "signals": signals,
            }
        if "PVC" not in hw_hits and "BMG" not in hw_hits:
            other = ", ".join(hw_hits)
            return {
                "platform": "bmg",
                "pvc_fallback_allowed": False,
                "reason": f"non-BMG/PVC hardware mentioned ({other}); running on BMG without PVC fallback",
                "signals": signals,
            }

    # Priority 5: Linked PyTorch Actions CI job metadata.
    job_platforms = [j.get("platform", "unknown") for j in jobs if j.get("platform") != "unknown"]
    if job_platforms:
        signals.extend(f"ci_job:{p}" for p in dict.fromkeys(job_platforms))
        if all(p == "bmg" for p in job_platforms):
            return {
                "platform": "bmg",
                "pvc_fallback_allowed": False,
                "reason": "PyTorch CI job ran on BMG (`linux.client.xpu`)",
                "signals": signals,
            }
        if all(p == "windows" for p in job_platforms):
            return {
                "platform": "bmg",
                "pvc_fallback_allowed": False,
                "reason": "PyTorch CI job ran on Windows; running on BMG without PVC fallback",
                "signals": signals,
            }
        if "pvc" in job_platforms:
            sensitive = detect_pvc_sensitive_signal(all_text)
            if sensitive:
                signals.append(f"pvc_sensitive:{sensitive}")
                return {
                    "platform": "pvc",
                    "pvc_fallback_allowed": False,
                    "reason": f"PyTorch CI job ran on PVC (`linux.idc.xpu`) with PVC-sensitive signal ({sensitive})",
                    "signals": signals,
                }
            return {
                "platform": "bmg",
                "pvc_fallback_allowed": True,
                "reason": "PyTorch CI job ran on PVC (`linux.idc.xpu`); trying BMG first with auto PVC fallback",
                "signals": signals,
            }

    # Priority 6: No strong platform signal -> try BMG first, auto-fallback to PVC.
    return {
        "platform": "bmg",
        "pvc_fallback_allowed": True,
        "reason": "auto (no platform signal; trying BMG first with auto PVC fallback)",
        "signals": signals or ["default:auto"],
    }


def select_platform_from_github(
    *,
    repo,
    issue_number,
    comment_id="",
    requested_platform="auto",
    ci_tracking_issue=5272,
    labels_json_path=DEFAULT_LABELS_JSON,
    token="",
    api_get=github_get,
):
    """Fetch GitHub context for an issue/comment and decide the target platform."""
    req = (requested_platform or "auto").strip().lower()
    if req in ("bmg", "pvc"):
        res = decide_platform(requested_platform=req)
        res["upstream_issues"] = []
        res["ci_jobs"] = []
        return res

    hw_keywords = load_hw_keywords(labels_json_path)
    local_labels = []
    local_title = ""
    local_text = ""

    if int(issue_number) == int(ci_tracking_issue):
        # Tracking queue #5272: inspect ONLY the triggering comment (never the
        # issue body or older comments) to keep runs isolated.
        if comment_id:
            comment = api_get(f"/repos/{repo}/issues/comments/{comment_id}", token)
            if comment:
                local_text = comment.get("body") or ""
    else:
        issue = api_get(f"/repos/{repo}/issues/{issue_number}", token)
        if issue:
            local_title = issue.get("title") or ""
            local_text = issue.get("body") or ""
            local_labels = [lb.get("name", "") for lb in (issue.get("labels") or [])]
        if comment_id:
            comment = api_get(f"/repos/{repo}/issues/comments/{comment_id}", token)
            if comment and comment.get("body"):
                local_text = f"{local_text}\n\n{comment['body']}"

    # Short-circuit upstream API calls when local labels/title already decide.
    early = decide_platform(
        requested_platform="auto",
        local_labels=local_labels,
        local_title=local_title,
        hw_keywords=hw_keywords,
    )
    if early["signals"] and (
        early["signals"][0].startswith("label:") or early["signals"][0].startswith("title_tag:")
    ):
        early["upstream_issues"] = []
        early["ci_jobs"] = []
        return early

    upstream_nums = extract_upstream_issues(f"{local_title}\n{local_text}")
    upstream_texts = []
    job_ids = extract_pytorch_job_ids(local_text)

    for num in upstream_nums:
        up = api_get(f"/repos/pytorch/pytorch/issues/{num}", token)
        if not up:
            continue
        up_blob = f"{up.get('title') or ''}\n{up.get('body') or ''}"
        upstream_texts.append(up_blob)
        for jid in extract_pytorch_job_ids(up_blob):
            if jid not in job_ids and len(job_ids) < 5:
                job_ids.append(jid)

    ci_jobs = []
    for jid in job_ids[:5]:
        job = api_get(f"/repos/pytorch/pytorch/actions/jobs/{jid}", token)
        if not job:
            continue
        ci_jobs.append({
            "id": jid,
            "platform": classify_ci_job(job),
            "name": job.get("name") or "",
            "labels": job.get("labels") or [],
            "runner": job.get("runner_name") or "",
        })

    result = decide_platform(
        requested_platform="auto",
        local_labels=local_labels,
        local_title=local_title,
        local_text=local_text,
        upstream_texts=upstream_texts,
        ci_jobs=ci_jobs,
        hw_keywords=hw_keywords,
    )
    result["upstream_issues"] = [f"pytorch/pytorch#{n}" for n in upstream_nums]
    result["ci_jobs"] = ci_jobs
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--issue-number", required=True, type=int)
    parser.add_argument("--comment-id", default="")
    parser.add_argument("--requested-platform", default="auto")
    parser.add_argument("--ci-tracking-issue", default=5272, type=int)
    parser.add_argument("--labels-json", default=DEFAULT_LABELS_JSON)
    args = parser.parse_args()

    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    result = select_platform_from_github(
        repo=args.repo,
        issue_number=args.issue_number,
        comment_id=args.comment_id,
        requested_platform=args.requested_platform,
        ci_tracking_issue=args.ci_tracking_issue,
        labels_json_path=args.labels_json,
        token=token,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
