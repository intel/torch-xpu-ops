#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Decide BMG -> PVC fallback and merge unified artifacts across attempts.

Subcommands:
  decide  Run at the end of a BMG fix attempt (after patch export & redaction).
          Emits JSON describing whether the same workflow run should continue
          on PVC (`needs_pvc_fallback`), stages a compact handoff bundle for
          `fix-pvc`, and optionally writes the folded transitional session
          comment body so both attempts stay inside ONE comment.
  merge   Run at the end of `fix-pvc` (after patch export & redaction) to fold
          any BMG carryover patches, fix_result JSONs, batch_summary.json, and
          transcripts together so the workflow run publishes ONE clean set of
          canonical artifacts (`patch`, `result`, `transcript`).
"""

import argparse
import glob
import json
import os
import re
import shutil
import sys

_BATCH_RETRYABLE_OUTCOMES = frozenset({
    "ALREADY_FIXED",
    "STALE_SKIP",
    "UNVERIFIED",
    "NOT_REPRODUCED",
    "CANNOT_VERIFY",
})
_BATCH_RETRYABLE_NEEDS_HUMAN_REASONS = frozenset({
    "cannot_verify",
    "not_reproduced",
})

_OUTCOME_LINE_RE = re.compile(r"\*\*Outcome:\*\*\s*(.+)", re.I)

# Single-bug terminal outcomes that must NOT trigger PVC fallback.
_NON_RETRYABLE_RE = re.compile(
    r"IMPLEMENTING\s*\(\s*fix_verified\s*\)"
    r"|SKIPPED\s*\(\s*(?:reason\s*=\s*)?nonbug\s*\)"
    r"|NEEDS_HUMAN\s*\(\s*(?:reason\s*=\s*)?(?:reproduction_missing|no_reproducer|attempts_exhausted|no_registered_domain)\s*\)"
    r"|\bNO_REPRODUCER\b",
    re.I,
)

# Single-bug terminal outcomes that indicate BMG failed to reproduce or verify.
_RETRYABLE_RE = re.compile(
    r"SKIPPED\s*\(\s*(?:reason\s*=\s*)?no_longer_reproduces\s*\)"
    r"|NEEDS_HUMAN\s*\(\s*(?:reason\s*=\s*)?cannot_verify\s*\)"
    r"|\bNOT_REPRODUCED\b"
    r"|\bCANNOT_VERIFY\b",
    re.I,
)

_MAX_FOLDED_BMG_CHARS = 18000


def _read_final_result_event(execution_file):
    if not execution_file or not os.path.isfile(execution_file):
        return None
    try:
        with open(execution_file, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, list):
        return None
    results = [e for e in data if isinstance(e, dict) and e.get("type") == "result"]
    return results[-1] if results else None


def _has_passed_fix_result(agent_space):
    if not agent_space or not os.path.isdir(agent_space):
        return False
    for path in sorted(glob.glob(os.path.join(agent_space, "fix_result*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if str(data.get("verdict", "")).upper() == "PASSED":
                return True
        except (OSError, json.JSONDecodeError):
            continue
    return False


def _extract_outcome_text(session_comment, result_text):
    """Return the most authoritative outcome snippet (comment Outcome line first)."""
    if session_comment:
        m = _OUTCOME_LINE_RE.search(session_comment)
        if m:
            return m.group(1).strip()
    if result_text:
        m = _OUTCOME_LINE_RE.search(result_text)
        if m:
            return m.group(1).strip()
    return "\n".join(filter(None, [session_comment, result_text]))


def _is_retryable_batch_item(item):
    outcome = str(item.get("outcome", "")).strip().upper()
    if outcome in _BATCH_RETRYABLE_OUTCOMES:
        return True
    if outcome == "NEEDS_HUMAN":
        reason = str(item.get("reason", "")).strip().lower()
        if reason in _BATCH_RETRYABLE_NEEDS_HUMAN_REASONS:
            return True
    return False


def _dir_has_files(path):
    if not path or not os.path.isdir(path):
        return False
    for _, _, files in os.walk(path):
        if files:
            return True
    return False


def _copy_tree_contents(src, dst, *, overwrite=True):
    """Recursively copy files from `src` into `dst`."""
    if not src or not os.path.isdir(src):
        return
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        target_dir = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(target_dir, exist_ok=True)
        for fname in files:
            s = os.path.join(root, fname)
            d = os.path.join(target_dir, fname)
            if overwrite or not os.path.exists(d):
                shutil.copy2(s, d)


def _copy_non_conflicting_patch_dirs(src, dst):
    """Copy per-branch patch dirs from `src` into `dst`, skipping dirs PVC already populated."""
    if not src or not os.path.isdir(src):
        return
    for root, _, files in os.walk(src):
        if not files:
            continue
        rel = os.path.relpath(root, src)
        target_dir = dst if rel == "." else os.path.join(dst, rel)
        # Never mix BMG and PVC patch files inside the same branch directory.
        if os.path.isdir(target_dir) and any(
            os.path.isfile(os.path.join(target_dir, f)) for f in os.listdir(target_dir)
        ):
            continue
        os.makedirs(target_dir, exist_ok=True)
        for fname in files:
            shutil.copy2(os.path.join(root, fname), os.path.join(target_dir, fname))


def _truncate_markdown_safely(body, max_chars):
    """Truncate markdown and close any unclosed code fences or <details> tags."""
    if len(body) <= max_chars:
        return body
    trimmed = body[:max_chars].rstrip()
    # Close an unclosed triple-backtick fence if truncation cut inside one.
    fence_lines = sum(
        1 for line in trimmed.splitlines() if line.lstrip().startswith("```")
    )
    closers = []
    if fence_lines % 2 == 1:
        closers.append("```")
    # Close any nested <details> opened inside the BMG body so the outer
    # </details> cannot swallow PVC's subsequent comment blocks.
    open_details = len(re.findall(r"<details\b[^>]*>", trimmed, re.IGNORECASE))
    close_details = len(re.findall(r"</details\s*>", trimmed, re.IGNORECASE))
    for _ in range(max(0, open_details - close_details)):
        closers.append("</details>")
    suffix = ("\n" + "\n".join(closers) if closers else "") + (
        "\n\n_(BMG attempt truncated; full log in transcript artifact)_"
    )
    return trimmed + suffix


def _stage_handoff(handoff_dir, *, agent_space, patch_dir, execution_file, meta, review_dir=""):
    if not handoff_dir:
        return
    if os.path.exists(handoff_dir):
        shutil.rmtree(handoff_dir)
    os.makedirs(handoff_dir, exist_ok=True)

    patches_dst = os.path.join(handoff_dir, "patches")
    _copy_tree_contents(patch_dir, patches_dst)

    results_dst = os.path.join(handoff_dir, "results")
    os.makedirs(results_dst, exist_ok=True)
    if agent_space and os.path.isdir(agent_space):
        for pattern in ("fix_result*.json", "batch_summary.json"):
            for path in sorted(glob.glob(os.path.join(agent_space, pattern))):
                shutil.copy2(path, os.path.join(results_dst, os.path.basename(path)))

    reviews_dst = os.path.join(handoff_dir, "reviews")
    os.makedirs(reviews_dst, exist_ok=True)
    if review_dir and os.path.isdir(review_dir):
        for path in sorted(glob.glob(os.path.join(review_dir, "fix_review*.json"))):
            shutil.copy2(path, os.path.join(reviews_dst, os.path.basename(path)))

    transcripts_dst = os.path.join(handoff_dir, "transcripts")
    os.makedirs(transcripts_dst, exist_ok=True)
    if execution_file and os.path.isfile(execution_file):
        shutil.copy2(execution_file, os.path.join(transcripts_dst, "bmg-execution.json"))

    with open(os.path.join(handoff_dir, "bmg_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def build_bmg_handoff_comment(
    current_body,
    *,
    run_url="",
    omix_note="",
    fix_image="",
    routing_note="",
    retry_items=None,
):
    """Fold the BMG attempt into the single session comment while PVC runs."""
    body = (current_body or "").strip()
    # Drop any review block (should not exist yet) and trailing generated footer.
    body = re.split(r"<!--\s*agent:review\s*-->", body, maxsplit=1)[0].strip()
    body = re.sub(r"\n*_Generated by \[fix job\]\([^)]*\)\._\s*$", "", body).strip()
    body = re.sub(r"^<!--\s*agent:session\s*-->\s*", "", body).strip()
    # Demote BMG's summary marker so PVC writes the single final `agent:summary`.
    body = re.sub(r"<!--\s*agent:summary\s*-->", "<!-- agent:bmg-summary -->", body)

    body = _truncate_markdown_safely(body, _MAX_FOLDED_BMG_CHARS)

    retry_note = ""
    if retry_items:
        labels = [
            f"`{it.get('slug') or it.get('upstream') or it.get('seq')}` ({it.get('outcome')})"
            for it in retry_items
        ]
        retry_note = f"\n- **Retrying on PVC:** {', '.join(labels)}"

    env_bits = " · ".join(filter(None, [omix_note, f"`{fix_image}`" if fix_image else ""]))
    run_ref = f"[workflow run]({run_url})" if run_url else "workflow run"
    status_line = (
        f"**Status:** BMG attempt did not reproduce all items -- "
        f"continuing automatically on PVC (`xpu-agent-pvc`) in the same {run_ref}."
    )
    lines = [
        "<!-- agent:session -->",
        "",
        status_line,
    ]
    if retry_note:
        lines.append(retry_note.lstrip("\n"))
    if env_bits:
        lines.append(f"\n> **Environment (BMG attempt):** {env_bits}")
    if routing_note:
        lines.append(f"> **Routing:** {routing_note}")
    lines.extend([
        "",
        "<!-- agent:bmg-attempt -->",
        "",
        "<details>",
        "<summary><b>BMG Attempt (not reproduced — retrying on PVC)</b></summary>",
        "",
        body or "_No BMG stage details recorded._",
        "",
        "</details>",
    ])
    return "\n".join(lines) + "\n"


def decide_fallback(
    *,
    platform,
    fallback_allowed,
    ai_outcome,
    agent_space="",
    execution_file="",
    session_comment="",
    patch_dir="",
    review_dir="",
    handoff_dir="",
    run_url="",
    omix_note="",
    fix_image="",
    routing_note="",
):
    """Evaluate whether a completed BMG run should automatically continue on PVC."""
    no_fallback = {
        "needs_pvc_fallback": False,
        "mode": "none",
        "reason": "",
        "fallback_items": [],
        "transitional_comment": "",
    }

    if str(platform).lower() != "bmg":
        no_fallback["reason"] = f"current platform is {platform}"
        return no_fallback
    if not fallback_allowed:
        no_fallback["reason"] = "PVC fallback is disabled for this run"
        return no_fallback
    if str(ai_outcome).lower() != "success":
        no_fallback["reason"] = f"ai-fix outcome is {ai_outcome}"
        return no_fallback

    result_event = _read_final_result_event(execution_file)
    if result_event and result_event.get("is_error"):
        no_fallback["reason"] = "ai-fix returned an error"
        return no_fallback
    result_text = (result_event or {}).get("result") or ""

    # Batch path: inspect batch_summary.json first.
    batch_path = os.path.join(agent_space, "batch_summary.json") if agent_space else ""
    if batch_path and os.path.isfile(batch_path):
        try:
            with open(batch_path, encoding="utf-8") as f:
                batch = json.load(f)
        except (OSError, json.JSONDecodeError):
            batch = None
        if isinstance(batch, dict) and isinstance(batch.get("sub_items"), list):
            retry_items = []
            for item in batch["sub_items"]:
                if isinstance(item, dict) and _is_retryable_batch_item(item):
                    retry_items.append({
                        "seq": item.get("seq"),
                        "slug": item.get("slug") or "",
                        "upstream": item.get("upstream") or "",
                        "outcome": item.get("outcome") or "",
                        "reason": item.get("reason") or "",
                    })
            if not retry_items:
                no_fallback["reason"] = "all batch sub-items settled on BMG"
                return no_fallback

            meta = {
                "mode": "batch",
                "bmg_omix_note": omix_note,
                "bmg_fix_image": fix_image,
                "routing_note": routing_note,
                "retry_items": retry_items,
            }
            _stage_handoff(
                handoff_dir,
                agent_space=agent_space,
                patch_dir=patch_dir,
                execution_file=execution_file,
                meta=meta,
                review_dir=review_dir,
            )
            comment = build_bmg_handoff_comment(
                session_comment,
                run_url=run_url,
                omix_note=omix_note,
                fix_image=fix_image,
                routing_note=routing_note,
                retry_items=retry_items,
            )
            return {
                "needs_pvc_fallback": True,
                "mode": "batch",
                "reason": f"{len(retry_items)} batch sub-item(s) did not reproduce/verify on BMG",
                "fallback_items": retry_items,
                "transitional_comment": comment,
            }

    # Single-bug path: a PASSED fix_result means BMG already fixed it.
    if _has_passed_fix_result(agent_space):
        no_fallback["reason"] = "BMG already produced a PASSED fix"
        return no_fallback

    outcome_text = _extract_outcome_text(session_comment, result_text)
    if _NON_RETRYABLE_RE.search(outcome_text):
        no_fallback["reason"] = "terminal BMG outcome is not retryable on PVC"
        return no_fallback
    if not _RETRYABLE_RE.search(outcome_text):
        no_fallback["reason"] = "BMG outcome does not indicate NOT_REPRODUCED or CANNOT_VERIFY"
        return no_fallback

    meta = {
        "mode": "single",
        "bmg_omix_note": omix_note,
        "bmg_fix_image": fix_image,
        "routing_note": routing_note,
        "retry_items": [],
    }
    _stage_handoff(
        handoff_dir,
        agent_space=agent_space,
        patch_dir=patch_dir,
        execution_file=execution_file,
        meta=meta,
        review_dir=review_dir,
    )
    comment = build_bmg_handoff_comment(
        session_comment,
        run_url=run_url,
        omix_note=omix_note,
        fix_image=fix_image,
        routing_note=routing_note,
    )
    return {
        "needs_pvc_fallback": True,
        "mode": "single",
        "reason": "BMG reported NOT_REPRODUCED or CANNOT_VERIFY",
        "fallback_items": [],
        "transitional_comment": comment,
    }


def _merge_batch_summaries(bmg_summary, pvc_summary):
    """Merge BMG and PVC batch_summary.json keeping BMG fixes and PVC retries."""
    merged = dict(bmg_summary)
    pvc_by_key = {}
    for item in pvc_summary.get("sub_items", []):
        if not isinstance(item, dict):
            continue
        tagged = dict(item)
        tagged.setdefault("platform", "pvc")
        key = tagged.get("slug") or f"seq:{tagged.get('seq')}"
        pvc_by_key[key] = tagged

    out_items = []
    seen_keys = set()
    for item in bmg_summary.get("sub_items", []):
        if not isinstance(item, dict):
            continue
        key = item.get("slug") or f"seq:{item.get('seq')}"
        seen_keys.add(key)
        if key in pvc_by_key:
            out_items.append(pvc_by_key[key])
        else:
            tagged = dict(item)
            tagged.setdefault("platform", "bmg")
            out_items.append(tagged)

    for key, tagged in pvc_by_key.items():
        if key not in seen_keys:
            out_items.append(tagged)

    merged["sub_items"] = out_items
    merged["platforms"] = ["bmg", "pvc"]
    return merged


def _load_json_dict(path):
    """Load a JSON object from `path`, returning None on missing/malformed/non-dict."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            loaded = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"warning: ignoring malformed JSON {path}: {exc}", file=sys.stderr)
        return None
    if not isinstance(loaded, dict):
        print(f"warning: ignoring non-object JSON {path}", file=sys.stderr)
        return None
    return loaded


def merge_handoff(
    *,
    handoff_dir,
    agent_space,
    patch_dir,
    pvc_execution_file="",
    merged_results_dir="",
    merged_transcripts_dir="",
    review_dir="",
    merged_reviews_dir="",
):
    """Merge BMG handoff bundle with PVC outputs into unified artifact dirs."""
    meta = _load_json_dict(os.path.join(handoff_dir, "bmg_meta.json")) if handoff_dir else {}
    meta = meta or {}

    bmg_results = os.path.join(handoff_dir, "results") if handoff_dir else ""
    bmg_batch = _load_json_dict(os.path.join(bmg_results, "batch_summary.json")) if bmg_results else None
    pvc_batch = _load_json_dict(os.path.join(agent_space, "batch_summary.json")) if agent_space else None

    mode = str(meta.get("mode") or "").lower()
    is_single = mode == "single" or (not mode and not bmg_batch and not pvc_batch)

    # 1. Patches:
    # - Single-bug mode: PVC's attempt supersedes BMG's. Never mix BMG and PVC
    #   patch series into the same branch directory or ship stale BMG patches
    #   alongside PVC patches; only preserve BMG carryover under `bmg/` if PVC
    #   produced no patches at all.
    # - Batch mode: keep BMG patches for sub-items not populated by PVC, without
    #   mixing files inside any branch directory PVC wrote to.
    bmg_patches = os.path.join(handoff_dir, "patches") if handoff_dir else ""
    if patch_dir:
        os.makedirs(patch_dir, exist_ok=True)
        if is_single:
            if not _dir_has_files(patch_dir) and _dir_has_files(bmg_patches):
                _copy_tree_contents(bmg_patches, os.path.join(patch_dir, "bmg"), overwrite=True)
        else:
            _copy_non_conflicting_patch_dirs(bmg_patches, patch_dir)

    # 2. Results: combine fix_result*.json and merge batch_summary.json.
    # If PVC overwrites a BMG fix_result file with the same name (e.g. single-bug
    # `fix_result.json`), preserve BMG's record as `<stem>-bmg.json` so nothing
    # is silently lost while PVC's file stays authoritative.
    if merged_results_dir:
        os.makedirs(merged_results_dir, exist_ok=True)
        pvc_result_names = set()
        if agent_space and os.path.isdir(agent_space):
            for path in sorted(glob.glob(os.path.join(agent_space, "fix_result*.json"))):
                pvc_result_names.add(os.path.basename(path))
        if bmg_results and os.path.isdir(bmg_results):
            for path in sorted(glob.glob(os.path.join(bmg_results, "fix_result*.json"))):
                bname = os.path.basename(path)
                if bname in pvc_result_names:
                    stem, ext = os.path.splitext(bname)
                    dst_name = f"{stem}-bmg{ext}"
                else:
                    dst_name = bname
                shutil.copy2(path, os.path.join(merged_results_dir, dst_name))
        if agent_space and os.path.isdir(agent_space):
            for path in sorted(glob.glob(os.path.join(agent_space, "fix_result*.json"))):
                shutil.copy2(path, os.path.join(merged_results_dir, os.path.basename(path)))

        out_batch_path = os.path.join(merged_results_dir, "batch_summary.json")
        if bmg_batch and pvc_batch:
            with open(out_batch_path, "w", encoding="utf-8") as f:
                json.dump(_merge_batch_summaries(bmg_batch, pvc_batch), f, indent=2)
        elif pvc_batch:
            with open(out_batch_path, "w", encoding="utf-8") as f:
                json.dump(pvc_batch, f, indent=2)
        elif bmg_batch:
            with open(out_batch_path, "w", encoding="utf-8") as f:
                json.dump(bmg_batch, f, indent=2)

    # 3. Transcripts: keep both BMG and PVC transcripts under one artifact.
    if merged_transcripts_dir:
        os.makedirs(merged_transcripts_dir, exist_ok=True)
        bmg_transcripts = os.path.join(handoff_dir, "transcripts") if handoff_dir else ""
        _copy_tree_contents(bmg_transcripts, merged_transcripts_dir, overwrite=True)
        if pvc_execution_file and os.path.isfile(pvc_execution_file):
            shutil.copy2(
                pvc_execution_file,
                os.path.join(merged_transcripts_dir, "pvc-execution.json"),
            )

    # 4. Independent review ledgers: preserve BMG review ledgers (e.g. batch
    # sub-items approved on BMG and not retried on PVC) alongside PVC's records
    # without overwriting same-named files.
    if merged_reviews_dir:
        os.makedirs(merged_reviews_dir, exist_ok=True)
        bmg_reviews = os.path.join(handoff_dir, "reviews") if handoff_dir else ""
        pvc_review_names = set()
        if review_dir and os.path.isdir(review_dir):
            for path in sorted(glob.glob(os.path.join(review_dir, "fix_review*.json"))):
                pvc_review_names.add(os.path.basename(path))
        if bmg_reviews and os.path.isdir(bmg_reviews):
            for path in sorted(glob.glob(os.path.join(bmg_reviews, "fix_review*.json"))):
                bname = os.path.basename(path)
                if bname in pvc_review_names:
                    stem, ext = os.path.splitext(bname)
                    dst_name = f"{stem}-bmg{ext}"
                else:
                    dst_name = bname
                shutil.copy2(path, os.path.join(merged_reviews_dir, dst_name))
        if review_dir and os.path.isdir(review_dir):
            for path in sorted(glob.glob(os.path.join(review_dir, "fix_review*.json"))):
                shutil.copy2(path, os.path.join(merged_reviews_dir, os.path.basename(path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dec = sub.add_parser("decide")
    p_dec.add_argument("--platform", required=True)
    p_dec.add_argument("--fallback-allowed", required=True)
    p_dec.add_argument("--ai-outcome", required=True)
    p_dec.add_argument("--agent-space", default="")
    p_dec.add_argument("--execution-file", default="")
    p_dec.add_argument("--session-comment-file", default="")
    p_dec.add_argument("--patch-dir", default="")
    p_dec.add_argument("--review-dir", default="")
    p_dec.add_argument("--handoff-dir", default="")
    p_dec.add_argument("--run-url", default="")
    p_dec.add_argument("--omix-note", default="")
    p_dec.add_argument("--fix-image", default="")
    p_dec.add_argument("--routing-note", default="")
    p_dec.add_argument("--prepare-comment-out", default="")

    p_mrg = sub.add_parser("merge")
    p_mrg.add_argument("--handoff-dir", required=True)
    p_mrg.add_argument("--agent-space", required=True)
    p_mrg.add_argument("--patch-dir", required=True)
    p_mrg.add_argument("--pvc-execution-file", default="")
    p_mrg.add_argument("--merged-results-dir", required=True)
    p_mrg.add_argument("--merged-transcripts-dir", required=True)
    p_mrg.add_argument("--review-dir", default="")
    p_mrg.add_argument("--merged-reviews-dir", default="")

    args = parser.parse_args()

    if args.cmd == "decide":
        comment_body = ""
        if args.session_comment_file and os.path.isfile(args.session_comment_file):
            with open(args.session_comment_file, encoding="utf-8") as f:
                comment_body = f.read()
        res = decide_fallback(
            platform=args.platform,
            fallback_allowed=str(args.fallback_allowed).strip().lower() == "true",
            ai_outcome=args.ai_outcome,
            agent_space=args.agent_space,
            execution_file=args.execution_file,
            session_comment=comment_body,
            patch_dir=args.patch_dir,
            review_dir=args.review_dir,
            handoff_dir=args.handoff_dir,
            run_url=args.run_url,
            omix_note=args.omix_note,
            fix_image=args.fix_image,
            routing_note=args.routing_note,
        )
        if args.prepare_comment_out and res["needs_pvc_fallback"]:
            with open(args.prepare_comment_out, "w", encoding="utf-8") as f:
                f.write(res["transitional_comment"])
        # Emit compact JSON without the multi-KB comment body on stdout.
        out = {k: v for k, v in res.items() if k != "transitional_comment"}
        print(json.dumps(out))
    elif args.cmd == "merge":
        merge_handoff(
            handoff_dir=args.handoff_dir,
            agent_space=args.agent_space,
            patch_dir=args.patch_dir,
            pvc_execution_file=args.pvc_execution_file,
            merged_results_dir=args.merged_results_dir,
            merged_transcripts_dir=args.merged_transcripts_dir,
            review_dir=args.review_dir,
            merged_reviews_dir=args.merged_reviews_dir,
        )


if __name__ == "__main__":
    main()
