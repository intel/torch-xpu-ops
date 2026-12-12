#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Static CI validator for .claude/skills and .claude/knowledge references.

Pure Python stdlib. Checks:
1. Flat .claude/skills/ directory layout, SKILL.md frontmatter name, uniqueness.
2. Relative links and forbidden bare .claude/knowledge/ paths in .claude/**/*.md.
3. Repo-local .claude/{skills,knowledge}/ paths in .github/, .claude/commands/, CLAUDE.md.
4. Protected CI / gate entry skills exist.
5. sparse-checkout reference closure in auto_label.yml and ut_refactor_review.yml.
6. Critical contracts: apply_labels.py LABELS_JSON and domain registry reference files.
7. issue-handler/feedback/ files, entry caps, provenance tags, and unique IDs/pattern_keys.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

# Allowed top-level non-directory files directly under .claude/skills/.
ALLOWED_SKILLS_ROOT_FILES = frozenset({"README.md"})

# Skills invoked directly by CI workflows or blocking review gates.
PROTECTED_SKILLS = (
    "auto-label",
    "issue-handler",
    "label-issue",
    "pr-review",
    "skill-writer",
    "ut-check",
    "ut-issue-authoring",
    "ut-refactor-review",
    "xpu-alignment",
)

# Workflows whose sparse-checkout lists must cover the full reference closure.
SPARSE_CHECKOUT_WORKFLOWS = (
    ".github/workflows/auto_label.yml",
    ".github/workflows/ut_refactor_review.yml",
)

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_REL_KNOWLEDGE_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])((?:\.\./)+knowledge/[A-Za-z0-9_./<>*-]+)"
)
_BARE_KNOWLEDGE_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])(\.claude/knowledge/[A-Za-z0-9_./<>*-]+)"
)
_REPO_CLAUDE_REF_RE = re.compile(
    r"(?P<prefix>[A-Za-z0-9_./:-]*)(?P<path>\.claude/(?:skills|knowledge)/[A-Za-z0-9_./<>*-]+)"
)
_TRAILING_PUNCT = ".,;:)]'\"`"
_LOCAL_REF_PREFIXES = ("", "./", "torch-xpu-ops/")
_SELF_REPO_VALUES = ("", "intel/torch-xpu-ops", "${{ github.repository }}")

ISSUE_HANDLER_FEEDBACK_FILES = (
    "learnings.md",
    "rules.md",
    "forbidden.md",
    "dismissed.md",
)
MAX_FEEDBACK_RULES = 25
MAX_FEEDBACK_FORBIDDEN = 25
_FEEDBACK_HEADING_RE = re.compile(r"^### \[([A-Z]+-\d{3,})\]\s+\S")
_FEEDBACK_ANY_H3_RE = re.compile(r"^###(?!#)")
_FEEDBACK_WRONG_LEVEL_ID_RE = re.compile(r"^#{1,6}\s+\[?[A-Za-z]+-\d+\]?(?:\s|$)")
_FEEDBACK_SOURCE_RE = re.compile(
    r"\bsource:\s*(human|scan)\s*\(([^()\n]*#\d+[^()\n]*)\)"
)
_FEEDBACK_PATTERN_KEY_RE = re.compile(r"\bpattern_key:\s*([a-z0-9][a-z0-9-]*)\b")
_FEEDBACK_STATUS_RE = re.compile(r"\bstatus:\s*([a-z0-9-]+)\b")
_VALID_FORBIDDEN_STATUSES = frozenset({"active", "pending-cleanup"})


def _iter_non_fenced_lines(text: str):
    """Yield (1-based line_no, line) outside Markdown fenced code blocks."""
    fence_char = ""
    fence_len = 0
    fence_is_md = False
    nested_depth = 0
    for idx, line in enumerate(text.splitlines(), 1):
        m = _FENCE_RE.match(line)
        if m:
            marker = m.group(1)
            info = line[m.end() :].strip()
            if not fence_char:
                fence_char = marker[0]
                fence_len = len(marker)
                fence_is_md = info.lower() in ("markdown", "md")
                nested_depth = 0
                continue
            if marker[0] == fence_char and len(marker) >= fence_len:
                if info and fence_is_md and len(marker) == fence_len:
                    # Common mistake in markdown examples: same-length inner ```lang fence.
                    nested_depth += 1
                    continue
                if not info:
                    if nested_depth > 0 and len(marker) == fence_len:
                        nested_depth -= 1
                        continue
                    fence_char = ""
                    fence_len = 0
                    fence_is_md = False
                    nested_depth = 0
                    continue
        if not fence_char:
            yield idx, line


def _is_placeholder(path_str: str) -> bool:
    return "<" in path_str or ">" in path_str or "${" in path_str or "..." in path_str


def _parse_frontmatter_name(text: str) -> str | None:
    norm = text.replace("\r\n", "\n")
    m = re.match(r"^---\n(.*?)\n---(?:\n|$)", norm, re.S)
    if not m:
        return None
    nm = re.search(r"^name:\s*(.+?)\s*$", m.group(1), re.M)
    if not nm:
        return None
    return nm.group(1).strip().strip("\"'")


def _extract_relative_targets(md_path: Path) -> list[tuple[int, str]]:
    """Return (line_no, relative_target) pairs from Markdown links and knowledge paths."""
    text = md_path.read_text(encoding="utf-8")
    results: list[tuple[int, str]] = []
    for line_no, line in _iter_non_fenced_lines(text):
        seen_on_line: set[str] = set()
        no_code = _INLINE_CODE_RE.sub("", line)
        for m in _MD_LINK_RE.finditer(no_code):
            raw = m.group(1).strip()
            if not raw:
                continue
            target = raw.split()[0].strip("<>")
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = target.split("#", 1)[0]
            if not path_part or _is_placeholder(path_part) or "*" in path_part:
                continue
            seen_on_line.add(path_part)
            results.append((line_no, path_part))
        for m in _REL_KNOWLEDGE_RE.finditer(line):
            raw_ref = m.group(1)
            if _is_placeholder(raw_ref) or "*" in raw_ref:
                continue
            ref = raw_ref.rstrip(_TRAILING_PUNCT)
            if not ref or ref in seen_on_line:
                continue
            seen_on_line.add(ref)
            results.append((line_no, ref))
    return results


def _resolve_in_repo(base_dir: Path, rel_target: str, root: Path) -> Path | None:
    resolved = (base_dir / rel_target).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError:
        return None
    return resolved


def check_skills_layout(root: Path) -> list[str]:
    """Check 1: .claude/skills/ flat layout, frontmatter name, and uniqueness."""
    errors: list[str] = []
    skills_dir = root / ".claude" / "skills"
    if not skills_dir.is_dir():
        return [f"Missing required directory: {skills_dir.relative_to(root)}"]

    seen_names: dict[str, Path] = {}
    skill_mds: list[Path] = []

    for entry in sorted(skills_dir.iterdir()):
        if entry.name.startswith("."):
            continue
        if not entry.is_dir():
            if entry.name not in ALLOWED_SKILLS_ROOT_FILES:
                errors.append(
                    f"Unexpected file in .claude/skills/: {entry.relative_to(root)}"
                )
            continue

        found = sorted(entry.rglob("SKILL.md"))
        top_skill = entry / "SKILL.md"
        if not top_skill.is_file():
            errors.append(
                f"Skill directory missing SKILL.md: {entry.relative_to(root)}"
            )
            continue
        for md in found:
            if md != top_skill:
                errors.append(
                    f"Nested SKILL.md not allowed: {md.relative_to(root)}"
                )
        skill_mds.append(top_skill)

    for skill_md in skill_mds:
        rel = skill_md.relative_to(root)
        name = _parse_frontmatter_name(skill_md.read_text(encoding="utf-8"))
        if not name:
            errors.append(f"Missing frontmatter 'name' in {rel}")
            continue
        if name != skill_md.parent.name:
            errors.append(
                f"Frontmatter name {name!r} != directory {skill_md.parent.name!r} in {rel}"
            )
        if name in seen_names:
            errors.append(
                f"Duplicate skill name {name!r} in {rel} and "
                f"{seen_names[name].relative_to(root)}"
            )
        else:
            seen_names[name] = skill_md

    return errors


def check_markdown_links(root: Path) -> list[str]:
    """Check 2: relative links exist; skills must not hardcode .claude/knowledge/..."""
    errors: list[str] = []
    claude_dir = root / ".claude"
    scan_dirs = [
        d for d in (claude_dir / "skills", claude_dir / "knowledge") if d.is_dir()
    ]
    skills_root = (claude_dir / "skills").resolve()

    for base in scan_dirs:
        for md in sorted(base.rglob("*.md")):
            rel_md = md.relative_to(root)
            for line_no, target in _extract_relative_targets(md):
                resolved = _resolve_in_repo(md.parent, target, root)
                if resolved is None:
                    errors.append(
                        f"{rel_md}:{line_no}: relative link escapes repo: {target!r}"
                    )
                elif not resolved.exists():
                    errors.append(
                        f"{rel_md}:{line_no}: broken relative link: {target!r}"
                    )

            if md.resolve().is_relative_to(skills_root):
                text = md.read_text(encoding="utf-8")
                for line_no, line in _iter_non_fenced_lines(text):
                    for m in _BARE_KNOWLEDGE_RE.finditer(line):
                        raw_ref = m.group(1)
                        if _is_placeholder(raw_ref):
                            continue
                        ref = raw_ref.rstrip(_TRAILING_PUNCT)
                        errors.append(
                            f"{rel_md}:{line_no}: use relative path instead of bare "
                            f"{ref!r}"
                        )

    return errors


def _parse_checkout_steps(text: str) -> list[dict]:
    """Parse actions/checkout steps in a workflow YAML without external deps.

    Returns list of dicts with keys:
      repository (str), sparse_checkout (list[str]), line_range (tuple[int, int]).
    """
    lines = text.splitlines()
    results: list[dict] = []
    i = 0
    while i < len(lines):
        m_uses = re.match(r"^(\s*)(?:-\s+)?uses:\s*actions/checkout@", lines[i])
        if not m_uses:
            i += 1
            continue

        # Determine the step's bounding range by walking back to its "- " header
        # and forward until the next step item or dedent.
        step_start = i
        uses_indent = len(m_uses.group(1))
        if lines[i].lstrip().startswith("- "):
            step_indent = uses_indent
        else:
            step_indent = uses_indent - 2
            j = i - 1
            while j >= 0:
                stripped = lines[j].lstrip()
                if stripped and not stripped.startswith("#"):
                    ind = len(lines[j]) - len(stripped)
                    if stripped.startswith("- ") and ind <= step_indent:
                        step_start = j
                        step_indent = ind
                        break
                    if ind < step_indent:
                        break
                j -= 1

        step_end = i + 1
        while step_end < len(lines):
            stripped = lines[step_end].lstrip()
            if stripped and not stripped.startswith("#"):
                ind = len(lines[step_end]) - len(stripped)
                if ind < step_indent or (
                    ind == step_indent and stripped.startswith("- ")
                ):
                    break
            step_end += 1

        repo = ""
        sparse_paths: list[str] = []
        k = step_start
        while k < step_end:
            line = lines[k]
            m_repo = re.match(r"^\s+repository:\s*(.+?)\s*$", line)
            if m_repo:
                repo = m_repo.group(1).split("#", 1)[0].strip().strip("\"'")
            m_sc = re.match(r"^(\s+)sparse-checkout:\s*(.*)$", line)
            if m_sc:
                sc_indent = len(m_sc.group(1))
                val = m_sc.group(2).split("#", 1)[0].strip()
                if val in ("|", "|-", ">", ">-"):
                    k += 1
                    while k < step_end:
                        sline = lines[k]
                        if not sline.strip():
                            k += 1
                            continue
                        ind = len(sline) - len(sline.lstrip())
                        if ind <= sc_indent:
                            k -= 1
                            break
                        entry = sline.strip().strip("\"'")
                        if entry and not entry.startswith("#"):
                            sparse_paths.append(entry)
                        k += 1
                elif val:
                    sparse_paths.append(val.strip("\"'"))
            k += 1

        results.append(
            {
                "repository": repo,
                "sparse_checkout": sparse_paths,
                "line_range": (step_start + 1, step_end),
            }
        )
        i = step_end
    return results


def check_ci_and_doc_refs(root: Path) -> list[str]:
    """Check 3: .claude/{skills,knowledge}/ paths in .github/, commands/, CLAUDE.md."""
    errors: list[str] = []
    targets: list[Path] = []
    github_dir = root / ".github"
    if github_dir.is_dir():
        for p in sorted(github_dir.rglob("*")):
            if not p.is_file():
                continue
            if p.parent == github_dir / "scripts" and (
                p.name == "check_skills_refs.py" or p.name.startswith("test_")
            ):
                continue
            targets.append(p)
    commands_dir = root / ".claude" / "commands"
    if commands_dir.is_dir():
        targets.extend(sorted(p for p in commands_dir.rglob("*") if p.is_file()))
    claude_md = root / "CLAUDE.md"
    if claude_md.is_file():
        targets.append(claude_md)

    for path in targets:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        external_ranges: list[tuple[int, int]] = []
        if path.suffix in (".yml", ".yaml"):
            for step in _parse_checkout_steps(text):
                if step["repository"] not in _SELF_REPO_VALUES:
                    external_ranges.append(step["line_range"])

        rel = path.relative_to(root)
        lines_iter = (
            _iter_non_fenced_lines(text)
            if path.suffix == ".md"
            else enumerate(text.splitlines(), 1)
        )
        for line_no, line in lines_iter:
            if any(lo <= line_no <= hi for lo, hi in external_ranges):
                continue
            for m in _REPO_CLAUDE_REF_RE.finditer(line):
                prefix = m.group("prefix")
                if prefix not in _LOCAL_REF_PREFIXES:
                    continue
                raw_ref = m.group("path")
                if _is_placeholder(raw_ref):
                    continue
                ref = raw_ref.rstrip(_TRAILING_PUNCT)
                if ref.endswith("/**"):
                    ref = ref[:-3]
                elif ref.endswith("/*"):
                    ref = ref[:-2]
                if "*" in ref:
                    continue
                if not (root / ref).exists():
                    errors.append(
                        f"{rel}:{line_no}: broken .claude path reference: {ref!r}"
                    )

    return errors


def check_protected_skills(root: Path) -> list[str]:
    """Check 4: protected CI / gate entry skills must exist."""
    errors: list[str] = []
    for name in PROTECTED_SKILLS:
        skill_md = root / ".claude" / "skills" / name / "SKILL.md"
        if not skill_md.is_file():
            errors.append(
                f"Protected entry skill missing: {skill_md.relative_to(root)}"
            )
    return errors


def _path_covered(target: Path, roots: list[Path]) -> bool:
    resolved = target.resolve()
    for r in roots:
        rr = r.resolve()
        if resolved == rr or resolved.is_relative_to(rr):
            return True
    return False


def check_sparse_checkout_closure(root: Path) -> list[str]:
    """Check 5: sparse-checkout lists cover every referenced file transitively."""
    errors: list[str] = []
    for wf_rel in SPARSE_CHECKOUT_WORKFLOWS:
        wf_path = root / wf_rel
        if not wf_path.is_file():
            errors.append(f"Expected workflow missing: {wf_rel}")
            continue
        text = wf_path.read_text(encoding="utf-8")
        self_paths: list[Path] = []
        for step in _parse_checkout_steps(text):
            if step["repository"] in _SELF_REPO_VALUES:
                for entry in step["sparse_checkout"]:
                    self_paths.append(root / entry.rstrip("/"))
        if not self_paths:
            errors.append(f"{wf_rel}: no repo-local sparse-checkout paths found")
            continue

        for sp in self_paths:
            if not sp.exists():
                errors.append(
                    f"{wf_rel}: sparse-checkout path does not exist: "
                    f"{sp.relative_to(root)}"
                )

        queue: list[Path] = []
        for sp in self_paths:
            if sp.is_dir():
                queue.extend(sorted(sp.rglob("*.md")))
            elif sp.is_file() and sp.suffix == ".md":
                queue.append(sp)

        visited: set[Path] = set()
        while queue:
            md = queue.pop(0).resolve()
            if md in visited or not md.is_file():
                continue
            visited.add(md)
            for line_no, target in _extract_relative_targets(md):
                resolved = _resolve_in_repo(md.parent, target, root)
                if resolved is None or not resolved.exists():
                    continue
                if not _path_covered(resolved, self_paths):
                    errors.append(
                        f"{wf_rel}: sparse-checkout missing target "
                        f"{resolved.relative_to(root.resolve())} "
                        f"(referenced by {md.relative_to(root.resolve())}:{line_no})"
                    )
                elif resolved.is_file() and resolved.suffix == ".md":
                    queue.append(resolved)

    return errors


def check_contracts(root: Path) -> list[str]:
    """Check 6: apply_labels.py LABELS_JSON and domain registry table."""
    errors: list[str] = []

    # 6a. Dynamically resolve LABELS_JSON from apply_labels.py.
    apply_script = root / ".github" / "scripts" / "apply_labels.py"
    if not apply_script.is_file():
        errors.append("Missing .github/scripts/apply_labels.py")
    else:
        spec = importlib.util.spec_from_file_location(
            "_check_apply_labels_contract", apply_script
        )
        if spec is None or spec.loader is None:
            errors.append("Failed to create import spec for apply_labels.py")
        else:
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
            except Exception as exc:
                errors.append(f"Failed loading apply_labels.py: {exc}")
            else:
                labels_json = getattr(mod, "LABELS_JSON", None)
                if not labels_json or not Path(labels_json).is_file():
                    errors.append(
                        f"apply_labels.py LABELS_JSON does not exist: {labels_json!r}"
                    )

    # 6b. Domain registry table reference_file + closed JSON set.
    reg_path = root / ".claude" / "knowledge" / "domain" / "registry.md"
    if not reg_path.is_file():
        errors.append("Domain registry missing: .claude/knowledge/domain/registry.md")
        return errors

    reg_rel = reg_path.relative_to(root)
    reg_text = reg_path.read_text(encoding="utf-8")

    table_domains: list[str] = []
    in_table = False
    domain_idx = -1
    ref_idx = -1
    for line in reg_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            if in_table:
                break
            continue
        cells = [c.strip().strip("`") for c in stripped.strip("|").split("|")]
        if not in_table:
            if "domain" in cells and "reference_file" in cells:
                domain_idx = cells.index("domain")
                ref_idx = cells.index("reference_file")
                in_table = True
            continue
        if all(set(c) <= {"-", ":", " "} for c in cells):
            continue
        if max(domain_idx, ref_idx) >= len(cells):
            continue
        dom = cells[domain_idx]
        ref_file = cells[ref_idx]
        if not dom or not ref_file:
            continue
        table_domains.append(dom)
        target = reg_path.parent / ref_file
        if not target.is_file():
            errors.append(
                f"{reg_rel}: reference_file {ref_file!r} for domain {dom!r} "
                f"does not exist in {reg_path.parent.relative_to(root)}"
            )

    if not table_domains:
        errors.append(f"{reg_rel}: could not parse any domain rows from Registry table")

    m_json = re.search(r"```json\s*\n(.*?)\n```", reg_text, re.S)
    if not m_json:
        errors.append(f"{reg_rel}: missing machine-readable JSON domain list")
    else:
        try:
            json_domains = json.loads(m_json.group(1))
        except json.JSONDecodeError as exc:
            errors.append(f"{reg_rel}: invalid JSON domain list: {exc}")
        else:
            if json_domains != table_domains:
                errors.append(
                    f"{reg_rel}: JSON domain list {json_domains!r} does not match "
                    f"Registry table domains {table_domains!r}"
                )

    return errors


def _parse_feedback_entries(
    text: str, rel: Path, prefix: str
) -> tuple[list[tuple[str, int, str]], list[str]]:
    """Parse `### [ID] Title` entries outside fenced code blocks.

    Rejects malformed `###` headings and entry-like IDs at wrong heading levels
    so typoed entries cannot bypass caps or metadata checks.
    """
    entries: list[tuple[str, int, str]] = []
    heading_errors: list[str] = []
    cur_id: str | None = None
    cur_line = 0
    cur_body: list[str] = []

    def flush() -> None:
        nonlocal cur_id, cur_line, cur_body
        if cur_id is not None:
            entries.append((cur_id, cur_line, "\n".join(cur_body)))
            cur_id = None
            cur_line = 0
            cur_body = []

    for line_no, line in _iter_non_fenced_lines(text):
        m = _FEEDBACK_HEADING_RE.match(line)
        if m:
            flush()
            cur_id = m.group(1)
            cur_line = line_no
            continue
        if _FEEDBACK_ANY_H3_RE.match(line):
            flush()
            heading_errors.append(
                f"{rel}:{line_no}: malformed entry heading {line!r} "
                f"(expected '### [{prefix}NNN] Title')"
            )
            continue
        if line.startswith("#"):
            flush()
            if _FEEDBACK_WRONG_LEVEL_ID_RE.match(line):
                heading_errors.append(
                    f"{rel}:{line_no}: malformed entry heading {line!r} "
                    f"(expected '### [{prefix}NNN] Title')"
                )
            continue
        if cur_id is not None:
            cur_body.append(line)
    flush()
    return entries, heading_errors


def _has_feedback_field(body: str, field: str) -> bool:
    pattern = rf"^\s*-\s*\*\*{re.escape(field)}(?::\*\*|\*\*:)\s+\S"
    return re.search(pattern, body, re.M) is not None


def check_issue_handler_feedback(root: Path) -> list[str]:
    """Check 7: issue-handler/feedback/ layout, caps, provenance, and uniqueness."""
    errors: list[str] = []
    fb_dir = root / ".claude" / "skills" / "issue-handler" / "feedback"
    if not fb_dir.is_dir():
        return [f"Missing feedback directory: {fb_dir.relative_to(root)}"]

    for fname in ISSUE_HANDLER_FEEDBACK_FILES:
        fpath = fb_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing feedback file: {fpath.relative_to(root)}")
    if errors:
        return errors

    specs = (
        ("rules.md", "R-", MAX_FEEDBACK_RULES, True, False, ("When", "Do", "Except")),
        (
            "forbidden.md",
            "F-",
            MAX_FEEDBACK_FORBIDDEN,
            True,
            True,
            ("Why", "Instead", "Except"),
        ),
        ("dismissed.md", "D-", None, False, False, ("Why dismissed",)),
    )
    seen_pattern_keys: dict[str, str] = {}

    for fname, prefix, cap, require_source, require_status, required_fields in specs:
        fpath = fb_dir / fname
        rel = fpath.relative_to(root)
        entries, heading_errors = _parse_feedback_entries(
            fpath.read_text(encoding="utf-8"), rel, prefix
        )
        errors.extend(heading_errors)

        if cap is not None and len(entries) > cap:
            errors.append(f"{rel}: has {len(entries)} entries (cap is {cap})")

        seen_ids: set[str] = set()
        for entry_id, line_no, body in entries:
            loc = f"{rel}:{line_no}"
            if not entry_id.startswith(prefix):
                errors.append(
                    f"{loc}: entry ID {entry_id!r} must start with {prefix!r}"
                )
            if entry_id in seen_ids:
                errors.append(f"{loc}: duplicate entry ID {entry_id!r}")
            seen_ids.add(entry_id)

            if require_source and not _FEEDBACK_SOURCE_RE.search(body):
                errors.append(
                    f"{loc}: entry {entry_id!r} missing required "
                    f"`source: human|scan (<#ref>)`"
                )

            if require_status:
                m_status = _FEEDBACK_STATUS_RE.search(body)
                if not m_status:
                    errors.append(
                        f"{loc}: entry {entry_id!r} missing required "
                        f"`status: active|pending-cleanup`"
                    )
                elif m_status.group(1) not in _VALID_FORBIDDEN_STATUSES:
                    errors.append(
                        f"{loc}: entry {entry_id!r} has invalid status "
                        f"{m_status.group(1)!r}"
                    )

            m_key = _FEEDBACK_PATTERN_KEY_RE.search(body)
            if not m_key:
                errors.append(
                    f"{loc}: entry {entry_id!r} missing required `pattern_key: <kebab-case>`"
                )
            else:
                pkey = m_key.group(1)
                if pkey in seen_pattern_keys:
                    errors.append(
                        f"{loc}: duplicate pattern_key {pkey!r} "
                        f"(already used at {seen_pattern_keys[pkey]})"
                    )
                else:
                    seen_pattern_keys[pkey] = f"{loc} ({entry_id})"

            for field in required_fields:
                if not _has_feedback_field(body, field):
                    errors.append(
                        f"{loc}: entry {entry_id!r} missing required `- **{field}:**`"
                    )

    return errors


def run_all_checks(root: Path) -> list[str]:
    errors: list[str] = []
    errors.extend(check_skills_layout(root))
    errors.extend(check_markdown_links(root))
    errors.extend(check_ci_and_doc_refs(root))
    errors.extend(check_protected_skills(root))
    errors.extend(check_sparse_checkout_closure(root))
    errors.extend(check_contracts(root))
    errors.extend(check_issue_handler_feedback(root))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate .claude/skills and .claude/knowledge integrity."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory (defaults to repo containing this script).",
    )
    args = parser.parse_args(argv)
    errors = run_all_checks(args.root)
    if errors:
        print(f"FAIL: {len(errors)} skills check error(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("OK: all .claude/skills and .claude/knowledge checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
