# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Unit tests for check_skills_refs.py."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import check_skills_refs as csr  # noqa: E402


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _make_minimal_repo(root: Path) -> None:
    """Create a valid minimal repository tree satisfying all checks."""
    for name in csr.PROTECTED_SKILLS:
        _write(
            root / ".claude" / "skills" / name / "SKILL.md",
            f"---\nname: {name}\ndescription: test skill\n---\n\n# {name}\n",
        )

    _write(
        root / ".claude" / "skills" / "label-issue" / "reference" / "labels.json",
        "{}\n",
    )
    _write(
        root / ".github" / "scripts" / "apply_labels.py",
        "import os\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "LABELS_JSON = os.path.join(\n"
        "    HERE, '..', '..', '.claude', 'skills', 'label-issue', 'reference', 'labels.json'\n"
        ")\n",
    )
    _write(
        root / ".claude" / "knowledge" / "domain" / "registry.md",
        "# Registry\n\n"
        "| domain | reference_file |\n"
        "|---|---|\n"
        "| `xpu-kernel` | `xpu-kernel.md` |\n\n"
        "```json\n"
        '["xpu-kernel"]\n'
        "```\n",
    )
    _write(
        root / ".claude" / "knowledge" / "domain" / "xpu-kernel.md",
        "# XPU Kernel\n",
    )
    _write(
        root / ".github" / "workflows" / "auto_label.yml",
        "jobs:\n"
        "  auto-label:\n"
        "    steps:\n"
        "      - uses: actions/checkout@v7\n"
        "        with:\n"
        "          sparse-checkout: .claude/skills/auto-label\n",
    )
    _write(
        root / ".github" / "workflows" / "ut_refactor_review.yml",
        "jobs:\n"
        "  ut-review:\n"
        "    steps:\n"
        "      - name: External\n"
        "        uses: actions/checkout@v7\n"
        "        with:\n"
        "          repository: pytorch/pytorch\n"
        "          sparse-checkout: .claude/skills/does-not-exist-locally\n"
        "      - name: Local\n"
        "        uses: actions/checkout@v7\n"
        "        with:\n"
        "          path: torch-xpu-ops\n"
        "          sparse-checkout: .claude/skills/ut-refactor-review\n",
    )
    _write(root / "CLAUDE.md", "# Guide\n")
    for fname in csr.ISSUE_HANDLER_FEEDBACK_FILES:
        _write(
            root / ".claude" / "skills" / "issue-handler" / "feedback" / fname,
            f"# {fname}\n",
        )


class CheckSkillsRefsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _make_minimal_repo(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_minimal_repo_passes(self) -> None:
        self.assertEqual(csr.run_all_checks(self.root), [])

    def test_rejects_nested_and_mismatched_skills(self) -> None:
        _write(
            self.root / ".claude" / "skills" / "bad-name" / "SKILL.md",
            "---\nname: other-name\n---\n",
        )
        _write(
            self.root / ".claude" / "skills" / "pr-review" / "sub" / "SKILL.md",
            "---\nname: sub\n---\n",
        )
        _write(
            self.root / ".claude" / "skills" / "action" / "sub" / "SKILL.md",
            "---\nname: sub\n---\n",
        )
        _write(
            self.root / ".claude" / "skills" / "domain-knowledge" / "domain-registry.md",
            "# Legacy non-skill dir\n",
        )
        errs = csr.check_skills_layout(self.root)
        self.assertTrue(any("Frontmatter name 'other-name'" in e for e in errs))
        self.assertTrue(any("Nested SKILL.md not allowed" in e for e in errs))
        self.assertTrue(
            any("Skill directory missing SKILL.md: .claude/skills/action" in e for e in errs)
        )
        self.assertTrue(
            any(
                "Skill directory missing SKILL.md: .claude/skills/domain-knowledge" in e
                for e in errs
            )
        )

    def test_rejects_broken_link_and_bare_knowledge_path(self) -> None:
        _write(
            self.root / ".claude" / "skills" / "pr-review" / "SKILL.md",
            "---\nname: pr-review\n---\n\n"
            "Placeholder ok: `../../knowledge/...` and `../../knowledge/<layer>/<file>`.\n"
            "See [missing](missing.md) and `.claude/knowledge/domain/xpu-kernel.md`.\n"
            "```markdown\n"
            "```bash\necho hi\n```\n"
            "[ignored](does-not-exist.md) `.claude/knowledge/ignored.md`\n"
            "```\n",
        )
        errs = csr.check_markdown_links(self.root)
        self.assertEqual(len(errs), 2)
        self.assertTrue(any("missing.md" in e for e in errs))
        self.assertTrue(any(".claude/knowledge/domain/xpu-kernel.md" in e for e in errs))

    def test_sparse_checkout_closure_catches_missing_knowledge_dir(self) -> None:
        _write(
            self.root / ".claude" / "knowledge" / "review" / "ut-review-checklist.md",
            "# Checklist\n",
        )
        _write(
            self.root / ".claude" / "skills" / "ut-refactor-review" / "SKILL.md",
            "---\nname: ut-refactor-review\n---\n\n"
            "Read [checklist](../../knowledge/review/ut-review-checklist.md).\n",
        )
        errs = csr.check_sparse_checkout_closure(self.root)
        self.assertTrue(
            any("sparse-checkout missing target" in e and "ut-review-checklist.md" in e for e in errs)
        )

        # Adding .claude/knowledge/review to multi-line sparse-checkout fixes it.
        _write(
            self.root / ".github" / "workflows" / "ut_refactor_review.yml",
            "jobs:\n"
            "  ut-review:\n"
            "    steps:\n"
            "      - name: Local\n"
            "        uses: actions/checkout@v7\n"
            "        with:\n"
            "          path: torch-xpu-ops\n"
            "          sparse-checkout: |\n"
            "            .claude/skills/ut-refactor-review\n"
            "            .claude/knowledge/review\n",
        )
        self.assertEqual(csr.check_sparse_checkout_closure(self.root), [])

    def test_ci_ref_check_ignores_external_repo_and_catches_broken_local(self) -> None:
        _write(
            self.root / ".github" / "copilot-instructions.md",
            "External: pytorch/.claude/skills/nonexistent/SKILL.md\n"
            "Local broken: .claude/skills/nonexistent/SKILL.md\n",
        )
        errs = csr.check_ci_and_doc_refs(self.root)
        self.assertEqual(len(errs), 1)
        self.assertIn(".claude/skills/nonexistent/SKILL.md", errs[0])

    def test_contracts_catch_missing_labels_and_registry_mismatch(self) -> None:
        (self.root / ".claude" / "skills" / "label-issue" / "reference" / "labels.json").unlink()
        _write(
            self.root / ".claude" / "knowledge" / "domain" / "registry.md",
            "| domain | reference_file |\n"
            "|---|---|\n"
            "| `xpu-kernel` | `missing.md` |\n\n"
            "```json\n"
            '["other"]\n'
            "```\n",
        )
        errs = csr.check_contracts(self.root)
        self.assertTrue(any("LABELS_JSON" in e for e in errs))
        self.assertTrue(any("missing.md" in e for e in errs))
        self.assertTrue(any("JSON domain list" in e for e in errs))

    def test_feedback_valid_entries_and_fenced_examples_pass(self) -> None:
        fb = self.root / ".claude" / "skills" / "issue-handler" / "feedback"
        _write(
            fb / "rules.md",
            "# Rules\n\n"
            "```markdown\n"
            "### [R-999] Ignored fenced example without metadata\n"
            "```\n\n"
            "### [R-001] Use > 0 for SymInt non-zero checks\n\n"
            "- **Meta:** `source: scan (#5126 -> pytorch/pytorch#203198)` | "
            "`pattern_key: symint-gt-zero`\n"
            "- **When:** Checking non-negative SymInt sizes in Meta kernels.\n"
            "- **Do:** Prefer `> 0` / `sym_gt(0)` over `!= 0`.\n"
            "- **Except:** Signed sentinel values such as `-1` where `!= 0` is intended.\n"
            "- **Verify:** Add a symbolic shape test covering `0` and positive sizes.\n",
        )
        _write(
            fb / "forbidden.md",
            "# Forbidden\n\n"
            "### [F-001] Do not infer hardware capability via driver_version.split\n\n"
            "- **Meta:** `source: human (#4358)` | `pattern_key: no-driver-split` | "
            "`status: active`\n"
            "- **Why:** Fragile across driver formats and misclassifies hardware generations.\n"
            "- **Instead:** Use existing XPU device capability helpers.\n"
            "- **Except:** Explicit driver-version compatibility gates.\n",
        )
        _write(
            fb / "dismissed.md",
            "# Dismissed\n\n"
            "### [D-001] Single-PR rollout gating\n\n"
            "- **Meta:** `pattern_key: single-pr-rollout`\n"
            "- **Why dismissed:** One-off upstream release constraint.\n",
        )
        self.assertEqual(csr.check_issue_handler_feedback(self.root), [])

    def test_feedback_catches_cap_missing_meta_fields_and_duplicate_keys(self) -> None:
        fb = self.root / ".claude" / "skills" / "issue-handler" / "feedback"
        many_rules = "\n".join(
            f"### [R-{i:03d}] Rule {i}\n"
            f"- **Meta:** `source: scan (#{i} -> #{i + 100})` | `pattern_key: key-{i}`\n"
            f"- **When:** Condition {i}\n"
            f"- **Do:** Action {i}\n"
            f"- **Except:** Exception {i}\n"
            for i in range(1, csr.MAX_FEEDBACK_RULES + 2)
        )
        _write(fb / "rules.md", "# Rules\n\n" + many_rules)
        _write(
            fb / "forbidden.md",
            "# Forbidden\n\n"
            "### [R-001] Wrong prefix and bare source\n"
            "- **Meta:** `source: scan` | `pattern_key: key-1` | `status: invalid`\n"
            "- **Why:** Reason\n"
            "- **Instead:** Replacement\n\n"
            "### [F-001] Missing pattern key and bare human source\n"
            "- **Meta:** `source: human` | `status: active`\n"
            "- **Why:** Reason\n"
            "- **Instead:** Replacement\n"
            "- **Except:** Legitimate case\n\n"
            "### [F-001] Duplicate id with empty source parens\n"
            "- **Meta:** `source: scan ()` | `pattern_key: dup-ok` | "
            "`status: pending-cleanup`\n"
            "- **Why:** Reason\n"
            "- **Instead:** Replacement\n"
            "- **Except:** Legitimate case\n",
        )
        _write(
            fb / "dismissed.md",
            "# Dismissed\n\n"
            "### [D-001] Conflicts with forbidden key and misses reason\n"
            "- **Meta:** `pattern_key: dup-ok`\n",
        )
        errs = csr.check_issue_handler_feedback(self.root)
        self.assertTrue(any("cap is 25" in e for e in errs))
        self.assertTrue(any("must start with 'F-'" in e for e in errs))
        self.assertEqual(
            sum("missing required `source: human|scan (<#ref>)`" in e for e in errs), 3
        )
        self.assertTrue(any("invalid status 'invalid'" in e for e in errs))
        self.assertTrue(any("missing required `pattern_key:" in e for e in errs))
        self.assertTrue(any("duplicate entry ID 'F-001'" in e for e in errs))
        self.assertTrue(any("duplicate pattern_key 'key-1'" in e for e in errs))
        self.assertTrue(any("duplicate pattern_key 'dup-ok'" in e for e in errs))
        self.assertTrue(any("missing required `- **Except:**`" in e for e in errs))
        self.assertTrue(
            any("missing required `- **Why dismissed:**`" in e for e in errs)
        )

    def test_feedback_rejects_malformed_headings(self) -> None:
        fb = self.root / ".claude" / "skills" / "issue-handler" / "feedback"
        _write(
            fb / "rules.md",
            "# Rules\n\n"
            "## Rules\n\n"
            "### [R-01] Too few digits\n"
            "### R-002 Missing brackets\n"
            "### [r-003] Lowercase prefix\n"
            "## [R-004] Wrong heading level\n",
        )
        errs = csr.check_issue_handler_feedback(self.root)
        self.assertEqual(len(errs), 4)
        self.assertTrue(all("malformed entry heading" in e for e in errs))

    def test_feedback_rejects_missing_dir_file_and_nested_skill(self) -> None:
        fb = self.root / ".claude" / "skills" / "issue-handler" / "feedback"
        (fb / "dismissed.md").unlink()
        _write(fb / "SKILL.md", "---\nname: feedback\n---\n")
        self.assertTrue(
            any(
                "Missing feedback file" in e
                for e in csr.check_issue_handler_feedback(self.root)
            )
        )
        self.assertTrue(
            any("Nested SKILL.md not allowed" in e for e in csr.check_skills_layout(self.root))
        )
        shutil.rmtree(fb)
        self.assertTrue(
            any(
                "Missing feedback directory" in e
                for e in csr.check_issue_handler_feedback(self.root)
            )
        )


if __name__ == "__main__":
    unittest.main()
