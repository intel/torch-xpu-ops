# Copyright 2020-2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Shared scope definitions, alias tables, and CI workflow resolvers for XPU test scopes."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import json
from pathlib import Path
import re
import sys

try:
    import yaml

    _YAML_ERROR: type[Exception] = yaml.YAMLError
except ImportError:  # pragma: no cover - stdlib fallback for bare ubuntu-24.04 config jobs
    yaml = None  # type: ignore[assignment]
    _YAML_ERROR = ValueError

BENCHMARKS_DIR = Path(__file__).resolve().parent

PRIORITY_TIERS: tuple[str, ...] = ("p0", "p1", "p2")
ACCEPTANCE_COMPONENTS: tuple[str, ...] = (
    "onednn",
    "sycltla",
    "triton-xpu",
    "neo",
    "igc",
    "l0",
    "driver",
    "compiler",
    "onemkl",
    "oneccl",
    "pti",
    "omix",
)
SCOPE_ALIASES: dict[str, str] = {
    "triton": "triton-xpu",
    "sycl-tla": "sycltla",
    "level-zero": "l0",
    "umd": "neo",
}
# Bidirectional aliases between legacy P0 group names and unified 6-category UT group names.
GROUP_ALIASES: dict[str, tuple[str, ...]] = {
    "inductor": ("upstream_inductor",),
    "upstream_inductor": ("inductor",),
    "non-inductor": ("op_ut",),
    "op_ut": ("non-inductor",),
    "profiling": ("xpu_profiling", "basic"),
    "xpu_profiling": ("profiling", "basic"),
    "basic": ("profiling", "xpu_profiling"),
    "distributed": ("xpu_distributed",),
    "xpu_distributed": ("distributed",),
}
E2E_SUITE_ORDER: tuple[str, ...] = ("huggingface", "timm_models", "torchbench", "pt2e", "key_models")
# PR CI (`pull.yml`) runs `p0` excluding `upstream_inductor` and `upstream_distributed`.
CI_EXCLUDED_UT_GROUPS: tuple[str, ...] = ("upstream_inductor", "inductor", "upstream_distributed")
CI_DISTRIBUTED_UT_GROUPS: tuple[str, ...] = ("distributed", "xpu_distributed")


def normalize_component(name: str) -> str:
    low = name.strip().lower().removeprefix("acceptance/").removeprefix("acceptance_")
    return SCOPE_ALIASES.get(low, low)


def resolve_group_name(requested: str, available: Iterable[str]) -> str | None:
    """Resolve `requested` against `available` group names, consulting bidirectional `GROUP_ALIASES`."""
    avail_list = list(available)
    avail_set = set(avail_list)
    if requested in avail_set:
        return requested
    for candidate in GROUP_ALIASES.get(requested, ()):
        if candidate in avail_set:
            return candidate
    return None


def _split_raw_tokens(scope_spec: str) -> list[str]:
    out: list[str] = []
    for chunk in scope_spec.replace(",", " ").split():
        if "." in chunk and not chunk.startswith(".") and not chunk.endswith("."):
            out.extend(part for part in chunk.split(".") if part)
        else:
            out.append(chunk)
    return out


def expand_scope_tokens(
    scope_spec: str,
    benchmarks_dir: Path = BENCHMARKS_DIR,
) -> list[tuple[str, str, Path]]:
    """Expand comma-, space-, or dot-separated scope tokens into `(kind, label, scope_dir)` tuples."""
    resolved: list[tuple[str, str, Path]] = []
    seen: set[str] = set()
    for raw in _split_raw_tokens(scope_spec):
        tokens = PRIORITY_TIERS if raw.lower() == "full" else (raw,)
        for tok in tokens:
            low = tok.lower()
            is_acc = low.startswith(("acceptance/", "acceptance_"))
            clean = SCOPE_ALIASES.get(
                low.removeprefix("acceptance/").removeprefix("acceptance_"),
                low.removeprefix("acceptance/").removeprefix("acceptance_"),
            )
            if not is_acc and clean in PRIORITY_TIERS:
                kind, label, sdir = "tier", clean, benchmarks_dir / clean
            elif clean in ACCEPTANCE_COMPONENTS or (benchmarks_dir / "acceptance" / clean).is_dir():
                kind, label, sdir = "acceptance", f"acceptance/{clean}", benchmarks_dir / "acceptance" / clean
            else:
                valid = ", ".join((*PRIORITY_TIERS, "full", *ACCEPTANCE_COMPONENTS))
                raise ValueError(f"Unknown test scope {tok!r}; expected one of: {valid}")
            if label not in seen:
                seen.add(label)
                resolved.append((kind, label, sdir))
    if not resolved:
        raise ValueError("--test-scope requires at least one scope")
    return resolved


def format_scoped_ut_job(scope_labels: Iterable[str], group: str = "") -> str:
    """Format a comma- and colon-free UT matrix job name (`scope_<scopes>__<group>`)."""
    slugs = [lbl.removeprefix("acceptance/") for lbl in scope_labels]
    joined = ".".join(dict.fromkeys(slugs))
    return f"scope_{joined}__{group}" if group else f"scope_{joined}"


def parse_scoped_ut_job(ut_name: str) -> tuple[str, str] | None:
    """Parse `acceptance_<comp>` or `scope_<scopes>[__<group>]` into `(scope_spec, ut_groups)`."""
    if ut_name.startswith("acceptance_"):
        comp = normalize_component(ut_name.removeprefix("acceptance_"))
        return f"acceptance/{comp}", ""
    if ut_name.startswith("scope_"):
        spec = ut_name.removeprefix("scope_")
        if "__" in spec:
            raw_scopes, group = spec.split("__", 1)
        elif ":" in spec:
            raw_scopes, group = spec.split(":", 1)
        else:
            raw_scopes, group = spec, ""
        scope_csv = ",".join(part for part in raw_scopes.replace(",", ".").split(".") if part)
        return scope_csv, group
    return None


def resolve_acceptance_workflow(
    component: str,
    pattern: str = "test_pt",
    benchmarks_dir: Path = BENCHMARKS_DIR,
) -> dict[str, str]:
    """Resolve `acceptance_ondemand.yml` UT and E2E scope targets with safe fallback when unpopulated."""
    canonical = normalize_component(component)
    if canonical not in ACCEPTANCE_COMPONENTS and not (benchmarks_dir / "acceptance" / canonical).is_dir():
        raise ValueError(f"Unknown acceptance component {component!r}; expected one of: {', '.join(ACCEPTANCE_COMPONENTS)}")

    if pattern == "test_pt_smoke":
        return {
            "component_scope": canonical,
            "ut_scope": "op_regression",
            "e2e_scope": "p0",
            "e2e_suites": "huggingface",
            "has_e2e": "true",
            "fallback": "false",
        }

    sdir = benchmarks_dir / "acceptance" / canonical
    if not sdir.is_dir():
        fallback_suites = ",".join(list_e2e_suites("p0", benchmarks_dir)) or "huggingface,timm_models,torchbench"
        return {
            "component_scope": canonical,
            "ut_scope": "xpu_p0",
            "e2e_scope": "p0",
            "e2e_suites": fallback_suites,
            "has_e2e": "true",
            "fallback": "true",
        }

    has_ut = (sdir / "ut.yml").is_file()
    has_e2e = (sdir / "e2e.yaml").is_file() or (sdir / "config.yaml").is_file()
    if pattern == "test_pt_e2e" and not has_e2e:
        raise ValueError(
            f"Component {canonical!r} defines a UT-only acceptance scope (no e2e.yaml); use test_pt or test_pt_ut."
        )
    if pattern in ("test_pt", "test_pt_ut") and not has_ut:
        raise FileNotFoundError(f"Missing ut.yml for component {canonical!r}: {sdir / 'ut.yml'}")

    suites_csv = ",".join(list_e2e_suites(f"acceptance/{canonical}", benchmarks_dir)) if has_e2e else ""
    return {
        "component_scope": canonical,
        "ut_scope": f"acceptance_{canonical}" if has_ut else "",
        "e2e_scope": f"acceptance/{canonical}" if has_e2e else "",
        "e2e_suites": suites_csv,
        "has_e2e": "true" if has_e2e else "false",
        "fallback": "false",
    }


def _load_yaml_top_sections(path: Path) -> dict[str, dict[str, object]]:
    """Load YAML mapping via PyYAML when available, with an indent-aware fallback for `groups`/`models`."""
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        loaded = yaml.safe_load(text)
        if loaded is None:
            return {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected YAML mapping in {path}")
        return loaded
    sections: dict[str, dict[str, object]] = {}
    current_top: str | None = None
    key_rx = re.compile(r"^([ ]*)([A-Za-z0-9_.-]+):(?:\s*(.*?))?\s*$")
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        m = key_rx.match(line)
        if not m:
            continue
        indent, key, rest = len(m.group(1)), m.group(2), m.group(3) or ""
        if indent == 0:
            current_top = key
            sections.setdefault(key, {})
        elif indent == 2 and current_top is not None:
            sections[current_top][key] = rest if rest not in ("", "[]", "~", "null") else True
    return sections


def resolve_nightly_workflow(
    scope_spec: str,
    benchmarks_dir: Path = BENCHMARKS_DIR,
) -> dict[str, object]:
    """Resolve `nightly_ondemand.yml` UT matrix jobs and E2E suites from on-disk scope YAML files."""
    expanded = expand_scope_tokens(scope_spec, benchmarks_dir)

    ut_labels: list[str] = []
    ut_groups: list[str] = []
    e2e_labels: list[str] = []
    e2e_suites: set[str] = set()

    for _, label, sdir in expanded:
        ut_file = sdir / "ut.yml"
        e2e_file = sdir / "e2e.yaml" if (sdir / "e2e.yaml").is_file() else (sdir / "config.yaml")
        has_any = False
        if ut_file.is_file():
            has_any = True
            cfg = _load_yaml_top_sections(ut_file)
            if not isinstance(cfg, dict) or not isinstance(cfg.get("groups"), dict) or not cfg["groups"]:
                raise ValueError(f"Invalid ut.yml structure in {ut_file}")
            ut_labels.append(label)
            for grp in cfg["groups"]:
                if grp not in ut_groups:
                    ut_groups.append(str(grp))
        if e2e_file.is_file():
            has_any = True
            cfg = _load_yaml_top_sections(e2e_file)
            if not isinstance(cfg, dict):
                raise ValueError(f"Invalid e2e.yaml structure in {e2e_file}")
            e2e_labels.append(label)
            models = cfg.get("models") or {}
            if isinstance(models, dict):
                e2e_suites.update(str(s) for s in models if models.get(s))
        if not has_any and scope_spec.strip().lower() != "full":
            raise FileNotFoundError(f"Scope {label!r} has neither ut.yml nor e2e.yaml under {sdir}")

    if not ut_labels and not e2e_labels:
        raise FileNotFoundError(f"No ut.yml or e2e.yaml files found for --test-scope {scope_spec!r}")

    ut_jobs = [format_scoped_ut_job(ut_labels, grp) for grp in ut_groups] if ut_labels else []
    ordered_suites = [s for s in E2E_SUITE_ORDER if s in e2e_suites]
    ordered_suites.extend(sorted(e2e_suites - set(E2E_SUITE_ORDER)))
    e2e_scope = "full" if tuple(e2e_labels) == PRIORITY_TIERS else ",".join(e2e_labels)

    return {
        "ut_jobs": ut_jobs,
        "suites": ordered_suites,
        "e2e_scope": e2e_scope,
    }


def _as_list(value: object, default: list[str] | None = None) -> list[str]:
    if value is None:
        return list(default or [])
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    if isinstance(value, str):
        return [part.strip() for part in value.replace(",", " ").split() if part.strip()]
    return [str(value)]


def _load_e2e_config(path: Path) -> dict[str, object]:
    if yaml is None:
        raise ValueError(f"PyYAML is required to resolve {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return loaded


def _scope_e2e_file(sdir: Path) -> Path:
    e2e = sdir / "e2e.yaml"
    return e2e if e2e.is_file() else (sdir / "config.yaml")


def list_e2e_suites(
    scope_spec: str,
    benchmarks_dir: Path = BENCHMARKS_DIR,
) -> list[str]:
    """Return ordered E2E suites defined in a scope's e2e.yaml `models` section."""
    suites: list[str] = []
    for _, _, sdir in expand_scope_tokens(scope_spec, benchmarks_dir):
        e2e_file = _scope_e2e_file(sdir)
        if not e2e_file.is_file():
            continue
        cfg = _load_yaml_top_sections(e2e_file)
        if not isinstance(cfg, dict):
            continue
        models = cfg.get("models") or {}
        if isinstance(models, dict):
            for suite, value in models.items():
                if value and str(suite) not in suites:
                    suites.append(str(suite))
    ordered = [suite for suite in E2E_SUITE_ORDER if suite in suites]
    ordered.extend(sorted(set(suites) - set(E2E_SUITE_ORDER)))
    return ordered


def resolve_key_models_scope(
    scope_spec: str,
    benchmarks_dir: Path = BENCHMARKS_DIR,
) -> dict[str, str]:
    """Resolve key_models suite dtypes/models/scenarios/protocol for a test scope.

    Returns comma-joined `dtypes`, `scenarios`, and `models`, a `present`
    true/false flag, and `protocol` (`short` only for scope p0, `long` otherwise).
    """
    expanded = expand_scope_tokens(scope_spec, benchmarks_dir)
    dtypes: list[str] = []
    scenarios: list[str] = []
    models: list[str] = []
    present = False
    for _, _, sdir in expanded:
        e2e_file = _scope_e2e_file(sdir)
        if not e2e_file.is_file():
            continue
        cfg = _load_e2e_config(e2e_file)
        top_models = cfg.get("models") or {}
        if not isinstance(top_models, dict):
            continue
        km_models = top_models.get("key_models")
        if not isinstance(km_models, dict) or not km_models.get("inference"):
            continue
        configs = cfg.get("configs") or {}
        if not isinstance(configs, dict) or not configs:
            continue
        default_suite = _as_list(cfg.get("suite"))
        default_mode = _as_list(cfg.get("mode"), ["training", "inference"])
        default_dtype = _as_list(cfg.get("dtype"))
        default_scenario = _as_list(cfg.get("scenario"), ["accuracy", "performance"])
        for group in configs.values():
            if not isinstance(group, dict):
                continue
            suites = _as_list(group.get("suite"), default_suite)
            modes = _as_list(group.get("mode"), default_mode)
            if "key_models" not in suites or "inference" not in modes:
                continue
            group_models = group.get("models")
            models_src = group_models if isinstance(group_models, dict) else top_models
            group_km = models_src.get("key_models") if isinstance(models_src, dict) else None
            if not isinstance(group_km, dict):
                continue
            inf_models = _as_list(group_km.get("inference"))
            if not inf_models:
                continue
            present = True
            for dt in _as_list(group.get("dtype"), default_dtype):
                if dt not in dtypes:
                    dtypes.append(dt)
            for scenario in _as_list(group.get("scenario"), default_scenario):
                if scenario not in scenarios:
                    scenarios.append(scenario)
            for model in inf_models:
                if model not in models:
                    models.append(model)
    short = len(expanded) == 1 and expanded[0][1] == "p0"
    return {
        "present": "true" if present else "false",
        "dtypes": ",".join(dtypes),
        "scenarios": ",".join(scenarios),
        "models": ",".join(models),
        "protocol": "short" if short else "long",
    }


def resolve_ci_workflow(benchmarks_dir: Path = BENCHMARKS_DIR) -> dict[str, object]:
    """Resolve `pull.yml` (`CI`) from `p0`, excluding `upstream_inductor` and `upstream_distributed`."""
    p0_dir = benchmarks_dir / "p0"
    ut_file = p0_dir / "ut.yml"
    if not ut_file.is_file():
        raise FileNotFoundError(f"Missing p0 UT scope file: {ut_file}")
    cfg = _load_yaml_top_sections(ut_file)
    if not isinstance(cfg, dict) or not isinstance(cfg.get("groups"), dict) or not cfg["groups"]:
        raise ValueError(f"Invalid ut.yml structure in {ut_file}")

    ut_jobs: list[str] = []
    dist_jobs: list[str] = []
    for raw_grp in cfg["groups"]:
        grp = str(raw_grp)
        if grp in CI_EXCLUDED_UT_GROUPS:
            continue
        job_name = format_scoped_ut_job(("p0",), grp)
        if grp in CI_DISTRIBUTED_UT_GROUPS:
            dist_jobs.append(job_name)
        else:
            ut_jobs.append(job_name)

    suites = list_e2e_suites("p0", benchmarks_dir)
    return {
        "ut_jobs": ut_jobs,
        "dist_jobs": dist_jobs,
        "suites": suites,
        "e2e_scope": "p0",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ci = sub.add_parser("ci", help="Resolve pull.yml p0 matrix JSON outputs (excluding upstream_inductor/upstream_distributed)")
    p_ci.add_argument("--benchmarks-dir", type=Path, default=BENCHMARKS_DIR)

    p_acc = sub.add_parser("acceptance", help="Resolve acceptance_ondemand.yml scope outputs")
    p_acc.add_argument("--component", required=True)
    p_acc.add_argument("--pattern", default="test_pt")
    p_acc.add_argument("--benchmarks-dir", type=Path, default=BENCHMARKS_DIR)

    p_nig = sub.add_parser("nightly", help="Resolve nightly_ondemand.yml matrix JSON outputs")
    p_nig.add_argument("--test-scope", required=True)
    p_nig.add_argument("--benchmarks-dir", type=Path, default=BENCHMARKS_DIR)

    p_km = sub.add_parser("key-models", help="Resolve key_models dtypes/models/scenarios for a test scope")
    p_km.add_argument("--test-scope", required=True)
    p_km.add_argument("--benchmarks-dir", type=Path, default=BENCHMARKS_DIR)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "ci":
            res = resolve_ci_workflow(args.benchmarks_dir)
            print(f"ut_json={json.dumps(res['ut_jobs'], separators=(',', ':'))}")
            print(f"dist_json={json.dumps(res['dist_jobs'], separators=(',', ':'))}")
            print(f"suite_json={json.dumps(res['suites'], separators=(',', ':'))}")
            print(f"e2e_scope={res['e2e_scope']}")
        elif args.cmd == "acceptance":
            res = resolve_acceptance_workflow(args.component, args.pattern, args.benchmarks_dir)
            for k, v in res.items():
                print(f"{k}={v}")
        elif args.cmd == "nightly":
            res = resolve_nightly_workflow(args.test_scope, args.benchmarks_dir)
            print(f"ut_json={json.dumps(res['ut_jobs'], separators=(',', ':'))}")
            print(f"suite_json={json.dumps(res['suites'], separators=(',', ':'))}")
            print(f"e2e_scope={res['e2e_scope']}")
        elif args.cmd == "key-models":
            res = resolve_key_models_scope(args.test_scope, args.benchmarks_dir)
            for key, value in res.items():
                print(f"{key}={value}")
    except (ValueError, FileNotFoundError, _YAML_ERROR) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
