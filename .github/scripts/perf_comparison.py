#!/usr/bin/env python3
"""
Performance comparison script.

Compare performance differences between target and baseline results.
Usage:
    python perf_comparison.py --target /path/to/xpu/performance/result/dir
                             --baseline /path/to/reference/dir
"""

import re
import os
import fnmatch
import argparse
import pandas as pd
from statistics import geometric_mean
from typing import Any, Optional


PERF_DROP_RATIO = 1.1
PERF_IMPROVE_RATIO = 0.9


def to_float(value: Any) -> Optional[float]:
    """Parse float value, stripping trailing 'x' and returning None on invalid."""
    if value is None or pd.isna(value):
        return None
    try:
        return float(str(value).strip().rstrip("x"))
    except ValueError:
        return None


def is_perf_row_passed(row: Optional[pd.Series]) -> bool:
    """Return True when row exists, status is not failed, and abs_latency > 0."""
    if row is None:
        return False
    status = row.get("status") if "status" in row else "pass"
    if status is not None and not pd.isna(status):
        status_str = str(status).strip()
        if status_str not in ("", "0") and "pass" not in status_str:
            return False
    inductor_lat = to_float(row.get("abs_latency"))
    return inductor_lat is not None and inductor_lat > 0


def classify_perf_row(
    xpu_value: Optional[pd.Series], refer_value: Optional[pd.Series]
) -> str:
    """
    Classify performance comparison row:
      - regressions: 'failed' (target null/failed, reference passed) or
        'drops' (either eager or inductor target / reference > 1.1)
      - improvements: 'passed' (target passed, reference null/failed) or
        'improves' (either eager or inductor target / reference < 0.9)
    """
    t_pass = is_perf_row_passed(xpu_value)
    r_pass = is_perf_row_passed(refer_value)
    if not t_pass and r_pass:
        return "failed"
    if t_pass and not r_pass:
        return "passed"
    if t_pass and r_pass:
        eager_ratio, inductor_ratio = calculate_comparison_ratios(
            xpu_value, refer_value
        )
        if (inductor_ratio > PERF_DROP_RATIO) or (eager_ratio > PERF_DROP_RATIO):
            return "drops"
        if (0 < inductor_ratio < PERF_IMPROVE_RATIO) or (
            0 < eager_ratio < PERF_IMPROVE_RATIO
        ):
            return "improves"
    return ""


def multiple_replace(text: str) -> str:
    """
    Apply multiple regex replacements to text.

    Args:
        text: Input text to process

    Returns:
        Processed text with replacements applied
    """
    filename = os.path.basename(text)
    regex_replacements = [
        (r"^inductor-(?:results-)?", ""),
        (r"-(?:xpu|cpu|cuda)(?:-[^-]+)?-performance\.csv$", ""),
        (r"-[^-]+-performance\.csv$", ""),
    ]
    for old_pattern, new_pattern in regex_replacements:
        filename = re.sub(old_pattern, new_pattern, filename, flags=re.IGNORECASE)
    return filename


def find_files(pattern: str, search_path: str) -> list[str]:
    """
    Find files matching pattern in directory tree.

    Args:
        pattern: File pattern to match
        search_path: Directory path to search

    Returns:
        List of matching file paths
    """
    matched_files = []
    for root, _, files in os.walk(search_path):
        for filename in files:
            if fnmatch.fnmatch(filename, pattern):
                matched_files.append(os.path.join(root, filename))
    return matched_files


def color_result(input_val: float) -> str:
    """
    Add color coding to performance latency ratio (target / baseline).

    Args:
        input_val: Performance latency ratio value (target / reference)

    Returns:
        Colored string representation
    """
    if input_val == -1:
        return str(input_val)
    elif input_val > PERF_DROP_RATIO:
        return f"🔴{input_val:.3f}"
    elif input_val < PERF_IMPROVE_RATIO:
        return f"🟢{input_val:.3f}"
    else:
        return f"{input_val:.3f}"


def blank_invalid_values(dataframe: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    """
    Round numeric columns and blank out non-positive values.

    Missing models are stored as -1 and models that failed to run report 0
    latency/speedup; neither carries meaning in the rendered report.

    Args:
        dataframe: DataFrame to clean
        numeric_columns: Columns holding latency/ratio values

    Returns:
        A copy of the DataFrame ready for rendering
    """
    cleaned = dataframe.copy()
    valid_cols = [c for c in numeric_columns if c in cleaned.columns]
    if valid_cols:
        values = cleaned[valid_cols].apply(pd.to_numeric, errors="coerce")
        cleaned[valid_cols] = values.round(3).mask(values.isna() | (values <= 0), '')
    return cleaned


def write_report(cases: pd.DataFrame, filename: str,
                 message: str, write_mode: str) -> None:
    """
    Helper function to write reports to HTML files.

    Args:
        cases: DataFrame to write
        filename: Output filename
        message: Header message
        write_mode: File write mode ('w' or 'a')
    """
    if not cases.empty:
        output = cases.to_html(index=False)
        with open(filename, write_mode, encoding='utf-8') as file:
            file.write(f"\n\n{message}\n\n{output}\n\n")


def calculate_latencies(value: Optional[pd.Series]) -> tuple[float, float, float]:
    """
    Calculate eager and inductor latencies from value row.

    Args:
        value: DataFrame row with performance data

    Returns:
        Tuple of (eager_latency, inductor_latency, inductor_vs_eager)
    """
    if not is_perf_row_passed(value):
        return -1.0, -1.0, -1.0

    inductor_latency = to_float(value.get("abs_latency")) or -1.0
    speedup = to_float(value.get("speedup")) or 0.0
    eager_latency = to_float(value.get("eager_latency"))
    if eager_latency is None or eager_latency <= 0:
        eager_latency = speedup * inductor_latency if inductor_latency > 0 and speedup > 0 else -1.0
    if speedup <= 0 and eager_latency > 0 and inductor_latency > 0:
        speedup = eager_latency / inductor_latency
    inductor_vs_eager = speedup if speedup > 0 else -1.0

    return eager_latency, inductor_latency, inductor_vs_eager


def find_matching_row(dataframe: pd.DataFrame, model_name: str) -> Optional[pd.Series]:
    """
    Find row for specific model in dataframe.

    Args:
        dataframe: DataFrame to search
        model_name: Model name to find

    Returns:
        Matching row or None if not found
    """
    if dataframe.empty or "name" not in dataframe.columns:
        return None
    matches = dataframe[dataframe["name"] == model_name]
    return matches.iloc[0] if not matches.empty else None


def calculate_comparison_ratios(xpu_value: Optional[pd.Series],
                               refer_value: Optional[pd.Series]) -> tuple[float, float]:
    """
    Calculate target / reference latency ratios between target and baseline.

    Args:
        xpu_value: Target performance data
        refer_value: Baseline performance data

    Returns:
        Tuple of (eager_ratio, inductor_ratio) where ratio = target / reference
    """
    if not is_perf_row_passed(xpu_value) or not is_perf_row_passed(refer_value):
        return 0.0, 0.0

    xpu_eager, xpu_inductor, _ = calculate_latencies(xpu_value)
    refer_eager, refer_inductor, _ = calculate_latencies(refer_value)
    eager_ratio = (
        xpu_eager / refer_eager
        if xpu_eager > 0 and refer_eager > 0
        else 0.0
    )
    inductor_ratio = (
        xpu_inductor / refer_inductor
        if xpu_inductor > 0 and refer_inductor > 0
        else 0.0
    )

    return eager_ratio, inductor_ratio


def load_category_data(search_path: str) -> dict[str, pd.DataFrame]:
    """
    Load and merge tier performance CSV files grouped by category.
    """
    grouped: dict[str, list[pd.DataFrame]] = {}
    for csv_file in sorted(find_files("*-performance.csv", search_path)):
        try:
            df = pd.read_csv(csv_file)
            if df.empty:
                continue
            if {"suite", "dtype", "mode"}.issubset(df.columns):
                first = df.iloc[0]
                category = f"{first['suite']}-{first['dtype']}-{first['mode']}"
            else:
                category = multiple_replace(csv_file)
            grouped.setdefault(category, []).append(df)
        except Exception as e:
            print(f"Error processing {csv_file}: {e}")
    return {
        category: pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["name"], keep="last")
        for category, dfs in grouped.items()
    }


def process_comparison_data(args: argparse.Namespace) -> tuple[list[list[Any]], list[str]]:
    """
    Process and compare performance data between target and baseline.

    Args:
        args: Command line arguments

    Returns:
        Tuple of (output_data, output_header)
    """
    output_header = [
        "Category", "Model", "Target eager", "Target inductor",
        "Inductor vs. Eager [Target]", "Baseline eager", "Baseline inductor",
        "Inductor vs. Eager [Baseline]", "Target vs. Baseline [Eager]",
        "Target vs. Baseline [Inductor]", "Status"
    ]
    output_data = []

    target_by_cat = load_category_data(args.target)
    baseline_by_cat = load_category_data(args.baseline)

    for category in sorted(target_by_cat):
        xpu_data = target_by_cat[category]
        if category in baseline_by_cat:
            process_matching_models(xpu_data, baseline_by_cat[category], category, output_data)
        else:
            process_target_only_models(xpu_data, category, output_data)

    # Process baseline-only categories if not in PR mode
    if not args.pr:
        for category in sorted(set(baseline_by_cat) - set(target_by_cat)):
            refer_data = baseline_by_cat[category]
            for model_name in sorted(refer_data["name"].dropna().tolist()):
                refer_value = find_matching_row(refer_data, model_name)
                if refer_value is not None:
                    refer_eager, refer_inductor, refer_ratio = calculate_latencies(refer_value)
                    status = classify_perf_row(None, refer_value)
                    output_data.append([
                        category, model_name,
                        -1, -1, -1,
                        refer_eager, refer_inductor,
                        refer_ratio, -1, -1, status
                    ])

    return output_data, output_header


def process_matching_models(xpu_data: pd.DataFrame, refer_data: pd.DataFrame,
                           category: str, output_data: list[list[Any]]) -> None:
    """
    Process models that exist in target and/or baseline for a category.
    """
    xpu_names = set(xpu_data["name"].dropna().tolist()) if "name" in xpu_data.columns else set()
    refer_names = set(refer_data["name"].dropna().tolist()) if "name" in refer_data.columns else set()
    all_names = sorted(xpu_names | refer_names)

    for model_name in all_names:
        xpu_value = find_matching_row(xpu_data, model_name)
        refer_value = find_matching_row(refer_data, model_name)

        (xpu_eager, xpu_inductor, xpu_ratio) = calculate_latencies(xpu_value)
        (refer_eager, refer_inductor, refer_ratio) = calculate_latencies(refer_value)
        eager_ratio, inductor_ratio = calculate_comparison_ratios(xpu_value, refer_value)
        status = classify_perf_row(xpu_value, refer_value)

        output_data.append([
            category, model_name,
            xpu_eager, xpu_inductor, xpu_ratio,
            refer_eager, refer_inductor, refer_ratio,
            eager_ratio, inductor_ratio, status
        ])


def process_target_only_models(xpu_data: pd.DataFrame, category: str,
                              output_data: list[list[Any]]) -> None:
    """
    Process models that only exist in target data.
    """
    for model_name in sorted(xpu_data["name"].dropna().tolist()):
        xpu_value = find_matching_row(xpu_data, model_name)
        if xpu_value is not None:
            xpu_eager, xpu_inductor, xpu_ratio = calculate_latencies(xpu_value)
            status = classify_perf_row(xpu_value, None)
            output_data.append([
                category, model_name,
                xpu_eager, xpu_inductor, xpu_ratio,
                -1, -1, -1, -1, -1, status
            ])


def generate_summary(output_data: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """
    Generate performance summary statistics.

    Args:
        output_data: Processed performance data
        args: Command line arguments

    Returns:
        DataFrame with summary statistics
    """
    geomean_results = {
        "all": [],
        "huggingface": [],
        "timm_models": [],
        "torchbench": [],
        "key_models": []
    }

    comparison_columns = [
        "Target vs. Baseline [Inductor]",
        "Target vs. Baseline [Eager]",
        "Inductor vs. Eager [Target]"
    ]
    comparison_data = output_data.loc[
        (output_data['Target inductor'] > 0) & (output_data['Baseline inductor'] > 0)
    ]

    for column_name in comparison_columns:
        # Overall geometric mean
        valid_data = [
            row[column_name] for _, row in comparison_data.iterrows()
            if row[column_name] > 0
        ]
        geomean_results["all"].append(
            color_result(geometric_mean(valid_data)) if valid_data else None
        )

        # Per-category geometric means
        for category in ["huggingface", "timm_models", "torchbench", "key_models"]:
            category_data = [
                row[column_name] for _, row in comparison_data.iterrows()
                if (row[column_name] > 0 and
                    re.match(category, row["Category"]))
            ]
            geomean_results[category].append(
                color_result(geometric_mean(category_data)) if category_data else None
            )

    # Filter out empty categories
    geomean_results = {k: v for k, v in geomean_results.items() if any(v)}

    return pd.DataFrame(geomean_results, index=comparison_columns).T


def generate_regression_reports(output_data: pd.DataFrame, args: argparse.Namespace) -> None:
    """
    Generate regression analysis reports according to DB comparison criteria:
      - failed: target is null or failed, reference passed
      - drops: target and reference passed, target / reference ratio > 1.1
    """
    numeric_cols = [c for c in output_data.columns[2:] if c != "Status"]
    regression_cases = output_data.loc[output_data["Status"].isin(["failed", "drops"])]

    write_report(
        blank_invalid_values(regression_cases, numeric_cols),
        "performance.regression.html",
        "#### Performance Regression (failed and drops)",
        "w",
    )

    if args.pr:
        generate_pr_report(output_data)


def generate_pr_report(output_data: pd.DataFrame) -> None:
    """
    Generate PR-specific performance regression report (failed and drops).
    """
    pr_cols = [
        "Category",
        "Model",
        "Target inductor",
        "Baseline inductor",
        "Target vs. Baseline [Eager]",
        "Target vs. Baseline [Inductor]",
        "Status",
    ]
    numeric_cols = [
        "Target inductor",
        "Baseline inductor",
        "Target vs. Baseline [Eager]",
        "Target vs. Baseline [Inductor]",
    ]
    failed_cases = output_data.loc[output_data["Status"] == "failed", pr_cols]
    drop_cases = output_data.loc[output_data["Status"] == "drops", pr_cols]

    if not failed_cases.empty or not drop_cases.empty:
        with open("performance.regression.pr.html", "w", encoding="utf-8") as f:
            f.write("\n### Performance outliers, please check!\n")

        write_report(
            blank_invalid_values(failed_cases, numeric_cols),
            "performance.regression.pr.html",
            "- 🔴 Failed (target is null or failed, reference passed)",
            "a",
        )
        write_report(
            blank_invalid_values(drop_cases, numeric_cols),
            "performance.regression.pr.html",
            f"- 🔴 Drops (target / reference ratio > {PERF_DROP_RATIO})",
            "a",
        )


def main():
    """Main function to run performance comparison."""
    args = argparse.ArgumentParser(
        description="Performance Analysis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    args.add_argument(
        "--target",
        required=True,
        help="XPU performance result csv files directory"
    )
    args.add_argument(
        "--baseline",
        required=True,
        help="XPU reference result csv files directory"
    )
    args.add_argument(
        "--pr",
        action="store_true",
        help="Only show results that XPU has"
    )
    args = args.parse_args()

    # Process comparison data
    output_data, output_header = process_comparison_data(args)
    output_df = pd.DataFrame(output_data, columns=output_header)

    # Sort by performance ratios (highest latency ratio / drops first)
    output_df = output_df.sort_values(
        ['Target vs. Baseline [Inductor]', 'Target vs. Baseline [Eager]'],
        ascending=[False, False]
    )

    # Generate summary report
    summary_df = generate_summary(output_df, args)
    with open('performance.summary.html', 'w', encoding='utf-8') as f:
        f.write("\n\n#### Performance Summary\n\n" + summary_df.to_html(header=True) + "\n\n")

    # Generate detailed report
    numeric_cols = [c for c in output_header[2:] if c != "Status"]
    output_df_clean = blank_invalid_values(output_df, numeric_cols)
    with open('performance.details.html', 'w', encoding='utf-8') as f:
        f.write("\n\n#### Performance Details\n\n" + output_df_clean.to_html(index=False) + "\n\n")

    # Generate regression reports
    generate_regression_reports(output_df, args)

    print("Performance comparison completed!")
    print(f"Processed {len(output_df)} model comparisons")


if __name__ == "__main__":
    main()
