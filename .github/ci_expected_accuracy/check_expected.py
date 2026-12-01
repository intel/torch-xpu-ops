#!/usr/bin/env python3
"""
Accuracy Check Script
Compares test results against reference data and calculates pass rates.
Reference last updated: https://github.com/intel/torch-xpu-ops/pull/1223
"""

import csv
import json
import argparse
import pandas as pd
from pathlib import Path


def load_data(csv_file):
    """Load CSV file with comment support."""
    try:
        return pd.read_csv(csv_file, comment='#')
    except pd.errors.ParserError:
        # Older runner CSVs have rows wider than the header; name the extra cells extra_<n>.
        with open(csv_file, newline='', encoding='utf-8') as f:
            rows = [r for r in csv.reader(f) if r and not r[0].startswith('#')]
        header, data = rows[0], rows[1:]
        width = max(len(r) for r in rows)
        header += [f"extra_{i}" for i in range(len(header), width)]
        return pd.DataFrame([r + [None] * (width - len(r)) for r in data], columns=header)


def find_model_row(dataframe, model_name):
    """Find row for a specific model in dataframe."""
    matches = dataframe[dataframe['name'] == model_name]
    return matches.iloc[0] if not matches.empty else None


def get_test_result(data, suite, dtype, mode, model):
    """
    Get test result for specific test configuration.

    Args:
        data: JSON data containing test results
        suite: Test suite name
        dtype: Data type
        mode: Inference or training mode
        model: Model name

    Returns:
        Test result or "N/A" if not found
    """
    for issue in data:
        for row in issue.get('table_rows', []):
            if len(row) >= 6 and row[:4] == [suite, dtype, mode, model]:
                return row[4]
    return "N/A"


def is_tracked(data, suite, dtype, mode, model):
    """Return True if an issue table lists this suite/dtype/mode/model."""
    return any(
        row[:4] == [suite, dtype, mode, model]
        for issue in data for row in issue.get('table_rows', [])
    )


def load_known_data(issue_file):
    """Load known test data from JSON file."""
    try:
        with open(issue_file, encoding='utf-8') as file:
            return json.load(file)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error loading known data from {issue_file}: {e}")
        return []


def update_reference_dataframe(refer_data, model_name, dtype, accuracy):
    """
    Update reference dataframe with new or updated model results.

    Args:
        refer_data: Reference dataframe to update
        model_name: Name of the model to update
        dtype: Data type column to update
        accuracy: Accuracy value to set

    Returns:
        Updated dataframe
    """
    mask = refer_data['name'] == model_name
    if mask.any():
        refer_data.loc[mask, dtype] = accuracy
    else:
        new_row = {'name': model_name, dtype: accuracy}
        refer_data = pd.concat([refer_data, pd.DataFrame([new_row])], ignore_index=True)
    return refer_data


def extract_accuracy(row, column="accuracy"):
    """Extract accuracy string from a DataFrame row, falling back to status when padded with '0'."""
    if row is None:
        return "N/A"
    val = row.get(column) if column in row else None
    if pd.isna(val) or str(val).strip() in ("", "0", "nan"):
        status = row.get("status") if "status" in row else None
        if status is not None and not pd.isna(status) and str(status).strip() not in ("", "0", "nan"):
            return str(status).strip()
        return "N/A"
    return str(val).strip()


def categorize_db_model(test_accuracy, refer_accuracy):
    """
    Categorize a model against DB reference:
      - regression (failed): target is null or does not contain 'pass', reference contains 'pass'
      - improvement (passed): target contains 'pass', reference is null or does not contain 'pass'
    """
    t_pass = test_accuracy is not None and test_accuracy != "N/A" and "pass" in str(test_accuracy)
    r_pass = refer_accuracy is not None and refer_accuracy != "N/A" and "pass" in str(refer_accuracy)
    if not t_pass and r_pass:
        return "real_failed", False
    if t_pass and not r_pass:
        return "new_pass", False
    if t_pass and r_pass:
        return "passed", False
    return "expected_failed", False


def categorize_model(model_name, test_accuracy, refer_accuracy, known_accuracy, skipped_models):
    """
    Categorize a model based on its test results.

    Returns:
        tuple: (category, should_update_reference)
    """
    if any(term in model_name for term in skipped_models):
        return "skipped", False

    if test_accuracy == "N/A":
        return "lost", False
    elif 'pass' in test_accuracy:
        if refer_accuracy == "N/A":
            return "new", True
        elif 'pass' not in refer_accuracy:
            return "new_pass", True
        return "passed", False
    elif 'timeout' in test_accuracy:
        if refer_accuracy == "N/A":
            return "new", True
        return "timeout", False
    else:  # Failed cases
        if refer_accuracy == "N/A":
            return "expected_failed", True
        elif "pass" in refer_accuracy and known_accuracy != test_accuracy:
            return "real_failed", True
        else:
            if test_accuracy != refer_accuracy:
                return "expected_failed", True
            return "expected_failed", False


def print_results_summary(suite, dtype, mode, categories):
    """Print formatted summary of results."""
    print(f"============ Summary for {suite} {dtype} {mode} accuracy ============")
    print(f"Total models: {len(categories['all_models'])}")
    print(f"Passed models: {len(categories['passed'])}")
    print(f"Real failed models: {len(categories['real_failed'])} , {categories['real_failed']}")
    print(f"Expected failed models: {len(categories['expected_failed'])} , {categories['expected_failed']}")
    print(f"Warning timeout models: {len(categories['timeout'])} , {categories['timeout']}")
    print(f"New models: {len(categories['new'])} , {categories['new']}")
    print(f"Failed to passed models: {len(categories['new_pass'])} , {categories['new_pass']}")
    print(f"Skipped check models: {len(categories['skipped'])} , {categories['skipped']}")
    print(f"Not run/in models: {len(categories['lost'])} , {categories['lost']}")

    total_models = len(categories['all_models'])
    passed_count = len(categories['passed']) + len(categories['new_pass'])
    if total_models > 0:
        pass_rate = passed_count / total_models * 100
        print(f"Pass rate: {pass_rate:.2f}%")


def load_refer_csv(refer_file):
    """Load reference CSV file if present, returning an empty DataFrame when missing."""
    if refer_file and Path(refer_file).is_file():
        return load_data(refer_file)
    return pd.DataFrame(columns=["name", "accuracy"])


def main():
    """Main function to run accuracy comparison."""
    parser = argparse.ArgumentParser(
        description="Accuracy Check",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--driver", type=str, default="rolling", help="rolling or lts")
    parser.add_argument("--category", type=str, default="inductor", help="inductor")
    parser.add_argument("--suite", type=str, required=True, help="huggingface, timm_models or torchbench")
    parser.add_argument("--mode", type=str, required=True, help="inference or training")
    parser.add_argument("--dtype", type=str, required=True, help="float32, bfloat16, float16, amp_bf16 or amp_fp16")
    parser.add_argument("--csv_file", type=str, required=True, help="Test results CSV file path")
    parser.add_argument("--refer_file", type=str, default="", help="Reference results CSV file path from DB")
    parser.add_argument("--issue_file", type=str, default="", help="Known test data JSON file path")
    parser.add_argument('--update', action='store_true', help="Whether to update new pass and new failed info")

    args = parser.parse_args()

    # Load data files
    test_data = load_refer_csv(args.csv_file)
    suite, dtype, mode = args.suite, args.dtype, args.mode
    use_db_reference = bool(args.refer_file) or not args.issue_file

    if use_db_reference:
        refer_file = Path(args.refer_file) if args.refer_file else None
        refer_data = load_refer_csv(refer_file)
        refer_col = "accuracy" if "accuracy" in refer_data.columns else args.dtype
        test_known_data = []
        skip_data = []
    else:
        test_known_data = load_known_data(args.issue_file)
        skip_labels = {'skipped', 'skipped_bmg', 'random'}
        skip_data = [i for i in test_known_data if skip_labels & set(i.get('labels', []))]
        current_path = Path(__file__).parent.resolve()
        refer_filename = f"{args.category}_{args.suite}_{args.mode}.csv"
        refer_file = current_path / args.driver / refer_filename
        refer_data = load_data(refer_file)
        refer_col = args.dtype

    # Get model names
    test_names = test_data['name'].dropna().tolist() if 'name' in test_data.columns else []
    refer_names = refer_data['name'].dropna().tolist() if 'name' in refer_data.columns else []
    model_names = sorted(set(refer_names + test_names))

    # Initialize result categories
    categories = {
        'all_models': list(model_names),
        'passed': [],
        'real_failed': [],
        'expected_failed': [],
        'new': [],
        'new_pass': [],
        'lost': [],
        'skipped': [],
        'timeout': []
    }
    # detectron2: cuda not run it
    # torchrec_dlrm: fbgemm_gpu not incompatable
    # stable_diffusion: stabilityai/stable-diffusion-2 is not a valid model identifier listed on 'https://huggingface.co/models'
    skipped_models = ['detectron2', 'torchrec_dlrm', 'stable_diffusion_text_encoder', 'stable_diffusion_unet']
    needs_update = False

    # Process each model
    for model_name in model_names:
        test_row = find_model_row(test_data, model_name)
        refer_row = find_model_row(refer_data, model_name)

        test_accuracy = extract_accuracy(test_row, "accuracy")
        refer_accuracy = extract_accuracy(refer_row, refer_col)

        if use_db_reference:
            category, should_update = categorize_db_model(test_accuracy, refer_accuracy)
        else:
            known_accuracy = get_test_result(test_known_data, suite, dtype, mode, model_name)
            if is_tracked(skip_data, suite, dtype, mode, model_name):
                category, should_update = "skipped", False
            else:
                category, should_update = categorize_model(
                    model_name, test_accuracy, refer_accuracy, known_accuracy, skipped_models
                )

        categories[category].append([model_name, test_accuracy])

        # Update reference data if needed
        if should_update and args.update and refer_file is not None:
            refer_data = update_reference_dataframe(
                refer_data, model_name, args.dtype, test_accuracy
            )
            needs_update = True

    # Print summary
    print_results_summary(args.suite, args.dtype, args.mode, categories)

    # Update reference CSV if requested
    if needs_update and refer_file is not None:
        refer_data.to_csv(refer_file, sep=',', encoding='utf-8', index=False)
        print(f"Reference file updated: {refer_file}")


if __name__ == "__main__":
    main()
