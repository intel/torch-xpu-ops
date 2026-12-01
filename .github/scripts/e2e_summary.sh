#!/usr/bin/env bash

set -euo pipefail

# Script: test_results_processor.sh
# Description: Process accuracy and performance test results for XPU operations

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly SCRIPT_DIR
SCRIPT_NAME="$(basename "$0")"
readonly SCRIPT_NAME
PYTHON_BIN="$(command -v python || command -v python3)"
readonly PYTHON_BIN

# Constants
readonly RED='🔴'
readonly GREEN='🟢'
readonly BLUE='🔵'
readonly YELLOW='🟡'

# Global state
accuracy_regression=0
performance_regression=0

main() {
    if [[ $# -ne 2 ]]; then
        echo "Usage: $0 <results_dir> <reference_dir>" >&2
        exit 1
    fi

    local results_dir="$1"
    local reference_dir="$2"

    validate_directories "$results_dir" "$reference_dir"
    cleanup_temp_files

    echo "Processing test results..."
    echo "Results: $results_dir, Reference: $reference_dir"

    process_accuracy "$results_dir" "$reference_dir"
    process_performance "$results_dir" "$reference_dir"
    generate_report

    echo "Processing completed"
}

validate_directories() {
    for dir in "$1" "$2"; do
        if [[ ! -d "$dir" ]]; then
            echo "Error: Directory not found: $dir" >&2
            exit 1
        fi
    done
}

cleanup_temp_files() {
    rm -rf /tmp/tmp-*.txt /tmp/tmp-*.json /tmp/tmp-merged-accuracy /tmp/tmp-merged-ref-accuracy
    rm -rf accuracy.*.html performance.*.html
}

# Merge tier CSVs (p0/p1/p2) so each (suite, dtype, mode) has one combined CSV.
merge_accuracy_csvs() {
    local results_dir="$1" merged_dir="$2"
    mkdir -p "$merged_dir"
    "$PYTHON_BIN" - "$results_dir" "$merged_dir" <<'PY'
import csv
import os
import sys

results_dir, merged_dir = sys.argv[1], sys.argv[2]
csv_files = sorted(
    os.path.join(root, f)
    for root, _, files in os.walk(results_dir)
    for f in files
    if f.endswith("-accuracy.csv")
)

groups = {}
headers = {}
for path in csv_files:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [[c.rstrip("\r") for c in r] for r in csv.reader(fh) if r]
    if len(rows) < 2:
        continue
    header, data = rows[0], rows[1:]
    name_idx = header.index("name") if "name" in header else 1
    suite_idx = header.index("suite") if "suite" in header else 3
    dtype_idx = header.index("dtype") if "dtype" in header else 4
    mode_idx = header.index("mode") if "mode" in header else 5
    for row in data:
        if len(row) <= max(name_idx, suite_idx, dtype_idx, mode_idx):
            continue
        key = (row[suite_idx], row[dtype_idx], row[mode_idx])
        headers.setdefault(key, header)
        groups.setdefault(key, {})[row[name_idx]] = row

for (suite, dtype, mode), by_model in sorted(groups.items()):
    out_path = os.path.join(
        merged_dir, f"inductor-{suite}-{dtype}-{mode}-xpu-accuracy.csv"
    )
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(headers[(suite, dtype, mode)])
        for model in sorted(by_model):
            writer.writerow(by_model[model])
PY
}

# Accuracy Processing
process_accuracy() {
    local results_dir="$1" reference_dir="$2"
    local merged_dir="/tmp/tmp-merged-accuracy"
    local merged_ref_dir="/tmp/tmp-merged-ref-accuracy"

    if [[ -z "$(find "$results_dir" -name "*-accuracy.csv" -print -quit)" ]]; then
        return
    fi

    echo "Processing accuracy results..."

    merge_accuracy_csvs "$results_dir" "$merged_dir"
    merge_accuracy_csvs "$reference_dir" "$merged_ref_dir"
    if [[ -z "$(find "$merged_dir" -name "*-accuracy.csv" -print -quit)" ]]; then
        return
    fi

    generate_accuracy_summary "$merged_dir" "$merged_ref_dir"
    generate_accuracy_details "$merged_dir" "$merged_ref_dir"
}

generate_accuracy_summary() {
    local results_dir="$1" reference_dir="$2"
    local check_file="$SCRIPT_DIR/../ci_expected_accuracy/check_expected.py"

    cat > accuracy.summary.html << EOF

#### accuracy

| Category | Total | Passed | Pass Rate | Failed | Xfailed | Timeout | New Passed | New Enabled | Not Run |
|----------|-------|--------|-----------|--------|---------|---------|------------|-------------|---------|
EOF

    while IFS= read -r csv_name; do
        [[ -z "$csv_name" ]] && continue
        process_csv_file "$check_file" "$results_dir/$csv_name" "$reference_dir/$csv_name"
    done < <(
        {
            find "$results_dir" -maxdepth 1 -name "*-accuracy.csv" -printf "%f\n"
            if [[ "${E2E_RUN_TYPE:-ci}" == "nightly" || "${E2E_RUN_TYPE:-ci}" == "weekly" ]]; then
                find "$reference_dir" -maxdepth 1 -name "*-accuracy.csv" -printf "%f\n"
            fi
        } | sort -u
    )
    echo -e "\n\n" >> accuracy.summary.html
}

process_csv_file() {
    local check_file="$1" csv_file="$2" refer_file="$3"
    local category suite mode dtype source_file="$csv_file"
    [[ ! -f "$source_file" ]] && source_file="$refer_file"
    [[ ! -f "$source_file" ]] && return

    IFS=, read -r suite dtype mode < <(
        "$PYTHON_BIN" - "$source_file" <<'PY'
import csv, sys
with open(sys.argv[1], newline="", encoding="utf-8") as fh:
    reader = csv.DictReader(fh)
    for row in reader:
        print(f"{row.get('suite','')},{row.get('dtype','')},{row.get('mode','')}")
        break
PY
    )
    [[ -z "$suite" ]] && return
    category="${suite}_${dtype}_${mode}"

    local tmp_file="/tmp/tmp-${suite}-${mode}-${dtype}.txt"

    "$PYTHON_BIN" "$check_file" \
        --suite "$suite" \
        --mode "$mode" \
        --dtype "$dtype" \
        --refer_file "$refer_file" \
        --csv_file "$csv_file" > "$tmp_file"

    local result
    result=$(parse_test_results "$tmp_file")
    echo "| $category | $result |" >> accuracy.summary.html
}

parse_test_results() {
    local tmp_file="$1"
    sed 's/, /,/g' "$tmp_file" | awk '
    BEGIN {
        total = passed = pass_rate = failed = xfail = timeout = 0
        new_passed = new_enabled = not_run = 0
    }
    /Total models:/ { total = $3 }
    /Passed models:/ { passed = $3 }
    /Pass rate:/ { pass_rate = $3 }
    /Real failed models:/ { failed = format_count($4, "🔴") }
    /Expected failed models:/ { xfail = format_count($4, "🔵") }
    /Warning timeout models:/ { timeout = format_count($4, "🟡") }
    /Failed to passed models:/ { new_passed = format_count($5, "🟢") }
    /Not run.in models:/ { not_run = $4 }
    /New models:/ { new_enabled = format_count($3, "🔵") }

    function format_count(count, icon) {
        return count > 0 ? icon count : count
    }

    END {
        printf "%s | %s | %s | %s | %s | %s | %s | %s | %s",
            total, passed, pass_rate, failed, xfail, timeout, new_passed, new_enabled, not_run
    }'
}

generate_accuracy_details() {
    local results_dir="$1" reference_dir="$2"

    # Create table headers
    cat > accuracy.details.html << EOF

#### accuracy

<table>
<thead>
    <tr>
        <th rowspan="2">Suite</th>
        <th rowspan="2">Model</th>
        <th colspan="5">Training</th>
        <th colspan="5">Inference</th>
    </tr>
    <tr>
        <th>float32</th><th>bfloat16</th><th>float16</th><th>amp_bf16</th><th>amp_fp16</th>
        <th>float32</th><th>bfloat16</th><th>float16</th><th>amp_bf16</th><th>amp_fp16</th>
    </tr>
</thead>
<tbody>
EOF

    cp accuracy.details.html accuracy.regression.html

    # Process all test suites
    while IFS= read -r suite; do
        [[ -z "$suite" ]] && continue
        process_suite "$results_dir" "$reference_dir" "$suite"
    done < <(
        "$PYTHON_BIN" - "$results_dir" <<'PY'
import csv, os, sys
suites = set()
for root, _, files in os.walk(sys.argv[1]):
    for f in files:
        if f.endswith("-accuracy.csv"):
            with open(os.path.join(root, f), newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row.get("suite"):
                        suites.add(row["suite"])
                        break
for s in sorted(suites):
    print(s)
PY
    )

    echo -e "</tbody></table>\n\n" >> accuracy.details.html
    echo -e "</tbody></table>\n\n" >> accuracy.regression.html

    # Clear regression file if no issues
    if [[ $accuracy_regression -eq 0 ]]; then
        rm -f accuracy.regression.html
    fi
}

process_suite() {
    local results_dir="$1" reference_dir="$2" suite="$3"

    while IFS= read -r model; do
        [[ -z "$model" ]] && continue
        process_model "$results_dir" "$suite" "$model"
    done < <(get_models_for_suite "$results_dir" "$reference_dir" "$suite")
}

get_models_for_suite() {
    local results_dir="$1" reference_dir="$2" suite="$3"
    "$PYTHON_BIN" - "$results_dir" "$reference_dir" "$suite" <<'PY'
import csv, os, sys
results_dir, reference_dir, suite = sys.argv[1], sys.argv[2], sys.argv[3]
models = set()
for dtype in ("float32", "bfloat16", "float16", "amp_bf16", "amp_fp16"):
    for mode in ("training", "inference"):
        if not os.path.isfile(f"/tmp/tmp-{suite}-{mode}-{dtype}.txt"):
            continue
        csv_name = f"inductor-{suite}-{dtype}-{mode}-xpu-accuracy.csv"
        for d in (results_dir, reference_dir):
            path = os.path.join(d, csv_name)
            if os.path.isfile(path):
                with open(path, newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        if row.get("name"):
                            models.add(row["name"].strip())
for m in sorted(models):
    print(m)
PY
}

process_model() {
    local results_dir="$1" suite="$2" model="$3"
    local -A results=()

    # Collect results for all data types and modes
    for dtype in float32 bfloat16 float16 amp_bf16 amp_fp16; do
        for mode in training inference; do
            local key="${mode}_${dtype}"
            results[$key]=$(get_model_result "$results_dir" "$suite" "$model" "$dtype" "$mode")
        done
    done

    local row
    row=$(generate_html_row "$suite" "$model")

    if [[ "$row" =~ ${RED} ]]; then
        echo "$row" | tee -a accuracy.details.html >> accuracy.regression.html
        accuracy_regression=1
        echo "acc 1" >> /tmp/tmp-acc-result.txt
    else
        echo "$row" >> accuracy.details.html
        echo "acc 0" >> /tmp/tmp-acc-result.txt
    fi
}

get_model_result() {
    local results_dir="$1" suite="$2" model="$3" dtype="$4" mode="$5"
    local tmp_file="/tmp/tmp-${suite}-${mode}-${dtype}.txt"
    local csv_file="$results_dir/inductor-${suite}-${dtype}-${mode}-xpu-accuracy.csv"
    local color="" value=""

    if [[ ! -f "$tmp_file" ]]; then
        echo ""
        return
    fi

    if [[ -f "$csv_file" ]]; then
        value=$(read_csv_field "$csv_file" "$model" accuracy)
        if [[ -z "$value" || "$value" == "0" ]]; then
            local status_val
            status_val=$(read_csv_field "$csv_file" "$model" status)
            [[ -n "$status_val" && "$status_val" != "0" ]] && value="$status_val"
        fi
    fi

    color=$(determine_color "$tmp_file" "$model")
    if [[ -z "$value" && -n "$color" ]]; then
        value="null"
    fi

    echo "${color}${value}"
}

# Print the given header column of the first data row whose "name" equals the model.
read_csv_field() {
    local csv_file="$1" model="$2" column="$3"
    awk -F, -v m="$model" -v col="$column" '
        { sub(/\r$/, "") }
        NR == 1 {
            for (i = 1; i <= NF; i++) {
                if ($i == col) { value_idx = i }
                if ($i == "name") { name_idx = i }
            }
            next
        }
        name_idx && value_idx && $name_idx == m { print $value_idx; exit }
    ' "$csv_file"
}

determine_color() {
    local tmp_file="$1" model="$2"
    grep -F -- "['${model}'," "$tmp_file" | awk '
        /Real failed models:/ { print "🔴"; exit }
        /Expected failed models:|New models:/ { print "🔵"; exit }
        /Warning timeout models:/ { print "🟡"; exit }
        /Failed to passed models:/ { print "🟢"; exit }
    '
}

generate_html_row() {
    local suite="$1" model="$2"
    cat << EOF
<tr>
    <td>$suite</td>
    <td>$model</td>
    <td>${results["training_float32"]}</td>
    <td>${results["training_bfloat16"]}</td>
    <td>${results["training_float16"]}</td>
    <td>${results["training_amp_bf16"]}</td>
    <td>${results["training_amp_fp16"]}</td>
    <td>${results["inference_float32"]}</td>
    <td>${results["inference_bfloat16"]}</td>
    <td>${results["inference_float16"]}</td>
    <td>${results["inference_amp_bf16"]}</td>
    <td>${results["inference_amp_fp16"]}</td>
</tr>
EOF
}

# Performance Processing
process_performance() {
    local results_dir="$1" reference_dir="$2"

    if [[ -z "$(find "$results_dir" -name "*-performance.csv" -print -quit)" ]]; then
        return
    fi

    echo "Processing performance results..."

    local perf_args=("--target" "$results_dir" "--baseline" "$reference_dir")
    if [[ "${GITHUB_EVENT_NAME:-}" == "pull_request" ]]; then
        perf_args+=("--pr")
    fi

    "$PYTHON_BIN" "$SCRIPT_DIR/perf_comparison.py" "${perf_args[@]}"

    if [[ -f "performance.regression.html" ]]; then
        performance_regression=1
    fi

    update_best_performance "$results_dir" "$reference_dir"
}

update_best_performance() {
    local results_dir="$1" reference_dir="$2"
    local best_file="$results_dir/best.csv"
    local output_file="${GITHUB_OUTPUT:-/dev/null}"

    cp "$reference_dir/best.csv" "$best_file" 2>/dev/null || true

    "$PYTHON_BIN" "$SCRIPT_DIR/calculate_best_perf.py" \
        --new "$results_dir" \
        --best "$best_file" \
        --device PVC1100 \
        --os "${OS_PRETTY_NAME:-}" \
        --driver "${DRIVER_VERSION:-}" \
        --oneapi "${BUNDLE_VERSION:-}" \
        --gcc "${GCC_VERSION:-}" \
        --python "${python:-}" \
        --pytorch "${TORCH_BRANCH_ID:-}/${TORCH_COMMIT_ID:-}" \
        --torch-xpu-ops "${TORCH_XPU_OPS_COMMIT:-${GITHUB_SHA:-}}" || true

    echo "performance_regression=$performance_regression" >> "$output_file"
}

# Report Generation
generate_report() {
    local summary_file="e2e-test-result.html"

    {
        generate_header
        generate_highlights
        generate_summary
        generate_details
    } > "$summary_file"

    echo "Report generated: $summary_file"
}

generate_header() {
    cat << EOF

#### Note:
🔴: Failed cases needing investigation
🟢: New passed cases needing reference update
🔵: Expected failed or new enabled cases
🟡: Warning cases
Empty: Cases not run

EOF
}

generate_highlights() {
    if (( accuracy_regression + performance_regression > 0 )); then
        echo -e "### 🎯 Highlight regressions\n"
        if [[ $accuracy_regression -gt 0 ]];then
            cat accuracy.regression.html
        fi
        if [[ $performance_regression -gt 0 ]];then
            cat performance.regression.html
        fi
    else
        echo -e "### ✅ No regressions detected\n"
    fi
}

generate_summary() {
    echo "### 📊 Summary"
    echo
    cat accuracy.summary.html 2>/dev/null || echo "No accuracy data"
    echo
    cat performance.summary.html 2>/dev/null || echo "No performance data"
    echo
}

generate_details() {
    cat << EOF
### 📖 Details

<details>
<summary>View detailed result</summary>

EOF

    cat accuracy.details.html 2>/dev/null || echo "No accuracy details"
    cat performance.details.html 2>/dev/null || echo "No performance details"

    echo "</details>"
}

# Run main if script is executed directly
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
