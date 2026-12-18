import argparse
import sys

from junitparser import JUnitXml, Error, Failure, Skipped

parser = argparse.ArgumentParser(
    description="Fail on Transformers test failures that no open skip issue lists.")
parser.add_argument('junitxml', nargs='+')
parser.add_argument('--known-issues', help='`class::test issue <link>` lines (ut_results.py issue-cases)')
args = parser.parse_args()

# Known failures are the `transformers,<class>,<test>` cases of open skip issues.
issue_cases = {}
if args.known_issues:
    with open(args.known_issues) as f:
        for line in f:
            case, *flags = line.split() or ['']
            if case:
                issue_cases[case] = next((x for x in flags if x.startswith('http')), '')

new_failures = []
known_failures = []
issue_passes = []

def get_classname(case):
    return ' '.join(case.classname.split())

def get_name(case):
    return ' '.join(case.name.split())

def get_result(case):
    result = "passed"
    if case.result:
        if isinstance(case.result[0], Error):
            result = "error"
        elif isinstance(case.result[0], Skipped):
            result = "skipped"
        elif isinstance(case.result[0], Failure):
            result = "failed"
    return result

def get_message(case):
    if not case.result:
        return ""
    return f"{case.result[0].message.splitlines()[0]}"

def get_link(classname, name):
    link = issue_cases.get(f"{classname}::{name}")
    return f"[issue]({link})" if link else ""

xmls = [ JUnitXml.fromfile(f) for f in args.junitxml ]
for idx, xml in enumerate(xmls):
    for suite in xml:
        for case in suite:
            key = f"{get_classname(case)}::{get_name(case)}"
            result = get_result(case)
            if result not in ["passed", "skipped"]:
                if key in issue_cases:
                    known_failures.append(case)
                else:
                    new_failures.append(case)
            elif result == "passed" and key in issue_cases:
                issue_passes.append(case)

def print_md_row(row, print_header):
    if print_header:
        header = " | ".join([f"{key}" for key, _ in row.items()])
        print(f"| {header} |")
        header = " | ".join(["-"*len(key) for key, _ in row.items()])
        print(f"| {header} |")
    row = " | ".join([f"{value}" for _, value in row.items()])
    print(f"| {row} |")

def print_cases(cases):
    print_header = True
    for case in cases:
        classname = get_classname(case)
        name = get_name(case)
        row = {
            'Class name': classname,
            'Test name': name,
            'Status': get_result(case),
            'Link': get_link(classname, name),
            'Message': get_message(case),
        }
        print_md_row(row, print_header)
        print_header = False

printed = False
def print_break(needed):
    if needed:
        print("")

if new_failures:
    print_break(printed)
    print("### New failures")
    print_cases(new_failures)
    printed = True

if known_failures:
    print_break(printed)
    print("### Known failures")
    print_cases(known_failures)
    printed = True

if issue_passes:
    print_break(printed)
    print("### Passing cases of open skip issues")
    print_cases(issue_passes)
    printed = True

sys.exit(1 if new_failures else 0)
