import os
import re
import shlex
import subprocess
import sys

from skip_list_dist_local import skip_dict, skip_dict_python

res = 0
res2 = 0
fail_test = []
error_log = ""

# libfabric WA to hang issue
# os.environ["FI_PROVIDER"] = "tcp"

XDIST_VALUE_OPTS = ("-n", "--numprocesses", "--maxprocesses", "--tx", "--dist")
XDIST_FLAG_OPTS = (
    "-d",
    "--distload",
    "--disteach",
    "--distno",
    "--loadscope",
    "--loadfile",
    "--loadgroup",
    "--worksteal",
)
XDIST_EQ_PREFIXES = tuple(f"{o}=" for o in XDIST_VALUE_OPTS)


def strip_xdist(addopts):
    """addopts tokens without the xdist worker options."""
    tokens, rest = shlex.split(addopts or ""), []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in XDIST_VALUE_OPTS:
            i += 2
            continue
        if tok in XDIST_FLAG_OPTS or tok.startswith(XDIST_EQ_PREFIXES):
            i += 1
            continue
        if re.fullmatch(r"-n\S+", tok):
            i += 1
            continue
        rest.append(tok)
        i += 1
    return rest


def distributed_group(mask):
    """First complete 4-GPU group (0-3, 4-7, ...) in mask."""
    raw = mask if mask and mask.strip() else "0,1,2,3,4,5,6,7"
    gpus = list(dict.fromkeys(g.strip() for g in raw.split(",") if g.strip()))
    bad = [g for g in gpus if not (g.isascii() and g.isdigit())]
    if bad:
        raise RuntimeError(f"distributed needs integer GPU ids, got {','.join(bad)}")
    ids = {int(g) for g in gpus}
    groups = sorted(
        {i // 4 for i in ids if all(i // 4 * 4 + k in ids for k in range(4))}
    )
    if not groups:
        got = ",".join(gpus) or raw.strip()
        raise RuntimeError(
            f"distributed needs a complete 4-GPU group (0-3, 4-7, ...), got {got}"
        )
    base = groups[0] * 4
    return [str(base + k) for k in range(4)]


DISTRIBUTED_TIMEOUT = 1800
rest = strip_xdist(os.environ.get("PYTEST_ADDOPTS"))
os.environ["PYTEST_ADDOPTS"] = shlex.join(
    [*(rest or ["-rA"]), "-n", "1", f"--timeout={DISTRIBUTED_TIMEOUT}"]
)

pipelining = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../../test/distributed/pipelining")
)
os.environ["PYTHONPATH"] = os.pathsep.join(
    p for p in (os.environ.get("PYTHONPATH"), pipelining) if p
)

try:
    gpus = distributed_group(os.environ.get("ZE_AFFINITY_MASK"))
except RuntimeError as e:
    print(f"[ERROR] {e}", file=sys.stderr)
    sys.exit(2)

os.environ["ZE_AFFINITY_MASK"] = ",".join(gpus)
print(f"ZE_AFFINITY_MASK={os.environ['ZE_AFFINITY_MASK']}")


from xpu_test_utils import launch_test


# run python test
def run(test_command):
    result = subprocess.run(test_command, capture_output=True, text=True)
    print(result.stdout)
    print(result.stderr)
    return result


for key in skip_dict_python:
    skip_list = skip_dict_python[key] if skip_dict_python[key] else []
    test_command = ["python", key]
    fail = run(test_command)
    num_skipped = 0
    num_err = 0
    if fail.returncode:
        for i, err in enumerate(fail.stderr.split("FAIL: ")):
            if i == 0 and len(err) > 0:
                error_log += err
                continue
            is_skipped = False
            for skip_case in skip_list:
                if skip_case in err:
                    print("Skipped error: ", key + " " + skip_case)
                    num_skipped += 1
                    is_skipped = True
                    break
            if not is_skipped:
                num_err += 1
                res2 += fail.returncode
                if i == len(fail.stderr.split("FAIL: ")) - 1:
                    error_log += "FAIL: "
                    for line in err.split("\n"):
                        if line.startswith("FAILED (failures="):
                            num_errs = line.split("=")[1].split(")")[0].strip()
                            error_log += (
                                "FAILED (failures="
                                + str(int(num_errs) - num_skipped)
                                + f" skipped {num_skipped} cases"
                                + ")\n"
                            )
                        else:
                            error_log += line + "\n"
                else:
                    error_log += "FAIL: " + err
            else:
                if i == len(fail.stderr.split("FAIL: ")) - 1:
                    error_log += "FAIL: "
                    for line in err.split("\n"):
                        if line.startswith("FAILED (failures="):
                            num_errs = line.split("=")[1].split(")")[0].strip()
                            error_log += (
                                "FAILED (failures="
                                + str(int(num_errs) - num_skipped)
                                + f" skipped {num_skipped} cases"
                                + ")\n"
                            )

    renamed_key = key.replace("../../../../", "").replace("/", "_")
    if num_err > 0:
        fail_test.append(key)
        with open(f"op_ut_with_skip_{renamed_key}.log", "w") as f:
            f.write(error_log)
    else:
        with open(f"op_ut_with_skip_{renamed_key}.log", "w") as f:
            f.write(fail.stdout)
            f.write(fail.stderr)

# run pytest with skiplist
for key in sys.argv[1:] or skip_dict:
    skip_list = skip_dict.get(key)
    fail = launch_test(key, skip_list, xml_prefix="xpu_distributed")
    res += fail
    if fail:
        fail_test.append(key)

if fail_test:
    print(",".join(fail_test) + " have failures")
