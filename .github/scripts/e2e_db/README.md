# E2E results database client

CRUD client (`db.py`) and test-environment collector (`collect_env.py`) for storing and querying
E2E inductor accuracy and performance results in PostgreSQL.

The PostgreSQL service, backup scripts, and table/view schema (`services/e2e-db/schema/common.sql`,
`services/e2e-db/schema/accuracy.sql`, and `services/e2e-db/schema/performance.sql`) live in
`torchxpubot/ci-infra` under `services/e2e-db/`.

| File | Purpose |
| --- | --- |
| `collect_env.py` | Collects `host`, `container`, `torch`, and `python` metadata JSON in the test environment |
| `db.py` | CRUD (`load`, `query`, `compare`, `reference`, `update`, `delete`) CLI and Python API |
| `../e2e_results.py` | Pure-Python E2E check & report generator (`e2e-test-result.html`, `e2e_verdict.json`) |
| `test_db.py` | Unit tests for CRUD operations, reference selection, comparison rules, E2E check/report generation, and metadata collection |

## Connection settings

`db.py` reads standard environment variables and never prints connection addresses or row values on
error:

| Variable | Default | Description |
| --- | --- | --- |
| `E2E_DB_DSN` | (unset) | Optional libpq connection string / URI override |
| `E2E_DB_HOST` | `/var/run/e2e-db` | PostgreSQL host or Unix socket directory |
| `E2E_DB_PORT` | `5432` | PostgreSQL port |
| `E2E_DB_USER` | `e2e_loader` | PostgreSQL role |
| `E2E_DB_PASSWORD` | (required unless `E2E_DB_DSN` is set) | Password for `E2E_DB_USER` |

## Usage

### 1. Create / Upsert (`load`)

Collect environment metadata in the test job, then load `inductor-*.csv` shards into the
`accuracy` and `performance` databases (`pt2e` rows are skipped):

```bash
python .github/scripts/e2e_db/collect_env.py --output env.json

python .github/scripts/e2e_db/db.py load \
  --run 123456789 --run-type nightly \
  --run-url https://github.com/intel/torch-xpu-ops/actions/runs/123456789 \
  --started-at 2026-11-30T00:00:00Z \
  --meta env.json --input e2e_data
```

Re-loading a shard updates matching `(run, device, backend, suite, dtype, mode, model)` rows in
place without duplicating records.

`device` is the GPU model id derived from `host.gpu` in `--meta` (e.g. `b60`, `b70`, `b580`,
`pvc1100`, `pvc1550`); the CSV `dev` column (`xpu`/`cuda`/`cpu`) is only used when the GPU is
unknown. Rows loaded before this used `xpu`; relabel them once with
`python .github/scripts/e2e_db/db.py relabel-devices`.

### 2. Read (`query`, `reference`, and `compare`)

Reference resolution and classification rules (the goal is the same case on the same machine in a
different torch env, so regressions/improvements come from the env change only):
- **Same machine**: reference cases come only from runs on the target's machine (`host.hostname`)
  and device id, within the last 30 days (`--max-age-days`), excluding the target run.
- **CI & Nightly targets** use the latest passed case per `(device, backend, suite, dtype, mode, model)`
  across `nightly` runs.
- **All other targets (weekly, acceptance, on-demand)** use the latest passed case across `weekly` runs.
- Nightly/weekly targets compare all reference cases; other targets only compare the cases they ran.
- `reference --output` also writes `reference_env.json` (env of every reference run). With the
  target's env (`e2e_results.py --target-env`), the report shows the env fields that differ
  (hostname, memory and disks are not shown).
- **Accuracy classification**:
  - **Regressions (`failed`)**: target is `NULL` or does not contain `pass`, while reference contains `pass`.
  - **Improvements (`passed`)**: target contains `pass`, while reference is `NULL` or does not contain `pass`.
- **Performance classification**:
  - **Regressions**:
    - `failed`: target is `NULL` or failed, while reference passed.
    - `drops`: both target and reference passed, and either `inductor_latency` or `eager_latency` has `target / baseline > 1.1`.
  - **Improvements**:
    - `passed`: target passed, while reference is `NULL` or failed.
    - `improves`: both target and reference passed, and either `inductor_latency` or `eager_latency` has `target / baseline < 0.9` (with neither `> 1.1`).

```bash
# List recent nightly runs
python .github/scripts/e2e_db/db.py query --db accuracy --runs --run-type nightly --limit 10

# Query failed cases in a specific run (pass and pass_due_to_skip are excluded)
python .github/scripts/e2e_db/db.py query \
  --db accuracy --run 123456789 --only-failed --format tsv

# Export latest passed reference CSVs of one device (nightly for CI/nightly, weekly for weekly)
python .github/scripts/e2e_db/db.py reference \
  --run-type ci --target-meta target-env.json --exclude-run 123456789 --output baseline/

# Device id of a collect_env.py JSON (or --gpu '<name>')
python .github/scripts/e2e_db/db.py device --meta env.json

# Compare latest nightly run against latest passed nightly reference cases (only regressions & improvements)
python .github/scripts/e2e_db/db.py compare \
  --db accuracy --run-type nightly --only-diff --format tsv

# Compare a target CI run against latest passed nightly reference cases
python .github/scripts/e2e_db/db.py compare \
  --db performance --target 123456789 --only-diff

# Compare two explicit performance runs
python .github/scripts/e2e_db/db.py compare \
  --db performance --target 123456789-target --baseline 123456789-baseline
```

### 3. Update (`update`)

```bash
# Link a failing case to a GitHub issue
python .github/scripts/e2e_db/db.py update \
  --db accuracy --run 123456789 --suite huggingface --model BertForMaskedLM \
  --issue intel/torch-xpu-ops#5000 --issue-title "Bert accuracy regression"

# Clear an issue link or update run metadata
python .github/scripts/e2e_db/db.py update \
  --db accuracy --run 123456789 --suite huggingface --model BertForMaskedLM --clear-issue
python .github/scripts/e2e_db/db.py update \
  --run 123456789 --set-run-url https://github.com/intel/torch-xpu-ops/actions/runs/123456789
```

### 4. Delete (`delete`)

Requires a database role with `DELETE` privilege on the target tables:

```bash
# Delete specific case rows in a run
python .github/scripts/e2e_db/db.py delete \
  --db performance --run 123456789 --suite torchbench --model resnet50

# Delete an entire run across both databases
python .github/scripts/e2e_db/db.py delete --db all --run 123456789 --entire-run
```
