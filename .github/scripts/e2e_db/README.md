# E2E results database client

CRUD client (`db.py`) and test-environment collector (`collect_env.py`) for storing and querying
E2E inductor accuracy and performance results in PostgreSQL.

| File | Purpose |
| --- | --- |
| `collect_env.py` | Collects `host`, `container`, `torch`, and `python` metadata JSON in the test environment |
| `db.py` | CRUD (`load`, `query`, `compare`, `update`, `delete`) CLI and Python API |
| `test_db.py` | Unit tests for CRUD operations, CSV parsing, error handling, and metadata collection |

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

### 2. Read (`query` and `compare`)

```bash
# List recent nightly runs
python .github/scripts/e2e_db/db.py query --db accuracy --runs --run-type nightly --limit 10

# Query failed cases in a specific run
python .github/scripts/e2e_db/db.py query \
  --db accuracy --run 123456789 --only-failed --format tsv

# Compare latest vs. previous nightly run (only differences)
python .github/scripts/e2e_db/db.py compare \
  --db accuracy --run-type nightly --only-diff --format tsv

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
