# Microbench results database client

CRUD client (`db.py`) for storing and querying the microbench nightly results (`test/microbench`) in
the `microbench` PostgreSQL database. The database runs on the e2e-db instance; its schema, role and
retention are in `torchxpubot/ci-infra` `services/microbench-db/`. The job environment is collected
with [`../e2e_db/collect_env.py`](../e2e_db/collect_env.py).

| Command | Purpose |
| --- | --- |
| `load` | Upsert one nightly from the bundle of the microbench-check job (one transaction) |
| `query` | List runs, or read measurements / verdicts (views `v_measurement`, `v_verdict`) |
| `compare` | Nightly measurements of two runs side by side |
| `update` | Run metadata; link cases to issues, also from the auto-issue job's `filed.json` |
| `delete` | Cases of a run or an entire run (needs a role with `DELETE`, not `microbench_loader`) |

## How results get in

Only scheduled `nightly_ondemand.yml` runs on `main` are loaded (`write_db`); on-demand runs, PR CI
and maintainer rebuild dispatches are not.

1. Every nightly run job (`_linux_microbench.yml`, scopes `nightly-*`) runs `collect_env.py` with
   the venv of the nightly build N and uploads `microbench-env.json.enc`, encrypted with
   `MICROBENCH_ENV_KEY`, in its `microbench-data-*` artifact.
2. microbench-check (`_linux_microbench_check.yml`) runs the nightly check, then uploads the
   bundle `microbench-db-<run>-<attempt>`:

   ```
   cases.json                          python -m microbench list --json
   nightly_summary.json                verdicts of the check
   reference.jsonl                     the new reference state (in_reference / jump)
   shards/nightly-vs-reference-<n>/    nightly.json, run_meta.json, records.jsonl,
                                       aa/records.jsonl, recheck/records.jsonl, microbench-env.json.enc
   attribution/                        run_meta.json, records.jsonl, microbench-env.json.enc
   ```

3. Its `database` job (runner `xpu-e2e-db`) decrypts the environments outside the bundle and runs
   `db.py load`. A job without an environment is loaded with placeholder values.
4. With `create_issues`, the `database-issues` job of `_microbench_auto_issue.yml` links the filed
   issues to the run's verdicts (`update --issues-from filed.json`), retrying until `load` is done.

Both database jobs are `continue-on-error` and skip without the secrets or the socket, so the
database never fails the nightly. Loading the same run again (a rerun) updates the rows in place.

`measurement` holds one row per `records.jsonl` entry: the nightly measurement, the A/A rotation,
the recheck A/B (P vs N, `screen` and `confirm`) and the attribution run (P, P', N). `verdict` holds
one row per checked case. Its `outcome` comes from the lists of `nightly_summary.json`:
`regression`, `improvement`, `false_alarm`, `unresolved` and `error`, or the detection status
otherwise. `measurement.in_reference` and `verdict.jump` mark the entries written to the reference
state, so the state of a night can be rebuilt from the database.

## Connection settings

`db.py` reads standard environment variables and never prints connection addresses or row values on
error:

| Variable | Default | Description |
| --- | --- | --- |
| `MICROBENCH_DB_DSN` | (unset) | Optional libpq connection string / URI override |
| `MICROBENCH_DB_HOST` | `/var/run/e2e-db` | PostgreSQL host or Unix socket directory |
| `MICROBENCH_DB_PORT` | `5432` | PostgreSQL port |
| `MICROBENCH_DB_USER` | `microbench_loader` | PostgreSQL role |
| `MICROBENCH_DB_AUTH` | (required unless `MICROBENCH_DB_DSN` is set) | Login of `MICROBENCH_DB_USER` (`MICROBENCH_LOADER_AUTH` of services/microbench-db) |

Repository secrets `MICROBENCH_DB_AUTH` and `MICROBENCH_ENV_KEY`; optional repository variables
`MICROBENCH_DB_RUNNER`, `MICROBENCH_DB_HOST` and `MICROBENCH_DB_PORT`.

## Usage

### 1. Create / Upsert (`load`)

```bash
python .github/scripts/microbench_db/db.py load \
  --run 123456789 --run-type nightly \
  --run-url https://github.com/intel/torch-xpu-ops/actions/runs/123456789 \
  --bundle mb_db --env-dir decrypted_envs
```

`--env-dir` holds `<job directory>/microbench-env.json`, e.g.
`shards/nightly-vs-reference-0/microbench-env.json` (default: the bundle itself). The run's start
time is the earliest job start unless `--started-at` is given.

### 2. Read (`query` and `compare`)

```bash
# Recent nightly runs with their case, regression and measurement counts
python .github/scripts/microbench_db/db.py query --runs --run-type nightly --limit 10

# Confirmed regressions of a run
python .github/scripts/microbench_db/db.py query \
  --table verdict --run 123456789 --outcome regression --format tsv

# History of one case's nightly measurement
python .github/scripts/microbench_db/db.py query \
  --table measurement --case-id ab12cd34ef56 --role nightly_vs_reference --format tsv

# Latest vs. previous nightly, cases whose ratio is outside [1/1.1, 1.1]
python .github/scripts/microbench_db/db.py compare --run-type nightly --only-diff --format tsv
```

`compare` sets two nights' single-sided measurements side by side (`ratio = target / baseline`).
The two nights may have run on different machines, so treat the ratios as a hint. Only the recheck
verdicts confirm a regression. Its output includes the case code hash and protocol version of both
sides: measurements of different case code or protocol are not comparable.

### 3. Update (`update`)

```bash
# Link cases to a GitHub issue, or clear the link
python .github/scripts/microbench_db/db.py update \
  --run 123456789 --case-id ab12cd34ef56,0123456789ab \
  --issue intel/torch-xpu-ops#7000 --issue-title "abs fwd regressed"
python .github/scripts/microbench_db/db.py update \
  --run 123456789 --case-id ab12cd34ef56 --clear-issue

# Link the issues the auto-issue job filed
python .github/scripts/microbench_db/db.py update --run 123456789 --issues-from filed.json

# Run metadata
python .github/scripts/microbench_db/db.py update \
  --run 123456789 --set-run-url https://github.com/intel/torch-xpu-ops/actions/runs/123456789
```

`--issues-from` exits non-zero when none of the cases has a verdict row in the run yet.

### 4. Delete (`delete`)

Requires a database role with `DELETE` privilege (on the database node, the e2e-db admin role):

```bash
# Delete the measurements and verdicts of some cases in a run
python .github/scripts/microbench_db/db.py delete --run 123456789 --case-id ab12cd34ef56

# Delete an entire run
python .github/scripts/microbench_db/db.py delete --run 123456789 --entire-run
```
