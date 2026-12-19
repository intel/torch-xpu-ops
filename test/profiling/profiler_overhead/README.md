# XPU profiler overhead benchmark

Measures how much host latency `torch.profiler` adds to a single op on XPU when
device activity (`ProfilerActivity.XPU`, recorded by PTI) is recorded, compared
with CPU-only profiling. The same scripts also run on another backend (e.g.
CUDA) as a reference: kernel sizes are calibrated once on XPU and reused
unchanged there, so both runs use the same shapes.

Only torch and the standard library are needed. `matplotlib` is optional
(charts in the report).

## Method

- Ops: `add` (fp32), `gemm` (`torch.mm`, bf16), `h2d` (`copy_` from pinned
  host memory, `non_blocking=True`), `fill` (`fill_`).
- Sizes: small / medium / large = 1-5 / 10-30 / 100-200 us of kernel time on
  the calibration device.
- Scenarios: each size isolated, plus orderings (`sm, ms, sml, slm, lms, lsm,
  msl, mls`) where one profiler step runs the op at each size in order.
- Schedule: `skip_first=100, wait=50, warmup=50, active=10200, repeat=1`
  (`--quick`: `active=1000`; the bubble scenario has its own, shorter schedule).
  Each scenario is its own profiler session.
- Every step syncs the device after its calls, outside the op ranges. Without
  it the launch queue fills up for long kernels and the launch blocks inside the
  op range, hiding the profiler cost.
- One process per (op, mode), `--repeats` times (default 5); the mode order is
  reversed on every other repeat so slow drift does not favor one mode. Pinned
  with `taskset` (`--cpus`, default `0-7`).
- Host latency per call = mean `cpu_time_total` of the op's events, per input
  size; overhead = device-mode latency - cpu_only latency. Also recorded: wall
  clock per step, and the time of the step that stops and flushes the trace.

### Kernel bubbles

In latency-critical models (LLM decode, small batches) most kernels run for a few
microseconds, so the idle time between kernels (the "bubble") decides the step
time. This scenario measures how much of that gap the device profiler (PTI)
causes.

Every profiler step launches a burst of `--bubble` tiny kernels back-to-back
(default `100,1000`), cycling through `--bubble-ops` (default `add,gemm,fill`),
then syncs once. Each `(variant, burst)` runs in three modes: `off` (no
profiler, the baseline gap), `cpu_only` and `device`. Two variants, because a
gap has two possible causes:

- `launch`: the burst starts on an idle device, so the gap follows the host
  launch cost. Per-launch profiler cost (correlation ids, API callbacks) shows
  up directly as a wider gap.
- `queued`: a long head GEMM runs first (`--head-us-per-kernel` x burst), so the
  host enqueues the whole burst while the device is busy. The remaining gap is
  made on the device side, including what the profiler adds per kernel. Steps
  where the host did not get ahead are excluded; the report shows the share
  when it is below 100% (then raise `--head-us-per-kernel`).

In the report's "Kernel bubbles" table compare `slot` (kernel plus gap per
kernel) across `off / cpu_only / device`: `cpu_only` - `off` is the cost of
recording ops on the CPU, `device` - `cpu_only` the cost of recording device
activity. The metric definitions are in the `bench.py` docstring.

To benchmark your own kernels, add an `Op` to `ops.py` and list it in
`--bubble-ops`. A bubble op must launch exactly one kernel per call (`h2d` does
not: copies are memcpy, not kernels), otherwise set `one_kernel=False`.

## Run on XPU

```bash
cd test/profiling/profiler_overhead
python runner.py calibrate --out shapes.json          # once, on XPU
python runner.py run --shapes shapes.json --out results/xpu --time-budget 120
python report.py results/xpu -o report/
```

`runner.py run` prints a runtime estimate of the bench processes (not of
`--match time` calibration, pre-flight or head sizing) and stops if it exceeds
`--time-budget` (minutes, default 30). Use `--quick`, `--repeats N`,
`--ops add,gemm` or `--bubble none` for shorter runs. `--quick` is for smoke
runs: its numbers can differ from the full schedule because the device-mode
cost is not constant over a session (e.g. h2d overheads come out higher).

A bench process that fails, exceeds `--process-timeout` (minutes, default 30) or
is interrupted (Ctrl-C, SIGTERM) stops the run. `results.json` is saved before
every process, so finished runs stay usable and the report marks the run as
partial.

```bash
# Smoke run
python runner.py run --shapes shapes.json --out results/smoke --quick --repeats 1 --ops add --bubble none

# One bench process by hand
python bench.py --device-type xpu --mode device --op add --dtype float32 \
    --size s=786432 --scenarios s --schedule 100,50,50,1000 --out add.json
python bench.py --device-type xpu --mode off --bubble 100 --queued \
    --schedule 10,5,5,200 --out bubble.json
```

Run `python runner.py run --help` and `python bench.py --help` for all options.
Select the GPU with `ZE_AFFINITY_MASK`.

### Testing the benchmark

Three runs, from fastest to most complete. All use the `shapes.json` from
`calibrate` and the same `report.py` call afterwards.

```bash
# 1. Smoke run (~2 min): one op, one repeat, no bubble scenario
python runner.py run --shapes shapes.json --out results/smoke \
    --quick --repeats 1 --ops add --bubble none

# 2. Quick run (~35 min): all ops and both bubble variants, short schedule
python runner.py run --shapes shapes.json --out results/quick \
    --quick --repeats 3 --time-budget 35

# 3. Full run (~75 min): the default schedule, 5 repeats
python runner.py run --shapes shapes.json --out results/xpu --time-budget 120

python report.py results/xpu -o report/
```

| option | meaning |
|---|---|
| `--shapes shapes.json` | use the shapes calibrated by `runner.py calibrate`; no calibration in this run |
| `--out DIR` | result dir: `env.json`, `results.json`, `raw/`, `logs/`; give each run its own |
| `--quick` | `active=1000` instead of `10200` for the kernel scenarios; numbers are smoke values |
| `--repeats N` | repeats of every (op, mode) process (default 5); the mode order alternates |
| `--ops LIST` | ops for the kernel scenarios (default `add,gemm,h2d,fill`) |
| `--bubble none` | skip the kernel bubble scenario (default: bursts of 100 and 1000, `launch` and `queued`) |
| `--time-budget MIN` | refuse to start if the runtime estimate is longer (default 30); the full run needs more |

The report is complete when `results.json` has `complete: true`, every op has
all repeats, and the bubble table has a row per variant and burst.

## Compare with a reference backend

Run the same scripts on the reference machine with the `shapes.json` from the
XPU run, then merge:

```bash
python runner.py run --shapes shapes.json --out results/ref --device-type cuda --time-budget 120
python report.py results/xpu results/ref -o report/
```

The backend is auto-detected (XPU first; `--device-type` overrides it). Select
the GPU with `CUDA_VISIBLE_DEVICES` on CUDA.

### Guards for a different device

Before any profiled run, every imported shape is checked on the device under
test:

- buffers (and the queued head GEMM) must fit in `--mem-fraction` (default 0.25) of free device / host memory,
- kernel time must be below `--max-call-us` (default 2000),
- an unsupported dtype falls back to the next one (bf16 -> fp16 -> fp32 for gemm).

Shapes that fail are skipped and the report shows why. With `--step-down`, the
largest smaller calibration point that passes and is still above the next
smaller size class is used instead and flagged. `--match time` calibrates on the
device under test instead of importing shapes.

## CPU setup

Host latency depends on the CPU, so give every run the same conditions:

- Pin the bench processes with `--cpus` to cores that this process may use and
  that nothing else runs on. If the environment already restricts the process
  to a set of cores (`taskset -p $$` shows it), pass those cores, or
  `--cpus none` to keep the inherited affinity.
- Use one GPU per run.
- The report lists the cgroup CPU quota and flags it as a caveat when it is not
  `max`, as well as other differences between the two machines (CPU model,
  core count, governor, pinning, torch version).

## Output

Each result dir has `env.json`, `shapes.json`, `results.json` and `raw/` +
`logs/` per process. `report.py` writes `report.md` (setup and caveats, isolated
overheads, ordering effects, XPU vs reference, kernel bubbles, reproduce
commands), `results.csv`, `bubble.csv` (only if a bubble config finished) and
`overhead_vs_device_time.png` (needs matplotlib).
