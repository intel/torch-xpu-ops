# Extract ASM from AOT-Compiled SYCL Binaries

## Key facts

- GPU ISA (zebin) was already compiled at **build time** by IGC and embedded in
  the host binary.
- `IGC_ShaderDumpEnable` does **NOT** work — IGC is never invoked at runtime.
- Extraction uses NEO driver debug keys to dump the zebin ELF at runtime, then
  `ocloc disasm` to produce readable ASM.

## When to use

- Kernel is a mangled SYCL symbol (`_ZTS…`) from an AOT-compiled binary **whose
  AOT target matches the current device**:
  - `libtorch_xpu.so` / `libtorch_xpu_ops.so` (default PyTorch XPU build)
  - SYCL-TLA FMHA `.so`
  - Standalone DPC++ executable built with `-fsycl-targets=spir64_gen`

## When NOT to use

- AOT target does not match current device (e.g. binary built for PVC, running
  on BMG) → runtime falls back to JIT → see [syclkernel-jit.md](syclkernel-jit.md)
- Binary has no AOT code at all → see [syclkernel-jit.md](syclkernel-jit.md)
- Kernel is oneDNN ngen (`gemm_kernel`, `gen_conv_kernel`) → see [onednn.md](onednn.md)
- Kernel is Triton (`triton_*`) → see [triton.md](triton.md)

## Steps

### Step 1: Verify tools

```bash
command -v ocloc >/dev/null || { echo "ocloc not found; use tool-xpu-env to source oneAPI"; exit 1; }
```

### Step 2: Dump zebin ELFs via NEO driver

Run the workload with NEO debug keys. Only modules **actually loaded** at
runtime are dumped. A dumped module can still contain kernels that were never
launched (e.g. both `_ZTS<Kernel>` and its `__pf_kernel_wrapper` variant), so
pick yours in Step 4.

```bash
OUT="<workdir>/aot_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT" && cd "$OUT"

DumpZEBin=1 NEOReadDebugKeys=1 <repro_cmd>
ls *.elf
```

### Step 3: Disassemble

```bash
# -device is optional for ocloc disasm: the zebin records its own target.
for elf in *.elf; do
  name=$(basename "$elf" .elf)
  ocloc disasm -file "$elf" -dump "${name}_dump"
done
```

### Step 4: Identify the target kernel

ASM files are at `<name>_dump/.text._ZTSxxxx.asm`. Demangle to find yours:

```bash
for f in *_dump/.text._ZTS*.asm; do
  mangled=$(basename "$f" .asm | sed 's/^\.text\.//')
  echo "$f  →  $(c++filt "$mangled")"
done
```

Match the demangled name to the kernel you are analyzing.
