# `.claude/knowledge` Index

Shared static knowledge documents for `.claude/skills/` workflows and tools.
Files here are not skills; agents load them on demand via relative paths (`../../knowledge/...`).

| Topic | File | When to read |
|---|---|---|
| Skill architecture & conventions | [skill-conventions.md](skill-conventions.md) | Creating or refactoring skills, knowledge files, or skill-related CI workflows |
| Domain routing registry (closed set) | [domain/registry.md](domain/registry.md) | Classifying failures, resolving `target_repo`, or loading domain-specific knowledge |
| XPU kernel & operator conventions | [domain/xpu-kernel.md](domain/xpu-kernel.md) | Investigating or fixing `torch-xpu-ops` kernels, dispatch, tests, or CPU fallback |
| Inductor / Dynamo conventions | [domain/inductor.md](domain/inductor.md) | Investigating or fixing `torch._inductor` / `torch._dynamo` failures on XPU |
| Upstream PyTorch framework traps | [domain/upstream-pytorch.md](domain/upstream-pytorch.md) | Identifying device-agnostic PyTorch failures that surface on XPU |

Newly added cross-workflow knowledge shared by review checklists and implementation skills belongs here (tracked in #6513).
