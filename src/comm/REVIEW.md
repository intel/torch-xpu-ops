# `src/comm/` review guide

Files here (e.g. `SYCLHelpers.h`, `Memory.h`, `TensorInfo.h`, `SYCLContext.h`) are shared low-level infrastructure consumed across the whole XPU backend. Because these headers may eventually be upstreamed into PyTorch, the bar for adding new surface area is high.

## Adding new APIs

- **No new standalone APIs by default.** Do not add a new helper function, class, struct, type alias, or macro just because it is convenient for a call site.
- **Prefer upstream first.** Before adding anything new, check whether upstream PyTorch (CUDA/CPU) already has an equivalent utility and mirror that pattern instead of inventing a new one.
- **Allowed without extra justification:**
  - Refactoring, renaming, or replacing an existing API (ensure all call sites are updated)
  - Adding an overload of an existing API (same name, new parameter set)
  - Adding a macro specifically to work around a compiler bug or warning (any other new macro requires the same justification as any other new API)
- **Verdict for unjustified new APIs:** If a PR adds a new standalone API outside the allowed cases above:
  - Without explicit justification in the PR description/comments: flag it as **blocking** (**Request Changes**) and ask the author why it must live in `src/comm/` rather than upstream or a call-site-local helper (do not assume justification).
  - With author justification but no maintainer sign-off yet: flag as **Needs Discussion** for a maintainer to decide.
