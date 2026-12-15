# AGENTS.md

- **Greenfield repository:** the tracked tree contains only `README.md` (title only), `LICENSE`, and a generic `.gitignore`. There is no source code, test suite, manifest/lockfile, CI config, or `opencode.json`.
- **`.gitignore` is a stock Python template** (mentions uv, poetry, pdm, pixi, pytest, ruff, mypy, etc.). Those are ignore patterns, not evidence that any of those tools are installed or configured. Do not infer a package manager or invent `pytest` / `ruff` / `uv` / `poetry` commands from it.
- **No developer commands are defined yet.** If a task needs build, test, lint, typecheck, or codegen, confirm the intended toolchain with the user or add the minimal config first rather than guessing.
- **No prior instruction files existed** (`CLAUDE.md`, `.cursor/rules/`, `.cursorrules`, `.github/copilot-instructions.md`). Revisit this file when real code or config lands and remove guidance that has become stale.
