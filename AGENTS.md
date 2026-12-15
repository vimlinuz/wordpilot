# AGENTS.md

- **Dependencies come from `flake.nix`:** run `nix develop` (or `nix develop --command <cmd>`). Do not create a virtualenv or use pip; the flake provides the interpreter, `torchWithoutCuda`, and pytest.
- **Dataset is generated, not committed:** `data/raw/` and `data/processed/` are git-ignored. Fetch with `python -m wordpilot.data.fetch` inside the dev shell. `--force` re-downloads; otherwise the cached raw file is reused and the processed file is rewritten from it.
- **Corpus source is fixed for now:** Project Gutenberg ebook #100 (`https://www.gutenberg.org/cache/epub/100/pg100.txt`). `wordpilot/data/fetch.py` strips the Gutenberg header/license and normalizes punctuation/whitespace. Don't silently switch datasets or cleaning rules.
- **Verification:** `pytest -q` from the repo root; `pyproject.toml` sets `pythonpath = ["."]` so `wordpilot` imports without installation.
- **Scope:** only dataset acquisition exists so far. No model, training, server, lint, or typecheck commands are defined yet—don't assume them.
