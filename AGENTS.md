# AGENTS.md

- **Dependencies come from `flake.nix`:** run `nix develop` (or `nix develop --command <cmd>`). Do not create a virtualenv or use pip; the flake provides the interpreter, torch, FastAPI/uvicorn, pytest, and the treefmt wrapper.
- **Generated data is not committed:** `data/raw/`, `data/processed/`, and `data/checkpoints/` are git-ignored. Fetch with `python -m wordpilot.data.fetch` and train with `python -m wordpilot.train`.
- **Corpus source is fixed for now:** Project Gutenberg ebook #100 (`https://www.gutenberg.org/cache/epub/100/pg100.txt`). `wordpilot/data/fetch.py` strips the Gutenberg header/license and normalizes punctuation/whitespace. Don't silently switch datasets or cleaning rules.
- **Model shape:** word-level tokenizer (`wordpilot/data/tokenizer.py`) keeps internal apostrophes and splits punctuation; `WindowedDataset` prepends `<bos>` so every target has a full context window; `GRULanguageModel` is Embedding -> GRU -> linear head. Temperature/top-k sampling lives in `wordpilot/model.py`.
- **Training entrypoint:** `python -m wordpilot.train`. Use `--max-tokens ... --epochs 1` for a quick smoke run; `--sample-prompt` prints a temperature-controlled continuation. Checkpoints include vocab, config, and model state.
- **API/UI:** `python -m wordpilot.api` serves `static/index.html` at `/`, assets at `/static/`, and `POST /predict`. The frontend keeps the suggestion index; Ctrl+]/Ctrl+[ cycles, Tab accepts, Escape dismisses, Ctrl+Alt+Up/Down changes temperature. Keep CSS/JS in separate static files.
- **Formatting:** `nix fmt` runs treefmt from `treefmt.nix` (nixfmt, ruff-format, prettier, taplo); `nix flake check` includes the formatting check. Generated/local paths are excluded.
- **Verification:** `pytest -q` from the repo root; `pyproject.toml` sets `pythonpath = ["."]` so `wordpilot` imports without installation.
