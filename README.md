# wordpilot

Word-level autocomplete trained on the complete works of Shakespeare.

## Development

Dependencies come from the Nix flake; do not create a virtualenv or use pip.

```bash
nix develop
```

## Dataset

Pull the full Project Gutenberg edition (#100) and write a cleaned corpus:

```bash
python -m wordpilot.data.fetch
```

- Raw download: `data/raw/pg100.txt` (cached until `--force` is passed)
- Training text: `data/processed/shakespeare.txt`
- Both paths are git-ignored; regenerate them rather than committing them.

## Training

Train the word-level GRU on the prepared corpus:

```bash
python -m wordpilot.train
```

Quick smoke run (small slice, one epoch, sample with temperature):

```bash
python -m wordpilot.train --max-tokens 20000 --epochs 1 \
  --sample-prompt "to be" --temperature 0.8
```

Key flags: `--window` (context words), `--hidden-dim`, `--embedding-dim`, `--lr`, `--epochs`,
`--val-frac`, `--max-vocab`, `--max-tokens`. Checkpoints (`best.pt`, `last.pt`, `vocab.json`) go to
`data/checkpoints/` and are git-ignored.

## Web app

```bash
python -m wordpilot.api
```

Open <http://127.0.0.1:8000>. The page is split into `static/index.html`, `static/styles.css`, and
`static/app.js`. Predictions call `POST /predict` after a two-second pause.

Keys: Ctrl+] / Ctrl+[ cycle suggestions, Tab accepts, Escape dismisses, Ctrl+Alt+Up / Down change
temperature.

## Formatting and tests

Format the whole repo with treefmt (configured in `treefmt.nix`):

```bash
nix fmt
```

Run tests with:

```bash
pytest -q
```
