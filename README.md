# wordpilot

Word-level autocomplete trained on the complete works of Shakespeare.

## Development

Dependencies come from the Nix flake; do not create a virtualenv or use pip.

Enter the dev shell once:

```bash
nix develop
```

Or run a single command without staying in the shell:

```bash
nix develop --command <cmd>
```

The examples below use the one-command form. If you are already inside `nix develop`, drop the
`nix develop --command` prefix.

## Dataset

Skip this if `data/processed/shakespeare.txt` already exists.

```bash
nix develop --command python -m wordpilot.data.fetch
```

- Raw download: `data/raw/pg100.txt` (cached until `--force` is passed)
- Training text: `data/processed/shakespeare.txt`
- Both paths are git-ignored; regenerate them rather than committing them.

## Training

Quick smoke run first, to verify the pipeline on a small slice:

```bash
nix develop --command python -m wordpilot.train \
  --max-tokens 20000 --epochs 1 \
  --sample-prompt "to be" --temperature 0.8
```

Full training run:

```bash
nix develop --command python -m wordpilot.train
```

Defaults: `--window 10`, `--embedding-dim 128`, `--hidden-dim 256`, `--batch-size 256`,
`--lr 2e-3`, `--epochs 5`, `--val-frac 0.05`. Override them as needed:

```bash
nix develop --command python -m wordpilot.train --epochs 10 --hidden-dim 384
```

Other useful flags: `--min-count`, `--max-vocab`, `--grad-clip`, `--stride`, `--device`.

Checkpoints (`best.pt`, `last.pt`, `vocab.json`) go to `data/checkpoints/` and are git-ignored. The
API loads `best.pt` by default. The flake installs CPU-only torch, so `--device cuda` will not work
unless the flake is changed.

### Training in the cloud

For free hosted training, use [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Google
Colab. The notebook already points at `https://github.com/vimlinuz/wordpilot.git`; select a GPU
runtime (optional) and run the cells. It fetches the corpus, trains with `--device auto`, and copies the
checkpoints to Google Drive so they survive the runtime. Kaggle Notebooks work too with the same
commands (use `--device cuda` there); its ~30 GPU-hours/week quota is more predictable than Colab's
dynamic one.

## Web app

```bash
nix develop --command python -m wordpilot.api
```

Open <http://127.0.0.1:8000>. The page is split into `static/index.html`, `static/styles.css`, and
`static/app.js`. Predictions call `POST /predict` after a half-second pause.

Keys: Alt+] / Alt+[ cycle suggestions, Enter accepts (Tab also works), Ctrl+Enter inserts a newline,
Escape dismisses, Ctrl+Alt+Up / Down change temperature.

## Formatting and tests

Format the whole repo with treefmt (configured in `treefmt.nix`):

```bash
nix fmt
```

Check formatting as part of the flake checks:

```bash
nix flake check
```

Run tests:

```bash
nix develop --command pytest -q
```
