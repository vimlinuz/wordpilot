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

Run dataset tests with:

```bash
pytest -q
```
