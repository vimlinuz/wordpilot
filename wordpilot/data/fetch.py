"""Download and prepare the complete Shakespeare corpus for word-level training."""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path
from urllib.request import Request, urlopen

DEFAULT_SOURCE_URL = "https://www.gutenberg.org/cache/epub/100/pg100.txt"
DEFAULT_RAW_PATH = Path("data/raw/pg100.txt")
DEFAULT_PROCESSED_PATH = Path("data/processed/shakespeare.txt")
USER_AGENT = "wordpilot/0.1 (https://www.gutenberg.org/ebooks/100)"

_START_MARKER = re.compile(
    r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK\b[^\r\n]*\*\*\*",
    re.IGNORECASE,
)
_END_MARKER = re.compile(
    r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK\b[^\r\n]*\*\*\*",
    re.IGNORECASE,
)
_WHITESPACE = re.compile(r"\s+")

# Curly quotes/dashes are common in the Gutenberg edition but useless in a
# word vocabulary. Em dashes become spaced hyphens so they stay as a token.
_PUNCTUATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": " - ",
        "\u2014": " - ",
        "\u2015": " - ",
        "\u2026": "...",
        "\u00a0": " ",
    }
)


def download_text(url: str = DEFAULT_SOURCE_URL, timeout: float = 30.0) -> str:
    """Fetch *url* and decode it as text."""
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        return response.read().decode(charset, errors="replace")


def strip_gutenberg_wrapper(text: str) -> str:
    """Remove the Project Gutenberg header and license, keeping only the work."""
    start = _START_MARKER.search(text)
    if start is None:
        raise ValueError("could not find the Project Gutenberg START marker")
    end = _END_MARKER.search(text, start.end())
    if end is None:
        raise ValueError("could not find the Project Gutenberg END marker")
    return text[start.end() : end.start()].strip()


def normalize_text(text: str) -> str:
    """Flatten whitespace and normalize punctuation for tokenization."""
    text = unicodedata.normalize("NFKC", text).translate(_PUNCTUATION)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _WHITESPACE.sub(" ", text).strip()


def prepare_corpus(raw_text: str) -> str:
    """Turn a raw Gutenberg download into training text."""
    return normalize_text(strip_gutenberg_wrapper(raw_text))


def fetch_corpus(
    *,
    source_url: str = DEFAULT_SOURCE_URL,
    raw_path: str | Path = DEFAULT_RAW_PATH,
    out_path: str | Path = DEFAULT_PROCESSED_PATH,
    force: bool = False,
    timeout: float = 30.0,
) -> Path:
    """Download (unless cached) and write the cleaned corpus to *out_path*."""
    raw_path = Path(raw_path)
    out_path = Path(out_path)

    if not force and raw_path.is_file() and raw_path.stat().st_size > 0:
        raw_text = raw_path.read_text(encoding="utf-8")
    else:
        raw_text = download_text(source_url, timeout=timeout)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(raw_text, encoding="utf-8")

    corpus = prepare_corpus(raw_text)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(corpus, encoding="utf-8")
    tmp_path.replace(out_path)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-url", default=DEFAULT_SOURCE_URL)
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--out", dest="out_path", type=Path, default=DEFAULT_PROCESSED_PATH)
    parser.add_argument(
        "--force", action="store_true", help="re-download even if raw file is cached"
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)

    try:
        out = fetch_corpus(
            source_url=args.source_url,
            raw_path=args.raw_path,
            out_path=args.out_path,
            force=args.force,
            timeout=args.timeout,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")

    tokens = len(out.read_text(encoding="utf-8").split())
    print(f"Wrote {out} ({out.stat().st_size:,} bytes, ~{tokens:,} whitespace tokens)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
