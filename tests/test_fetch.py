import pytest

from wordpilot.data import fetch

SAMPLE = """The Project Gutenberg eBook of Sample
License preface.

*** START OF THE PROJECT GUTENBERG EBOOK SAMPLE ***

  Hello,  world!
  “To be,” said Hamlet—again.

*** END OF THE PROJECT GUTENBERG EBOOK SAMPLE ***

License footer.
"""

EXPECTED = 'Hello, world! "To be," said Hamlet - again.'


def test_strip_gutenberg_wrapper_removes_header_and_license():
    assert fetch.strip_gutenberg_wrapper(SAMPLE).startswith("Hello,  world!")
    assert "License footer" not in fetch.strip_gutenberg_wrapper(SAMPLE)


def test_strip_gutenberg_wrapper_requires_markers():
    with pytest.raises(ValueError, match="START marker"):
        fetch.strip_gutenberg_wrapper("no markers here")


def test_prepare_corpus_normalizes_text():
    assert fetch.prepare_corpus(SAMPLE) == EXPECTED


def test_fetch_uses_cached_raw(tmp_path, monkeypatch):
    def no_download(*_args, **_kwargs):
        pytest.fail("download should not run when raw file is cached")

    monkeypatch.setattr(fetch, "download_text", no_download)
    raw = tmp_path / "raw.txt"
    raw.write_text(SAMPLE, encoding="utf-8")
    out = tmp_path / "out.txt"

    result = fetch.fetch_corpus(raw_path=raw, out_path=out)

    assert result == out
    assert out.read_text(encoding="utf-8") == EXPECTED


def test_fetch_force_redownloads(tmp_path, monkeypatch):
    calls = []

    def fake_download(url, timeout=30.0):
        calls.append((url, timeout))
        return SAMPLE

    monkeypatch.setattr(fetch, "download_text", fake_download)
    raw = tmp_path / "raw.txt"
    raw.write_text("stale", encoding="utf-8")
    out = tmp_path / "out.txt"

    fetch.fetch_corpus(raw_path=raw, out_path=out, force=True)

    assert len(calls) == 1
    assert calls[0][0] == fetch.DEFAULT_SOURCE_URL
    assert out.read_text(encoding="utf-8") == EXPECTED
