from wordpilot.api import Predictor, split_context
from wordpilot.train import main


def _tiny_checkpoint(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("to be or not to be, that is the question. " * 20, encoding="utf-8")
    main(
        [
            "--corpus",
            str(corpus),
            "--checkpoint-dir",
            str(tmp_path),
            "--window",
            "3",
            "--embedding-dim",
            "8",
            "--hidden-dim",
            "8",
            "--batch-size",
            "8",
            "--epochs",
            "1",
            "--val-frac",
            "0.2",
        ]
    )
    return tmp_path / "best.pt"


def test_split_context():
    assert split_context("to be or not to b") == ("to be or not to ", "b")
    assert split_context("to be ") == ("to be ", None)


def test_predictor_returns_completions_and_next_words(tmp_path):
    predictor = Predictor.load(_tiny_checkpoint(tmp_path), device="cpu")

    result = predictor.predict("to b", temperature=0.8, top_k=3)

    assert result.partial == "b"
    assert result.completions
    assert all(item.text.lower().startswith("b") for item in result.completions)
    assert all(item.next_words for item in result.completions)
    assert result.next_words


def test_predictor_without_partial_only_returns_next_words(tmp_path):
    predictor = Predictor.load(_tiny_checkpoint(tmp_path), device="cpu")

    result = predictor.predict("to be ", temperature=0.8, top_k=3)

    assert result.partial is None
    assert result.completions == []
    assert result.next_words
