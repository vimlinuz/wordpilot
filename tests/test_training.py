import torch

from wordpilot.data.tokenizer import Tokenizer, tokenize
from wordpilot.data.windows import WindowedDataset
from wordpilot.model import GRULanguageModel, sample_from_logits, top_predictions
from wordpilot.train import main


def test_tokenizer_round_trip():
    tokens = tokenize("To be, or not to be - that is the question.")
    assert tokens[:5] == ["To", "be", ",", "or", "not"]
    assert "all's" in tokenize("all's")

    tokenizer = Tokenizer.build("To be, or not to be.")
    assert tokenizer.tokens[:2] == ["<bos>", "<unk>"]
    ids = tokenizer.encode("to be, unknownword")
    assert ids == [
        tokenizer.stoi["to"],
        tokenizer.stoi["be"],
        tokenizer.stoi[","],
        tokenizer.unk_id,
    ]
    assert (
        tokenizer.decode([tokenizer.stoi["To"], tokenizer.stoi["be"], tokenizer.stoi[","]])
        == "To be,"
    )


def test_windowed_dataset_pads_with_bos():
    dataset = WindowedDataset([1, 2, 3, 4], window=2, bos_id=0)
    assert len(dataset) == 4
    assert torch.equal(dataset[0][0], torch.tensor([0, 0]))
    assert dataset[0][1].item() == 1
    assert torch.equal(dataset[-1][0], torch.tensor([2, 3]))
    assert dataset[-1][1].item() == 4


def test_model_forward_shapes():
    model = GRULanguageModel(10, embedding_dim=4, hidden_dim=6, num_layers=2, dropout=0.1)
    logits, hidden = model(torch.randint(0, 10, (3, 5)))
    assert logits.shape == (3, 10)
    assert hidden.shape == (2, 3, 6)


def test_temperature_zero_is_argmax():
    tokenizer = Tokenizer(["<bos>", "<unk>", "a", "b", "c"])
    logits = torch.tensor([0.0, 0.0, 0.1, 5.0, 0.2])
    assert sample_from_logits(logits, temperature=0) == 3
    assert top_predictions(logits, tokenizer, k=2, temperature=0)[0][0] == "b"


def test_short_training_run_writes_checkpoint(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("to be or not to be, that is the question. " * 20, encoding="utf-8")
    checkpoint_dir = tmp_path / "checkpoints"

    assert (
        main(
            [
                "--corpus",
                str(corpus),
                "--checkpoint-dir",
                str(checkpoint_dir),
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
        == 0
    )

    assert (checkpoint_dir / "vocab.json").is_file()
    checkpoint = torch.load(checkpoint_dir / "last.pt", map_location="cpu", weights_only=False)
    assert checkpoint["epoch"] == 1
    assert checkpoint["val_loss"] > 0
