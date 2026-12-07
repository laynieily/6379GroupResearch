"""IMDB sentiment dataset preparation for the GRU classifier."""
from __future__ import annotations

import re
from collections import Counter

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Subset

from . import split_indices

TOKEN_RE = re.compile(r"[a-z0-9]+")
YELP_DATASET = "fancyzhx/yelp_polarity"


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class _IMDBDataset(Dataset):
    def __init__(self, dataset, vocabulary: dict[str, int]):
        self.dataset = dataset
        self.vocabulary = vocabulary

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        item = self.dataset[index]
        tokens = _tokenize(item["text"])
        token_ids = [self.vocabulary.get(token, 1) for token in tokens]
        return torch.tensor(token_ids or [1], dtype=torch.long), int(item["label"])


def _collate(batch: list[tuple[torch.Tensor, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    sequences, labels = zip(*batch)
    return pad_sequence(sequences, batch_first=True, padding_value=0), torch.tensor(
        labels, dtype=torch.long
    )


def build(cfg: dict):
    from datasets import load_dataset

    d = cfg["data"]
    raw = load_dataset("stanfordnlp/imdb", cache_dir=d.get("root"))
    train_raw = raw["train"]

    counts = Counter(token for item in train_raw for token in _tokenize(item["text"]))
    max_vocab_size = d.get("max_vocab_size", 25000)
    vocabulary = {"<pad>": 0, "<unk>": 1}
    vocabulary.update(
        (token, index)
        for index, (token, _) in enumerate(
            sorted(counts.items(), key=lambda item: (-item[1], item[0]))[: max_vocab_size - 2],
            start=2,
        )
    )

    full_train = _IMDBDataset(train_raw, vocabulary)
    test = _IMDBDataset(raw["test"], vocabulary)
    train_idx, val_idx = split_indices(
        len(full_train), d.get("val_fraction", 0.1), d.get("split_seed", 0)
    )
    info = {
        "num_classes": 2,
        "task": "text",
        "vocab_size": len(vocabulary),
        "pad_idx": 0,
        "collate_fn": _collate,
    }

    # Distribution shift (docs/decisions.md): a second review domain, evaluated after training only.
    # Yelp Polarity test split, tokenized with the IMDB vocabulary; labels 0 = negative, 1 = positive,
    # the same meaning as IMDB.
    if (d.get("shift") or {}).get("enabled", False):
        yelp = load_dataset(YELP_DATASET, split="test", cache_dir=d.get("root"))
        info["shift_sets"] = {"yelp": _IMDBDataset(yelp, vocabulary)}

    return Subset(full_train, train_idx), Subset(full_train, val_idx), test, info
