import os
import json
from dataclasses import dataclass, field, asdict
from typing import Dict, Any


@dataclass
class TokenizationConfig:
    tokenizer_type: str = "custom"
    vocab_size: int = 0
    max_length: int = 40
    padding: bool = True
    truncation: bool = True
    special_tokens: Dict[str, str] = field(default_factory=lambda: {
        "pad": "<PAD>",
        "unk": "<UNK>",
        "bos": "<BOS>",
        "eos": "<EOS>"
    })
    special_token_ids: Dict[str, int] = field(default_factory=lambda: {
        "<PAD>": 0,
        "<UNK>": 1,
        "<BOS>": 2,
        "<EOS>": 3
    })
    source_dataset: str = "TweetEval"
    random_seed: int = 42
    splits_dir: str = os.path.join("data", "splits")
    custom_tokenization_dir: str = os.path.join("data", "tokenization", "custom")
    custom_tokenized_dir: str = os.path.join("data", "tokenized", "custom")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=4, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: str) -> "TokenizationConfig":
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(**data)
