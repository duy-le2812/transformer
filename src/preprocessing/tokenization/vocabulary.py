import os
import json
from collections import Counter
from typing import List, Dict, Union, Iterable, Optional


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]


class Vocabulary:
    """
    Vocabulary manager for custom tokenization.
    Enforces strict mapping of special tokens:
        <PAD> -> 0
        <UNK> -> 1
        <BOS> -> 2
        <EOS> -> 3
    """

    def __init__(self, token2id: Optional[Dict[str, int]] = None):
        if token2id is not None:
            self.token2id = dict(token2id)
            self.id2token = {v: k for k, v in self.token2id.items()}
        else:
            self.token2id = {
                PAD_TOKEN: PAD_ID,
                UNK_TOKEN: UNK_ID,
                BOS_TOKEN: BOS_ID,
                EOS_TOKEN: EOS_ID,
            }
            self.id2token = {
                PAD_ID: PAD_TOKEN,
                UNK_ID: UNK_TOKEN,
                BOS_ID: BOS_TOKEN,
                EOS_ID: EOS_TOKEN,
            }

        self.token_counts: Dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.token2id)

    def build_from_tokenized_texts(
        self,
        tokenized_texts: Iterable[List[str]],
        min_freq: int = 1
    ) -> None:
        """
        Builds vocabulary deterministically from tokenized texts (e.g. training set).
        """
        counter = Counter()
        for tokens in tokenized_texts:
            counter.update(tokens)

        self.token_counts = dict(counter)

        # Sort deterministically by count (descending) then alphabetically
        sorted_tokens = sorted(
            [tok for tok, count in counter.items() if count >= min_freq and tok not in SPECIAL_TOKENS],
            key=lambda tok: (-counter[tok], tok)
        )

        for token in sorted_tokens:
            if token not in self.token2id:
                new_id = len(self.token2id)
                self.token2id[token] = new_id
                self.id2token[new_id] = token

    def token_to_id(self, token: str) -> int:
        return self.token2id.get(token, UNK_ID)

    def id_to_token(self, token_id: int) -> str:
        return self.id2token.get(token_id, UNK_TOKEN)

    def get_stats(self) -> Dict[str, int]:
        total_tokens = sum(self.token_counts.values())
        singletons = sum(1 for count in self.token_counts.values() if count == 1)
        return {
            "vocab_size": len(self.token2id),
            "unique_raw_tokens": len(self.token_counts),
            "total_token_occurrences": total_tokens,
            "singleton_tokens": singletons,
        }

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.token2id, f, indent=4, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: str) -> "Vocabulary":
        with open(filepath, 'r', encoding='utf-8') as f:
            token2id = json.load(f)
        vocab = cls(token2id=token2id)
        return vocab
