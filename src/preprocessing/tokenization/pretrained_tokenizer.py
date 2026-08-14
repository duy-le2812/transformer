from typing import List, Dict, Any, Optional
from src.preprocessing.tokenization.base_tokenizer import BaseTokenizer


class PretrainedTokenizerAdapter(BaseTokenizer):
    """
    Adapter interface for Hugging Face pretrained tokenizers (BERT, RoBERTa, DistilBERT).
    Enforces the common data contract: {"input_ids": [...], "attention_mask": [...]}.
    """

    def __init__(self, model_name: str = "bert-base-uncased", max_length: int = 32):
        self.model_name = model_name
        self.max_length = max_length
        self._tokenizer = None

    def _load_tokenizer(self):
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            except ImportError:
                raise ImportError(
                    "The 'transformers' package is required for PretrainedTokenizerAdapter. "
                    "Please install it via 'pip install transformers'."
                )

    def encode(self, text: str) -> Dict[str, List[int]]:
        self._load_tokenizer()
        encoded = self._tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True
        )
        return {
            "input_ids": list(encoded["input_ids"]),
            "attention_mask": list(encoded["attention_mask"])
        }

    def batch_encode(self, texts: List[str]) -> Dict[str, List[List[int]]]:
        self._load_tokenizer()
        encoded = self._tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True
        )
        return {
            "input_ids": [list(x) for x in encoded["input_ids"]],
            "attention_mask": [list(x) for x in encoded["attention_mask"]]
        }

    def decode(self, ids: List[int]) -> str:
        self._load_tokenizer()
        return self._tokenizer.decode(ids, skip_special_tokens=True)
