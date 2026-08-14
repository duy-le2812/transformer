from abc import ABC, abstractmethod
from typing import List, Dict, Any


class BaseTokenizer(ABC):
    """
    Abstract Base Tokenizer Interface.
    All tokenizers in the pipeline must expose consistent outputs.
    """

    @abstractmethod
    def encode(self, text: str) -> Dict[str, List[int]]:
        """
        Encode a single text sequence into input_ids and attention_mask.
        Returns:
            {"input_ids": [...], "attention_mask": [...]}
        """
        pass

    @abstractmethod
    def batch_encode(self, texts: List[str]) -> Dict[str, List[List[int]]]:
        """
        Encode a batch of text sequences.
        Returns:
            {"input_ids": [[...], ...], "attention_mask": [[...], ...]}
        """
        pass

    @abstractmethod
    def decode(self, ids: List[int]) -> str:
        """
        Decode a sequence of token IDs back into text.
        """
        pass
