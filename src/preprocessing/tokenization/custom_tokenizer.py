import re
from typing import List, Dict, Any, Optional
from src.preprocessing.tokenization.base_tokenizer import BaseTokenizer
from src.preprocessing.tokenization.vocabulary import (
    Vocabulary, PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN,
    PAD_ID, UNK_ID, BOS_ID, EOS_ID
)


class CustomTokenizer(BaseTokenizer):
    """
    Deterministic social-media tokenizer for custom Transformer architectures.
    Handles URLs, mentions, hashtags, emoticons, emojis, contractions, and repeated punctuation.
    """

    # Compiled Regex pattern for social media tokenization
    TOKEN_REGEX = re.compile(
        r'(?:https?://\S+|www\.\S+)'                               # URLs
        r'|(?:\@\w+)'                                             # Mentions (@user)
        r'|(?:\#\w+)'                                             # Hashtags (#happy)
        r'|(?:\d+(?:,\d+)*(?:\.\d+)?%?)'                          # Numbers, percentages, amounts
        r'|[::;=]-?[()DpdP\/\|\\]'                               # Standard emoticons :) :( :-D
        r'|[\U0001F000-\U0001FFFF\u2600-\u27BF]'                 # Emojis
        r'|[!?.]{2,}'                                             # Repeated punctuation (!!!, ???)
        r'|\w+(?:\'\w+)?'                                         # Words & contractions (don't, I'm)
        r'|[^\w\s]'                                               # Single punctuation / remaining symbols
    )

    def __init__(self, vocabulary: Vocabulary, max_length: int = 32, padding: bool = True, truncation: bool = True):
        self.vocabulary = vocabulary
        self.max_length = max_length
        self.padding = padding
        self.truncation = truncation

    def tokenize_text(self, text: str) -> List[str]:
        """
        Tokenize raw social media text into a list of token strings.
        Preserves social media tokens (hashtags, mentions, URLs, emoticons, emojis).
        Case normalization: lowercases text.
        """
        if not text or not isinstance(text, str):
            return []

        cleaned_text = text.lower().strip()
        tokens = self.TOKEN_REGEX.findall(cleaned_text)
        return tokens

    def encode(self, text: str) -> Dict[str, List[int]]:
        """
        Encodes a single text string into input_ids and attention_mask.
        Adds <BOS> (2) and <EOS> (3), applies truncation preserving special tokens, and pads with <PAD> (0).
        """
        raw_tokens = self.tokenize_text(text)

        # Map tokens to IDs
        token_ids = [self.vocabulary.token_to_id(tok) for tok in raw_tokens]

        # Truncation logic: preserve <BOS> and <EOS>
        # Max content capacity when truncated: max_length - 2 (for BOS and EOS)
        if self.truncation and len(token_ids) > (self.max_length - 2):
            token_ids = token_ids[:(self.max_length - 2)]

        # Construct final sequence: <BOS> + token_ids + <EOS>
        input_ids = [BOS_ID] + token_ids + [EOS_ID]

        # Padding logic
        if self.padding and len(input_ids) < self.max_length:
            pad_count = self.max_length - len(input_ids)
            input_ids += [PAD_ID] * pad_count

        # Attention mask: 1 for real tokens + BOS/EOS, 0 ONLY for PAD
        attention_mask = [0 if token_id == PAD_ID else 1 for token_id in input_ids]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }

    def batch_encode(self, texts: List[str]) -> Dict[str, List[List[int]]]:
        """
        Encodes a batch of text strings.
        """
        batch_ids = []
        batch_masks = []
        for text in texts:
            encoded = self.encode(text)
            batch_ids.append(encoded["input_ids"])
            batch_masks.append(encoded["attention_mask"])

        return {
            "input_ids": batch_ids,
            "attention_mask": batch_masks
        }

    def decode(self, ids: List[int]) -> str:
        """
        Decodes a list of token IDs back into string space (excluding PAD, BOS, EOS).
        """
        tokens = []
        for token_id in ids:
            if token_id in (PAD_ID, BOS_ID, EOS_ID):
                continue
            tokens.append(self.vocabulary.id_to_token(token_id))
        return " ".join(tokens)
