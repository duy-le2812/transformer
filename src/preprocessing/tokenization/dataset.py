import os
import json
import pandas as pd
from typing import List, Dict, Any, Generator
from src.preprocessing.tokenization.base_tokenizer import BaseTokenizer


class TokenizedDataset:
    """
    Dataset handler for validating splits, running tokenization, attaching labels,
    and reading/writing tokenized datasets in standard JSONL format.
    """

    VALID_LABELS = {0, 1, 2}

    @classmethod
    def validate_schema(cls, df: pd.DataFrame, file_label: str = "CSV") -> None:
        """
        Validates that the input dataframe contains required fields ('text', 'label')
        and valid label values (0, 1, 2).
        """
        if "text" not in df.columns or "label" not in df.columns:
            raise ValueError(f"Schema Error: {file_label} missing required columns 'text' and/or 'label'. Found: {list(df.columns)}")

        invalid_labels = set(df["label"].unique()) - cls.VALID_LABELS
        if invalid_labels:
            raise ValueError(f"Schema Error: {file_label} contains invalid label values: {invalid_labels}. Allowed: {cls.VALID_LABELS}")

    @classmethod
    def process_split(cls, df: pd.DataFrame, tokenizer: BaseTokenizer, file_label: str = "split") -> List[Dict[str, Any]]:
        """
        Processes a dataframe split with the tokenizer and attaches sample labels.
        Preserves original row order strictly.
        """
        cls.validate_schema(df, file_label=file_label)

        records = []
        for idx, row in df.iterrows():
            text = str(row["text"])
            label = int(row["label"])

            encoded = tokenizer.encode(text)
            record = {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "label": label
            }
            records.append(record)

        return records

    @classmethod
    def save_jsonl(cls, records: List[Dict[str, Any]], filepath: str) -> None:
        """
        Saves tokenized records to a JSONL file.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')

    @classmethod
    def load_jsonl(cls, filepath: str) -> List[Dict[str, Any]]:
        """
        Loads tokenized records from a JSONL file.
        """
        records = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records
