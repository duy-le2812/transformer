import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, List

from src.preprocessing.tokenization.config import TokenizationConfig
from src.preprocessing.tokenization.vocabulary import Vocabulary, PAD_ID, UNK_ID, BOS_ID, EOS_ID
from src.preprocessing.tokenization.custom_tokenizer import CustomTokenizer
from src.preprocessing.tokenization.dataset import TokenizedDataset


def compute_sequence_statistics(raw_token_lengths: List[int]) -> Dict[str, Any]:
    if not raw_token_lengths:
        return {}
    arr = np.array(raw_token_lengths)
    return {
        "min": int(np.min(arr)),
        "mean": float(np.round(np.mean(arr), 2)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": int(np.max(arr))
    }


def run_tokenization_pipeline(config: TokenizationConfig = None) -> Dict[str, Any]:
    if config is None:
        config = TokenizationConfig()

    print("=" * 70)
    print("      UNIFIED TOKENIZATION & DATA PREPARATION PIPELINE")
    print("=" * 70)

    # Step 1: Load split files
    train_path = os.path.join(config.splits_dir, "train.csv")
    val_path = os.path.join(config.splits_dir, "validation.csv")
    test_path = os.path.join(config.splits_dir, "test.csv")

    print(f"\n[Step 1/7] Loading dataset splits from: {config.splits_dir}")
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    print(f" -> Train count:      {len(train_df):,}")
    print(f" -> Validation count: {len(val_df):,}")
    print(f" -> Test count:       {len(test_df):,}")
    total_count = len(train_df) + len(val_df) + len(test_df)
    print(f" -> Total dataset:    {total_count:,}")

    # Validate Schema
    TokenizedDataset.validate_schema(train_df, "train.csv")
    TokenizedDataset.validate_schema(val_df, "validation.csv")
    TokenizedDataset.validate_schema(test_df, "test.csv")

    # Step 2: Build Custom Vocabulary ONLY from train.csv
    print(f"\n[Step 2/7] Building Custom Vocabulary exclusively from train.csv...")
    vocab = Vocabulary()
    # Dummy tokenizer for raw string splitting to build vocabulary
    temp_tokenizer = CustomTokenizer(vocabulary=vocab, max_length=config.max_length)
    train_tokenized_texts = [temp_tokenizer.tokenize_text(str(text)) for text in train_df["text"]]
    
    vocab.build_from_tokenized_texts(train_tokenized_texts, min_freq=1)
    config.vocab_size = len(vocab)
    vocab_stats = vocab.get_stats()

    print(f" -> Vocabulary size:          {len(vocab):,}")
    print(f" -> Singletons (count = 1):   {vocab_stats['singleton_tokens']:,}")
    print(f" -> Total training token instances: {vocab_stats['total_token_occurrences']:,}")

    # Save vocab.json & tokenizer_config.json
    vocab_json_path = os.path.join(config.custom_tokenization_dir, "vocab.json")
    config_json_path = os.path.join(config.custom_tokenization_dir, "tokenizer_config.json")
    
    vocab.save(vocab_json_path)
    config.save(config_json_path)
    print(f" -> Saved vocabulary to: {vocab_json_path}")
    print(f" -> Saved config to:     {config_json_path}")

    # Step 3: Initialize Final CustomTokenizer
    tokenizer = CustomTokenizer(
        vocabulary=vocab,
        max_length=config.max_length,
        padding=config.padding,
        truncation=config.truncation
    )

    # Step 4: Tokenize Splits & Attach Labels
    print(f"\n[Step 3/7] Tokenizing splits with CustomTokenizer (max_length={config.max_length})...")
    train_records = TokenizedDataset.process_split(train_df, tokenizer, "train.csv")
    val_records = TokenizedDataset.process_split(val_df, tokenizer, "validation.csv")
    test_records = TokenizedDataset.process_split(test_df, tokenizer, "test.csv")

    # Step 5: Generate Statistics
    print(f"\n[Step 4/7] Computing sequence length, UNK rate, and truncation statistics...")
    
    # Calculate statistics per split
    def analyze_records(df: pd.DataFrame, records: List[Dict[str, Any]]):
        raw_lengths = [len(temp_tokenizer.tokenize_text(str(txt))) for txt in df["text"]]
        
        truncated_count = 0
        total_unk_count = 0
        total_tokens = 0

        # Note: input_ids contains BOS + content + EOS (+ PAD)
        # Raw content length before BOS/EOS is raw_lengths[i]
        # Capacity for content before truncation is max_length - 2
        for raw_len, rec in zip(raw_lengths, records):
            if raw_len > (config.max_length - 2):
                truncated_count += 1
            
            # Count UNK tokens in non-padded sequence
            ids = [i for i in rec["input_ids"] if i != PAD_ID]
            unk_in_seq = sum(1 for i in ids if i == UNK_ID)
            total_unk_count += unk_in_seq
            total_tokens += len(ids)

        trunc_pct = (truncated_count / len(records)) * 100 if records else 0.0
        unk_rate = (total_unk_count / total_tokens) * 100 if total_tokens > 0 else 0.0

        return {
            "samples": len(records),
            "raw_token_length_stats": compute_sequence_statistics(raw_lengths),
            "truncated_samples": truncated_count,
            "truncation_percentage": float(np.round(trunc_pct, 2)),
            "unk_token_count": total_unk_count,
            "unk_rate_percentage": float(np.round(unk_rate, 4))
        }

    stats_summary = {
        "dataset_name": config.source_dataset,
        "vocabulary_summary": vocab_stats,
        "max_length": config.max_length,
        "splits": {
            "train": analyze_records(train_df, train_records),
            "validation": analyze_records(val_df, val_records),
            "test": analyze_records(test_df, test_records)
        }
    }

    stats_json_path = os.path.join(config.custom_tokenization_dir, "tokenization_statistics.json")
    os.makedirs(os.path.dirname(stats_json_path), exist_ok=True)
    with open(stats_json_path, 'w', encoding='utf-8') as f:
        json.dump(stats_summary, f, indent=4, ensure_ascii=False)
    print(f" -> Saved statistics to: {stats_json_path}")

    # Step 6: Save Tokenized JSONL Outputs
    print(f"\n[Step 5/7] Saving tokenized output files to: {config.custom_tokenized_dir}")
    train_out_path = os.path.join(config.custom_tokenized_dir, "train.jsonl")
    val_out_path = os.path.join(config.custom_tokenized_dir, "validation.jsonl")
    test_out_path = os.path.join(config.custom_tokenized_dir, "test.jsonl")

    TokenizedDataset.save_jsonl(train_records, train_out_path)
    TokenizedDataset.save_jsonl(val_records, val_out_path)
    TokenizedDataset.save_jsonl(test_records, test_out_path)

    print(f" -> Train tokenized saved:      {train_out_path}")
    print(f" -> Validation tokenized saved: {val_out_path}")
    print(f" -> Test tokenized saved:       {test_out_path}")

    # Step 7: Integrity Checks
    print(f"\n[Step 6/7] Running integrity & alignment validation checks...")
    
    # 1. Check special tokens existence and IDs
    assert vocab.token_to_id("<PAD>") == 0, "<PAD> must be ID 0"
    assert vocab.token_to_id("<UNK>") == 1, "<UNK> must be ID 1"
    assert vocab.token_to_id("<BOS>") == 2, "<BOS> must be ID 2"
    assert vocab.token_to_id("<EOS>") == 3, "<EOS> must be ID 3"

    # 2. Verify record counts & alignment
    assert len(train_records) == len(train_df), f"Train count mismatch: {len(train_records)} vs {len(train_df)}"
    assert len(val_records) == len(val_df), f"Val count mismatch: {len(val_records)} vs {len(val_df)}"
    assert len(test_records) == len(test_df), f"Test count mismatch: {len(test_records)} vs {len(test_df)}"

    # 3. Verify row alignment & sequence validity
    for split_name, df, records in [("train", train_df, train_records), ("val", val_df, val_records), ("test", test_df, test_records)]:
        for idx in range(min(500, len(records))):
            rec = records[idx]
            lbl = int(df.iloc[idx]["label"])
            assert rec["label"] == lbl, f"Label mismatch at {split_name} row {idx}: {rec['label']} vs {lbl}"
            assert len(rec["input_ids"]) == config.max_length, f"Max length violation at {split_name} row {idx}"
            assert len(rec["attention_mask"]) == config.max_length, f"Mask length violation at {split_name} row {idx}"
            
            # Special tokens check
            assert rec["input_ids"][0] == BOS_ID, f"Missing BOS at {split_name} row {idx}"
            
            # Mask check: 1 for non-PAD (including BOS/EOS), 0 for PAD
            for token_id, mask in zip(rec["input_ids"], rec["attention_mask"]):
                if token_id == PAD_ID:
                    assert mask == 0, f"PAD token should have mask 0 at {split_name} row {idx}"
                else:
                    assert mask == 1, f"Real/special token should have mask 1 at {split_name} row {idx}"

    print(" -> All integrity checks passed successfully.")

    print("\n" + "=" * 70)
    print(" TOKENIZATION PIPELINE: PASS")
    print("=" * 70)

    return stats_summary


if __name__ == "__main__":
    run_tokenization_pipeline()
