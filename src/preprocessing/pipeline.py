import os
import json
import argparse
import pandas as pd

from src.preprocessing.loader import load_tweeteval_raw
from src.preprocessing.auditor import audit_and_clean_dataset
from src.preprocessing.splitter import split_dataset, check_data_leakage, RANDOM_SEED
from src.preprocessing.reporter import generate_visualizations, generate_dataset_statistics_json


def run_pipeline(
    raw_dir: str = os.path.join("data", "raw", "tweeteval"),
    audit_csv_path: str = os.path.join("data", "audit", "removed_samples.csv"),
    audit_report_json_path: str = os.path.join("reports", "tweeteval_audit_report.json"),
    cleaned_csv_path: str = os.path.join("data", "processed", "tweeteval_cleaned.csv"),
    splits_dir: str = os.path.join("data", "splits"),
    reports_dir: str = "reports",
    seed: int = RANDOM_SEED
) -> None:
    print("=" * 70)
    print("      TWEETEVAL SENTIMENT PREPROCESSING PIPELINE EXECUTION")
    print("=" * 70)

    # Step 1: Load raw dataset
    print(f"\n[Step 1/8] Loading raw TweetEval dataset from: {raw_dir}")
    raw_df = load_tweeteval_raw(raw_dir)
    print(f" -> Raw records loaded: {len(raw_df):,}")

    # Step 2: Audit and record removed samples
    print(f"\n[Step 2/8] Auditing dataset & recording removed samples...")
    cleaned_df = audit_and_clean_dataset(
        raw_df,
        audit_csv_path=audit_csv_path,
        audit_report_json_path=audit_report_json_path
    )
    print(f" -> Final clean samples: {len(cleaned_df):,}")
    print(f" -> Audit log written to: {audit_csv_path}")
    print(f" -> Audit report written to: {audit_report_json_path}")

    # Step 3: Save processed clean dataset
    print(f"\n[Step 3/8] Saving cleaned dataset to: {cleaned_csv_path}")
    os.makedirs(os.path.dirname(cleaned_csv_path), exist_ok=True)
    cleaned_df.to_csv(cleaned_csv_path, index=False, encoding='utf-8')
    print(" -> Cleaned dataset saved successfully.")

    # Step 4: Stratified dataset split
    print(f"\n[Step 4/8] Performing stratified split (65% Train, 15% Val, 20% Test) [Seed: {seed}]")
    train_df, val_df, test_df = split_dataset(cleaned_df, seed=seed)
    print(f" -> Train count:      {len(train_df):,}")
    print(f" -> Validation count: {len(val_df):,}")
    print(f" -> Test count:       {len(test_df):,}")

    # Step 5: Data leakage check
    print(f"\n[Step 5/8] Performing cross-split text data leakage check...")
    leakage_stats = check_data_leakage(train_df, val_df, test_df)
    print(f" -> Train / Validation overlap: {leakage_stats['train_val_overlap_count']}")
    print(f" -> Train / Test overlap:       {leakage_stats['train_test_overlap_count']}")
    print(f" -> Validation / Test overlap:  {leakage_stats['val_test_overlap_count']}")

    if leakage_stats['total_leakage_count'] > 0:
        raise ValueError(f"CRITICAL: Data leakage detected across splits! Total leaked: {leakage_stats['total_leakage_count']}")

    # Step 6: Save split datasets
    print(f"\n[Step 6/8] Saving split datasets to: {splits_dir}")
    os.makedirs(splits_dir, exist_ok=True)
    train_path = os.path.join(splits_dir, "train.csv")
    val_path = os.path.join(splits_dir, "validation.csv")
    test_path = os.path.join(splits_dir, "test.csv")

    train_df.to_csv(train_path, index=False, encoding='utf-8')
    val_df.to_csv(val_path, index=False, encoding='utf-8')
    test_df.to_csv(test_path, index=False, encoding='utf-8')
    print(" -> Splits saved: train.csv, validation.csv, test.csv")

    # Step 7: Generate visualizations and statistics
    print(f"\n[Step 7/8] Computing text length statistics and generating plots...")
    label_dist_png = os.path.join(reports_dir, "label_distribution.png")
    length_dist_png = os.path.join(reports_dir, "text_length_distribution.png")
    stats_json_path = os.path.join(splits_dir, "dataset_statistics.json")

    char_stats, word_stats = generate_visualizations(cleaned_df, label_dist_png, length_dist_png)

    with open(audit_report_json_path, 'r', encoding='utf-8') as f:
        audit_report = json.load(f)

    stats_summary = generate_dataset_statistics_json(
        audit_report=audit_report,
        cleaned_df=cleaned_df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        leakage_stats=leakage_stats,
        char_stats=char_stats,
        word_stats=word_stats,
        random_seed=seed,
        stats_json_path=stats_json_path
    )
    print(f" -> Generated: {label_dist_png}")
    print(f" -> Generated: {length_dist_png}")
    print(f" -> Generated: {stats_json_path}")

    # Step 8: Completion Status
    print(f"\n[Step 8/8] Verification complete!")
    print("-" * 70)
    print(" PREPROCESSING COMPLETE: PASS")
    print("-" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TweetEval Sentiment Preprocessing Pipeline")
    parser.add_argument("--raw_dir", type=str, default=os.path.join("data", "raw", "tweeteval"))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    run_pipeline(raw_dir=args.raw_dir, seed=args.seed)
