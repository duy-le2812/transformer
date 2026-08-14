import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Any

RANDOM_SEED = 42


def split_dataset(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    train_ratio: float = 0.65,
    val_ratio: float = 0.15,
    test_ratio: float = 0.20
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Performs stratified Train (65%), Validation (15%), and Test (20%) split
    preserves class proportions across all three splits.
    """
    temp_ratio = val_ratio + test_ratio
    # Step 1: Split into Train (65%) and Temp (35%)
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        random_state=seed,
        stratify=df['label']
    )

    # Step 2: Split Temp (35%) into Validation (15% of total) and Test (20% of total)
    val_fraction_in_temp = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=val_fraction_in_temp,
        random_state=seed,
        stratify=temp_df['label']
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def check_data_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Checks exact text overlap between splits.
    Returns dictionary with counts and overlapping text samples if any.
    """
    train_texts = set(train_df['text'])
    val_texts = set(val_df['text'])
    test_texts = set(test_df['text'])

    train_val_overlap = train_texts.intersection(val_texts)
    train_test_overlap = train_texts.intersection(test_texts)
    val_test_overlap = val_texts.intersection(test_texts)

    leakage_stats = {
        "train_val_overlap_count": len(train_val_overlap),
        "train_test_overlap_count": len(train_test_overlap),
        "val_test_overlap_count": len(val_test_overlap),
        "total_leakage_count": len(train_val_overlap) + len(train_test_overlap) + len(val_test_overlap),
        "examples": {
            "train_val": list(train_val_overlap)[:5],
            "train_test": list(train_test_overlap)[:5],
            "val_test": list(val_test_overlap)[:5]
        }
    }

    return leakage_stats
