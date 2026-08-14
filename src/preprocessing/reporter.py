import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Any, Tuple
from src.preprocessing.cleaner import LABEL_MAP


def compute_length_stats(series: pd.Series) -> Dict[str, float]:
    """
    Calculates Min, Mean, Median, P90, P95, P99, Max for a numerical series.
    """
    arr = series.to_numpy()
    return {
        "min": int(np.min(arr)),
        "mean": float(round(np.mean(arr), 2)),
        "median": float(round(np.median(arr), 2)),
        "p90": float(round(np.percentile(arr, 90), 2)),
        "p95": float(round(np.percentile(arr, 95), 2)),
        "p99": float(round(np.percentile(arr, 99), 2)),
        "max": int(np.max(arr))
    }


def generate_visualizations(
    cleaned_df: pd.DataFrame,
    label_dist_png_path: str,
    length_dist_png_path: str
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Generates plots for label distribution and text length distributions.
    Returns calculated length statistics for characters and words.
    """
    os.makedirs(os.path.dirname(label_dist_png_path), exist_ok=True)
    os.makedirs(os.path.dirname(length_dist_png_path), exist_ok=True)

    # 1. Label distribution plot
    plt.figure(figsize=(8, 5))
    counts = cleaned_df['label'].value_counts().sort_index()
    total = len(cleaned_df)
    labels = [f"{LABEL_MAP[i]} ({i})" for i in counts.index]
    values = counts.values
    colors = ['#e74c3c', '#95a5a6', '#2ecc71']

    bars = plt.bar(labels, values, color=colors, width=0.5, edgecolor='black', linewidth=0.8)
    plt.title("TweetEval Cleaned Label Distribution", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Sentiment Class", fontsize=12, labelpad=10)
    plt.ylabel("Sample Count", fontsize=12, labelpad=10)
    plt.grid(axis='y', linestyle='--', alpha=0.5)

    for bar, val in zip(bars, values):
        pct = (val / total) * 100
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + (max(values) * 0.015),
            f"{val:,}\n({pct:.2f}%)",
            ha='center', va='bottom', fontsize=10, fontweight='bold'
        )

    plt.ylim(0, max(values) * 1.15)
    plt.tight_layout()
    plt.savefig(label_dist_png_path, dpi=300)
    plt.close()

    # 2. Text length computation
    char_lengths = cleaned_df['text'].str.len()
    word_lengths = cleaned_df['text'].str.split().str.len()

    char_stats = compute_length_stats(char_lengths)
    word_stats = compute_length_stats(word_lengths)

    # 3. Text length distribution plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Character length histogram
    axes[0].hist(char_lengths, bins=40, color='#3498db', edgecolor='black', alpha=0.7)
    axes[0].set_title("Character Length Distribution", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Character Count", fontsize=10)
    axes[0].set_ylabel("Frequency", fontsize=10)
    axes[0].axvline(char_stats['p90'], color='orange', linestyle='--', label=f"P90: {char_stats['p90']}")
    axes[0].axvline(char_stats['p95'], color='red', linestyle='--', label=f"P95: {char_stats['p95']}")
    axes[0].axvline(char_stats['p99'], color='purple', linestyle='--', label=f"P99: {char_stats['p99']}")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis='y', linestyle='--', alpha=0.5)

    # Word length histogram
    axes[1].hist(word_lengths, bins=30, color='#9b59b6', edgecolor='black', alpha=0.7)
    axes[1].set_title("Word / Token-like Length Distribution", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Word Count", fontsize=10)
    axes[1].set_ylabel("Frequency", fontsize=10)
    axes[1].axvline(word_stats['p90'], color='orange', linestyle='--', label=f"P90: {word_stats['p90']}")
    axes[1].axvline(word_stats['p95'], color='red', linestyle='--', label=f"P95: {word_stats['p95']}")
    axes[1].axvline(word_stats['p99'], color='purple', linestyle='--', label=f"P99: {word_stats['p99']}")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(length_dist_png_path, dpi=300)
    plt.close()

    return char_stats, word_stats


def generate_dataset_statistics_json(
    audit_report: Dict[str, Any],
    cleaned_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    leakage_stats: Dict[str, Any],
    char_stats: Dict[str, Any],
    word_stats: Dict[str, Any],
    random_seed: int,
    stats_json_path: str
) -> Dict[str, Any]:
    """
    Generates dataset_statistics.json summarizing overall metrics and per-split label distributions.
    """
    total_cleaned = len(cleaned_df)

    def get_split_stats(df_split: pd.DataFrame) -> Dict[str, Any]:
        count = len(df_split)
        counts_by_label = df_split['label'].value_counts().to_dict()
        neg = counts_by_label.get(0, 0)
        neu = counts_by_label.get(1, 0)
        pos = counts_by_label.get(2, 0)
        return {
            "total_count": count,
            "negative": {"count": neg, "percentage": round((neg / count) * 100, 2) if count > 0 else 0.0},
            "neutral": {"count": neu, "percentage": round((neu / count) * 100, 2) if count > 0 else 0.0},
            "positive": {"count": pos, "percentage": round((pos / count) * 100, 2) if count > 0 else 0.0}
        }

    overall_neg = (cleaned_df['label'] == 0).sum()
    overall_neu = (cleaned_df['label'] == 1).sum()
    overall_pos = (cleaned_df['label'] == 2).sum()

    stats_data = {
        "dataset_name": "TweetEval Sentiment",
        "source": "data/raw/tweeteval",
        "original_sample_count": audit_report["original_samples"],
        "final_sample_count": audit_report["final_samples"],
        "removed_sample_count": audit_report["removed_samples"],
        "random_seed": random_seed,
        "split_ratio": {"train": 0.65, "validation": 0.15, "test": 0.20},
        "overall_distribution": {
            "negative": {"count": int(overall_neg), "percentage": round((overall_neg / total_cleaned) * 100, 2)},
            "neutral": {"count": int(overall_neu), "percentage": round((overall_neu / total_cleaned) * 100, 2)},
            "positive": {"count": int(overall_pos), "percentage": round((overall_pos / total_cleaned) * 100, 2)}
        },
        "split_distribution": {
            "train": get_split_stats(train_df),
            "validation": get_split_stats(val_df),
            "test": get_split_stats(test_df)
        },
        "audit_reasons": audit_report["removal_reasons"],
        "data_leakage": leakage_stats,
        "text_length_statistics": {
            "character_length": char_stats,
            "word_length": word_stats
        }
    }

    os.makedirs(os.path.dirname(stats_json_path), exist_ok=True)
    with open(stats_json_path, 'w', encoding='utf-8') as f:
        json.dump(stats_data, f, indent=2)

    return stats_data
