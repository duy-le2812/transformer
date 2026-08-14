import os
import pandas as pd


def load_tweeteval_raw(raw_dir: str) -> pd.DataFrame:
    """
    Loads all raw TweetEval sentiment files (train, val, test) into a single DataFrame.
    Preserves original indices and split source annotations.
    """
    splits = ['train', 'val', 'test']
    records = []
    global_index = 0

    for split in splits:
        text_file = os.path.join(raw_dir, f"{split}_text.txt")
        label_file = os.path.join(raw_dir, f"{split}_labels.txt")

        if not os.path.exists(text_file):
            raise FileNotFoundError(f"Missing text file: {text_file}")
        if not os.path.exists(label_file):
            raise FileNotFoundError(f"Missing label file: {label_file}")

        with open(text_file, 'r', encoding='utf-8') as ft, open(label_file, 'r', encoding='utf-8') as fl:
            texts = ft.readlines()
            labels = fl.readlines()

        if len(texts) != len(labels):
            raise ValueError(f"Mismatched line count in {split}: {len(texts)} text vs {len(labels)} labels")

        for t, l in zip(texts, labels):
            records.append({
                'original_index': global_index,
                'raw_text': t,
                'raw_label': l,
                'source_split': split
            })
            global_index += 1

    df = pd.DataFrame(records)
    return df
