import os
import json
import pandas as pd
from typing import Tuple, List, Dict
from src.preprocessing.cleaner import clean_text, validate_label


def audit_and_clean_dataset(
    df: pd.DataFrame,
    audit_csv_path: str,
    audit_report_json_path: str
) -> pd.DataFrame:
    """
    Audits the input raw DataFrame, records removed samples with justification reasons,
    outputs the removed_samples.csv and tweeteval_audit_report.json files,
    and returns the cleaned DataFrame.
    """
    original_samples = len(df)
    removed_records: List[Dict] = []
    removal_reasons = {
        "duplicates": 0,
        "empty_text": 0,
        "missing_text": 0,
        "invalid_label": 0,
        "malformed_record": 0,
        "other": 0
    }

    valid_records = []
    seen_texts = set()

    for idx, row in df.iterrows():
        orig_idx = row['original_index']
        raw_txt = row['raw_text']
        raw_lbl = row['raw_label']

        # 1. Missing text check
        if raw_txt is None:
            removed_records.append({
                'original_index': orig_idx,
                'text': '',
                'label': str(raw_lbl).strip() if raw_lbl is not None else '',
                'reason': 'missing_text'
            })
            removal_reasons['missing_text'] += 1
            continue

        # 2. Label validation check
        is_valid_lbl, parsed_lbl = validate_label(raw_lbl)
        if not is_valid_lbl:
            removed_records.append({
                'original_index': orig_idx,
                'text': clean_text(raw_txt),
                'label': str(raw_lbl).strip() if raw_lbl is not None else '',
                'reason': 'invalid_label'
            })
            removal_reasons['invalid_label'] += 1
            continue

        # 3. Clean text & empty text check
        cleaned = clean_text(raw_txt)
        if cleaned == "":
            removed_records.append({
                'original_index': orig_idx,
                'text': '',
                'label': parsed_lbl,
                'reason': 'empty_text'
            })
            removal_reasons['empty_text'] += 1
            continue

        # 4. Duplicate check
        if cleaned in seen_texts:
            removed_records.append({
                'original_index': orig_idx,
                'text': cleaned,
                'label': parsed_lbl,
                'reason': 'duplicate'
            })
            removal_reasons['duplicates'] += 1
            continue

        # Valid sample
        seen_texts.add(cleaned)
        valid_records.append({
            'original_index': orig_idx,
            'text': cleaned,
            'label': parsed_lbl
        })

    cleaned_df = pd.DataFrame(valid_records)
    final_samples = len(cleaned_df)
    removed_samples = len(removed_records)

    # Write audit CSV
    os.makedirs(os.path.dirname(audit_csv_path), exist_ok=True)
    removed_df = pd.DataFrame(removed_records, columns=['original_index', 'text', 'label', 'reason'])
    removed_df.to_csv(audit_csv_path, index=False, encoding='utf-8')

    # Write audit report JSON
    audit_report = {
        "original_samples": original_samples,
        "final_samples": final_samples,
        "removed_samples": removed_samples,
        "removal_reasons": removal_reasons
    }

    os.makedirs(os.path.dirname(audit_report_json_path), exist_ok=True)
    with open(audit_report_json_path, 'w', encoding='utf-8') as f:
        json.dump(audit_report, f, indent=2)

    return cleaned_df
