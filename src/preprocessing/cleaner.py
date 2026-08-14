import re
from typing import Tuple, Optional, Any

ALLOWED_LABELS = {0, 1, 2}
LABEL_MAP = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


def clean_text(text: Optional[str]) -> str:
    """
    Deterministically cleans input tweet text:
    - Removes leading and trailing whitespace.
    - Normalizes internal repeated whitespace (spaces, tabs, newlines) to a single space.
    - Preserves emojis, hashtags, @user mentions, sentiment punctuation (!, ?),
      negation words, and case sensitivity.
    """
    if text is None:
        return ""
    # Strip leading/trailing whitespace
    cleaned = text.strip()
    # Normalize internal repeated whitespaces to single space
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned


def validate_label(raw_label: Any) -> Tuple[bool, Optional[int]]:
    """
    Validates sentiment label.
    Must be integer convertible and strictly in {0, 1, 2}.
    Returns (is_valid, parsed_label_int).
    """
    if raw_label is None:
        return False, None
    try:
        val = int(str(raw_label).strip())
        if val in ALLOWED_LABELS:
            return True, val
        return False, None
    except (ValueError, TypeError):
        return False, None
