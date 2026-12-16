"""Data utilities for the Banking77 intent-classification project."""
import re

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


def clean_text(text: str) -> str:
    """Minimal, stateless cleaning: collapse whitespace and strip the ends."""
    return " ".join(str(text).split())


def normalize_for_overlap(text: str) -> str:
    """Aggressive normalization used ONLY for leakage checks, never for training.

    Lowercases and removes punctuation so near-duplicates that differ only in
    case or punctuation are caught.
    """
    text = re.sub(r"[^a-z0-9 ]", "", clean_text(text).lower())
    return " ".join(text.split())


def make_splits(train_df: pd.DataFrame, val_size: float = 0.15, seed: int = SEED):
    """Stratified train/validation split of the original training data."""
    train, val = train_test_split(
        train_df,
        test_size=val_size,
        stratify=train_df["label"],
        random_state=seed,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True)


def count_overlap(df_a: pd.DataFrame, df_b: pd.DataFrame, normalizer=None, col: str = "text") -> int:
    """Number of rows in df_a whose (optionally normalized) text also appears in df_b."""
    f = normalizer or (lambda x: x)
    keys_b = {f(t) for t in df_b[col]}
    return sum(f(t) in keys_b for t in df_a[col])