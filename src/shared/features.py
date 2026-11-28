"""Shared feature loading utilities."""
from pathlib import Path
import pandas as pd
INPUT_COLUMNS = ["sample_id","conversation_id","group_id","model_id","language","model_text","turn_index","previous_turn_count","prompt_tokens","history_tokens","input_truncated","response_tokens","length_class","split"]
def load_processed(root="."):
    root = Path(root)/"data"/"processed"
    return pd.read_parquet(root/"examples.parquet", columns=INPUT_COLUMNS), pd.read_parquet(root/"numeric_features.parquet")
