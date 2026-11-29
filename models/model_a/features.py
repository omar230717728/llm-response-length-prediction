"""Deterministic, vector-free feature engineering for Model A."""

import gc
import os
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RE_EXPLICIT_LEN = re.compile(
    r"\b(\d{1,5})\s*(words?|sentences?|paragraphs?|lines?|bullet\s*points?|items?|steps?|pages?|characters?)\b",
    re.IGNORECASE,
)
RE_CODE_INTENT = re.compile(
    r"\b(code|python|javascript|java|c\+\+|sql|html|css|bash|script|function|class|algorithm|"
    r"debug|bug|error|exception|compile|regex|api|json|dataframe|implement|program|snippet)\b",
    re.IGNORECASE,
)
RE_CREATIVE_INTENT = re.compile(
    r"\b(essay|article|story|poem|poetry|song|lyrics|novel|screenplay|blog|speech|letter|"
    r"email|cover letter|report|chapter|fiction|dialogue|narrative)\b",
    re.IGNORECASE,
)
RE_EXPLAIN_INTENT = re.compile(
    r"\b(explain|describe|elaborate|compare|contrast|analyze|analysis|discuss|overview|"
    r"difference between|how does|why does|how do|why do|in detail|step[- ]by[- ]step|tutorial|guide)\b",
    re.IGNORECASE,
)
RE_LIST_INTENT = re.compile(
    r"\b(list|examples|ideas|steps|bullet|bullets|pros and cons|advantages|disadvantages|"
    r"tips|ways to|reasons|top \d+|give me \d+)\b",
    re.IGNORECASE,
)
RE_SHORT_QA_INTENT = re.compile(
    r"\b(yes or no|true or false|one word|one sentence|short answer|just the answer|"
    r"only the answer|who is|who was|when was|where is|how many|how old|what year|"
    r"capital of|translate|translation|define|definition|meaning of)\b",
    re.IGNORECASE,
)
RE_SUMMARIZE_INTENT = re.compile(
    r"\b(summarize|summary|tl;?dr|paraphrase|rewrite|rephrase|proofread|fix grammar|"
    r"correct this|shorten|condense|briefly|concise)\b",
    re.IGNORECASE,
)
RE_MATH_INTENT = re.compile(
    r"\b(solve|calculate|compute|equation|formula|proof|prove|integral|derivative|"
    r"matrix|probability|theorem|algebra|geometry|simplify|evaluate)\b",
    re.IGNORECASE,
)
RE_ROLEPLAY_INTENT = re.compile(
    r"\b(act as|pretend|you are a|you are an|roleplay|role-play|from now on|imagine you are|"
    r"persona|character|ignore previous)\b",
    re.IGNORECASE,
)
RE_STARTS_WH = re.compile(
    r"^\s*(what|who|where|when|why|how|which|is|are|can|could|do|does|did)\b",
    re.IGNORECASE,
)
RE_STARTS_IMP = re.compile(
    r"^\s*(write|create|make|generate|explain|list|give|tell|describe|provide|build|design|help|please)\b",
    re.IGNORECASE,
)


def extract_prompt_features_batch(prompts: pd.Series) -> pd.DataFrame:
    """Compute lexical, structural, and task-intent features from raw current_prompt strings."""
    n = len(prompts)
    p_char_len = np.empty(n, dtype=np.int32)
    p_word_cnt = np.empty(n, dtype=np.int32)
    p_line_cnt = np.empty(n, dtype=np.int32)
    p_qmark_cnt = np.empty(n, dtype=np.int16)
    p_upper_ratio = np.empty(n, dtype=np.float32)
    p_digit_ratio = np.empty(n, dtype=np.float32)
    p_has_code_fence = np.empty(n, dtype=np.int8)
    p_has_url = np.empty(n, dtype=np.int8)
    p_starts_wh = np.empty(n, dtype=np.int8)
    p_starts_imp = np.empty(n, dtype=np.int8)

    has_exp_len = np.empty(n, dtype=np.int8)
    exp_len_val = np.empty(n, dtype=np.int32)
    exp_len_words = np.empty(n, dtype=np.int8)
    exp_len_paras = np.empty(n, dtype=np.int8)

    c_code = np.empty(n, dtype=np.int16)
    c_creative = np.empty(n, dtype=np.int16)
    c_explain = np.empty(n, dtype=np.int16)
    c_list = np.empty(n, dtype=np.int16)
    c_short_qa = np.empty(n, dtype=np.int16)
    c_summarize = np.empty(n, dtype=np.int16)
    c_math = np.empty(n, dtype=np.int16)
    c_roleplay = np.empty(n, dtype=np.int16)

    for i, text in enumerate(prompts):
        if not isinstance(text, str):
            text = ""
        clen = len(text)
        p_char_len[i] = clen
        p_word_cnt[i] = len(text.split())
        p_line_cnt[i] = text.count("\n") + 1
        p_qmark_cnt[i] = min(text.count("?"), 32000)

        if clen > 0:
            p_upper_ratio[i] = sum(1 for ch in text if ch.isupper()) / clen
            p_digit_ratio[i] = sum(1 for ch in text if ch.isdigit()) / clen
        else:
            p_upper_ratio[i] = 0.0
            p_digit_ratio[i] = 0.0

        p_has_code_fence[i] = 1 if "```" in text else 0
        p_has_url[i] = 1 if ("http://" in text or "https://" in text) else 0
        p_starts_wh[i] = 1 if RE_STARTS_WH.search(text) else 0
        p_starts_imp[i] = 1 if RE_STARTS_IMP.search(text) else 0

        matches = RE_EXPLICIT_LEN.findall(text)
        if matches:
            has_exp_len[i] = 1
            vals = [int(m[0]) for m in matches]
            units = " ".join(m[1].lower() for m in matches)
            exp_len_val[i] = min(max(vals), 10000)
            exp_len_words[i] = 1 if "word" in units else 0
            exp_len_paras[i] = 1 if ("paragraph" in units or "page" in units) else 0
        else:
            has_exp_len[i] = 0
            exp_len_val[i] = 0
            exp_len_words[i] = 0
            exp_len_paras[i] = 0

        c_code[i] = len(RE_CODE_INTENT.findall(text))
        c_creative[i] = len(RE_CREATIVE_INTENT.findall(text))
        c_explain[i] = len(RE_EXPLAIN_INTENT.findall(text))
        c_list[i] = len(RE_LIST_INTENT.findall(text))
        c_short_qa[i] = len(RE_SHORT_QA_INTENT.findall(text))
        c_summarize[i] = len(RE_SUMMARIZE_INTENT.findall(text))
        c_math[i] = len(RE_MATH_INTENT.findall(text))
        c_roleplay[i] = len(RE_ROLEPLAY_INTENT.findall(text))

    return pd.DataFrame({
        "p_char_len": p_char_len,
        "p_word_cnt": p_word_cnt,
        "p_line_cnt": p_line_cnt,
        "p_qmark_cnt": p_qmark_cnt,
        "p_upper_ratio": p_upper_ratio,
        "p_digit_ratio": p_digit_ratio,
        "p_has_code_fence": p_has_code_fence,
        "p_has_url": p_has_url,
        "p_starts_wh": p_starts_wh,
        "p_starts_imp": p_starts_imp,
        "has_exp_len": has_exp_len,
        "exp_len_val": exp_len_val,
        "exp_len_words": exp_len_words,
        "exp_len_paras": exp_len_paras,
        "intent_code": c_code,
        "intent_creative": c_creative,
        "intent_explain": c_explain,
        "intent_list": c_list,
        "intent_short_qa": c_short_qa,
        "intent_summarize": c_summarize,
        "intent_math": c_math,
        "intent_roleplay": c_roleplay,
    })


def build_or_load_engineered_features(
    data_dir: str,
    cache_path: str,
    batch_size: int = 100_000,
) -> pd.DataFrame:
    """Load cached engineered features if present, otherwise compute them in memory-safe batches."""
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    examples_path = os.path.join(data_dir, "examples.parquet")
    numeric_path = os.path.join(data_dir, "numeric_features.parquet")

    pf = pq.ParquetFile(examples_path)
    batches = []
    for batch in pf.iter_batches(batch_size=batch_size, columns=["current_prompt"]):
        batches.append(extract_prompt_features_batch(batch.to_pandas()["current_prompt"]))

    df_new = pd.concat(batches, ignore_index=True)
    del batches
    gc.collect()

    df_base = pd.read_parquet(numeric_path)
    assert len(df_base) == len(df_new), "Row count mismatch between base and engineered features"

    if "previous_turn_count" in df_base.columns:
        df_base = df_base.drop(columns=["previous_turn_count"])

    df_new["total_input_tokens"] = (
        df_base["prompt_tokens"].values + df_base["history_tokens"].values
    ).astype(np.int32)
    df_new["hist_to_prompt_ratio"] = (
        df_base["history_tokens"].values / (df_base["prompt_tokens"].values + 1.0)
    ).astype(np.float32)
    df_new["is_first_turn"] = (df_base["turn_index"].values == 0).astype(np.int8)
    df_new["prompt_tokens_per_word"] = (
        df_base["prompt_tokens"].values / (df_new["p_word_cnt"].values + 1.0)
    ).astype(np.float32)

    df_eng = pd.concat([df_base.reset_index(drop=True), df_new.reset_index(drop=True)], axis=1)
    for col in df_eng.columns:
        if col == "sample_id":
            continue
        if df_eng[col].dtype == np.int64:
            df_eng[col] = df_eng[col].astype(np.int32)
        elif df_eng[col].dtype == np.float64:
            df_eng[col] = df_eng[col].astype(np.float32)

    feat_cols = [c for c in df_eng.columns if c != "sample_id"]
    assert np.isfinite(df_eng[feat_cols].to_numpy(dtype=np.float32)).all(), "Non-finite feature detected"

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    df_eng.to_parquet(cache_path, index=False)
    return df_eng