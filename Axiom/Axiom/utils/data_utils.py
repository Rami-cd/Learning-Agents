from __future__ import annotations
from typing import Any
import pandas as pd
import numpy as np
from state import EDAFacts, EDASignals

def _to_builtin(value: Any) -> Any:
    """Convert numpy scalars and NaN to plain Python types."""
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass

    return value

def _series_to_dict(series: pd.Series, round_digits: int | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in series.items():
        built = _to_builtin(value)
        if isinstance(built, float) and round_digits is not None:
            built = round(built, round_digits)
        result[str(key)] = built
    return result

def _infer_target_type(series: pd.Series) -> str:
    """Classify the target column as binary, multiclass, continuous, or unknown."""
    if series.empty:
        return "unknown"
    if not pd.api.types.is_numeric_dtype(series):
        n = series.nunique(dropna=True)
        return "binary" if n == 2 else "multiclass"
    n = series.nunique(dropna=True)
    if n == 2:
        return "binary"
    if n <= 20:
        return "multiclass"
    return "continuous"

def _is_likely_id(series: pd.Series, n_rows: int) -> bool:
    non_null = series.dropna()
    if non_null.empty:
        return False

    unique_ratio = non_null.nunique() / max(len(non_null), 1)
    name = str(series.name).lower()

    if "id" in name and unique_ratio >= 0.8:
        return True

    if pd.api.types.is_string_dtype(series) or series.dtype == object:
        return unique_ratio >= 0.9 and non_null.nunique() >= min(20, max(1, n_rows // 2))

    return False

def _feature_quality(
    facts: EDAFacts,
    high_missing: set[str],
    low_variance: set[str],
    likely_id: set[str],
    outlier_cols: set[str],
) -> dict[str, str]:
    """
    Assign a quality label to each column. Priority order is documented:
      1. drop_id            — unique identifier, carries no signal
      2. drop_high_missing  — too much data absent to be useful
      3. drop_low_variance  — near-constant, carries no signal
      4. outliers_present   — keep but requires treatment
      5. keep_numeric       — clean numeric feature
      6. encode_categorical — categorical, needs encoding
      7. keep               — default
    """
    quality: dict[str, str] = {}
    for col in facts.column_types:
        if col in likely_id:
            quality[col] = "drop_id"
        elif col in high_missing:
            quality[col] = "drop_high_missing"
        elif col in low_variance:
            quality[col] = "drop_low_variance"
        elif col in outlier_cols:
            quality[col] = "outliers_present"
        elif col in facts.numeric_columns:
            quality[col] = "keep_numeric"
        elif col in facts.categorical_columns:
            quality[col] = "encode_categorical"
        else:
            quality[col] = "keep"
    return quality


# ── Public API ────────────────────────────────────────────────────────────────
def compute_eda_facts(df: pd.DataFrame, target_column: str | None = None) -> EDAFacts:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if target_column is not None and target_column not in df.columns:
        raise ValueError(f"target_column '{target_column}' not found in dataframe.")

    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = [col for col in df.columns if col not in numeric_columns]

    missing_values = _series_to_dict(df.isna().sum())
    missing_pct = _series_to_dict(df.isna().mean(), round_digits=4)
    column_types = {col: str(dtype) for col, dtype in df.dtypes.items()}
    duplicate_rows = int(df.duplicated().sum())

    numeric_stats: dict[str, dict[str, Any]] = {}
    if numeric_columns:
        described = df[numeric_columns].describe().transpose()
        for col, row in described.iterrows():
            numeric_stats[str(col)] = _series_to_dict(row, round_digits=4)

    # Full correlation matrix across all numeric columns — nested dict for JSON safety
    numeric_correlations: dict[str, dict[str, float]] = {}
    if len(numeric_columns) >= 2:
        corr_matrix = df[numeric_columns].corr(numeric_only=True)
        numeric_correlations = {
            str(col): _series_to_dict(corr_matrix[col], round_digits=4)
            for col in corr_matrix.columns
        }

    class_distribution: dict[str, int] = {}
    target_type = "unknown"
    if target_column is not None and target_column in df.columns:
        target = df[target_column].dropna()
        target_type = _infer_target_type(target)
        if target_type in ("binary", "multiclass"):
            class_distribution = {
                str(k): int(v)
                for k, v in target.value_counts(dropna=False).items()
            }

    return EDAFacts(
        shape=tuple(df.shape),
        column_types=column_types,
        missing_values=missing_values,
        missing_pct=missing_pct,
        duplicate_rows=duplicate_rows,
        numeric_stats=numeric_stats,
        numeric_columns=[str(c) for c in numeric_columns],
        categorical_columns=[str(c) for c in categorical_columns],
        class_distribution=class_distribution,
        numeric_correlations=numeric_correlations,
        target_type=target_type,
    )


def compute_eda_signals(
    df: pd.DataFrame,
    facts: EDAFacts,
    target_column: str | None = None,
    missing_threshold: float = 0.4,
    low_variance_threshold: float = 0.01,
    high_correlation_threshold: float = 0.85,
) -> EDASignals:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if target_column is not None and target_column not in df.columns:
        raise ValueError(f"target_column '{target_column}' not found in dataframe.")

    numeric_columns = [col for col in facts.numeric_columns if col in df.columns]

    # Outliers via IQR
    outlier_columns: list[str] = []
    for col in numeric_columns:
        series = df[col].dropna()
        if len(series) < 5:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        outlier_ratio = ((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).mean()
        if outlier_ratio > 0.01:
            outlier_columns.append(str(col))

    # High missing
    high_missing = sorted(
        col for col, pct in facts.missing_pct.items()
        if pct is not None and float(pct) >= missing_threshold
    )

    # Low variance — deduplicated at the set level
    low_variance_set: set[str] = set()
    for col in df.columns:
        non_null = df[col].dropna()
        if non_null.empty:
            low_variance_set.add(str(col))
            continue
        if col in numeric_columns:
            if len(non_null) > 1 and float(non_null.var()) <= low_variance_threshold:
                low_variance_set.add(str(col))
        else:
            top_freq = non_null.astype(str).value_counts(normalize=True).iloc[0]
            if top_freq >= 0.99:
                low_variance_set.add(str(col))
    low_variance = sorted(low_variance_set)

    # Likely ID columns
    likely_id = sorted(
        str(col) for col in df.columns if _is_likely_id(df[col], len(df))
    )

    # Class imbalance ratio
    class_imbalance_ratio = 1.0
    if facts.class_distribution:
        counts = list(facts.class_distribution.values())
        if counts and max(counts) > 0:
            class_imbalance_ratio = round(min(counts) / max(counts), 4)

    # High correlation pairs — stored as list[list] for JSON round-trip safety
    high_correlation_pairs: list[list] = []
    corr_cols = [col for col in numeric_columns if col != target_column]
    if len(corr_cols) >= 2:
        corr_matrix = df[corr_cols].corr(numeric_only=True).abs()
        for i, left in enumerate(corr_matrix.columns):
            for right in corr_matrix.columns[i + 1:]:
                val = corr_matrix.loc[left, right]
                val_float = float(val)  # type: ignore
                if pd.notna(val) and val_float >= high_correlation_threshold:
                    high_correlation_pairs.append([str(left), str(right), round(val_float, 4)])
        high_correlation_pairs.sort(key=lambda x: x[2], reverse=True)

    # Target correlations (numeric target only, lives here not in facts)
    target_correlations: dict[str, float] = {}
    if target_column is not None and target_column in numeric_columns:
        target_corr = df[numeric_columns].corr(numeric_only=True)[target_column].dropna()
        target_corr = target_corr.drop(labels=[target_column], errors="ignore")
        target_correlations = {
            str(col): round(float(val), 4)
            for col, val in target_corr.sort_values(key=lambda s: s.abs(), ascending=False).items()
        }

    # Usable features: exclude target and blocked columns
    # Target is excluded by the explicit check, not by appearing in blocked_columns
    blocked = set(high_missing) | low_variance_set | set(likely_id)
    usable = [col for col in df.columns if col != target_column and col not in blocked]

    return EDASignals(
        outlier_columns=sorted(outlier_columns),
        high_missing_columns=high_missing,
        low_variance_columns=low_variance,
        likely_id_columns=likely_id,
        class_imbalance_ratio=class_imbalance_ratio,
        high_correlation_pairs=high_correlation_pairs,
        feature_quality=_feature_quality(
            facts=facts,
            high_missing=set(high_missing),
            low_variance=low_variance_set,
            likely_id=set(likely_id),
            outlier_cols=set(outlier_columns),
        ),
        target_correlations=target_correlations,
        n_usable_features=len(usable),
    )