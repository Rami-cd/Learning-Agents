import pytest
import numpy as np
import pandas as pd
from utils.data_utils import _to_builtin, _infer_target_type, compute_eda_facts, compute_eda_signals

def test_to_builtin_handles_numpy_and_nulls():
    # Test numpy conversions
    assert _to_builtin(np.int64(42)) == 42
    assert type(_to_builtin(np.int64(42))) is int
    
    assert _to_builtin(np.float32(3.14)) == np.float32(3.14).item()
    
    # Test pandas missing values
    assert _to_builtin(pd.NA) is None
    assert _to_builtin(np.nan) is None

def test_infer_target_type():
    binary_series = pd.Series([0, 1, 0, 1, 0])
    multiclass_series = pd.Series(["cat", "dog", "bird", "cat"])
    continuous_series = pd.Series(range(50)) # 50 unique values
    
    assert _infer_target_type(binary_series) == "binary"
    assert _infer_target_type(multiclass_series) == "multiclass"
    assert _infer_target_type(continuous_series) == "continuous"

@pytest.fixture
def toy_dataframe():
    return pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5],                 # Likely ID
        "age": [25, 30, np.nan, 40, 40],               # Numeric with 1 missing, 1 duplicate
        "status": ["active", "inactive", "active", "active", "active"], # Categorical, low variance
        "mostly_null": [1.0, np.nan, np.nan, np.nan, np.nan] # 80% missing
    })

def test_compute_eda_facts(toy_dataframe):
    facts = compute_eda_facts(toy_dataframe)
    
    # Test the hard math
    assert facts.shape == (5, 4)
    assert facts.missing_values["age"] == 1
    assert facts.missing_pct["mostly_null"] == 0.8
    
    # Test the typings
    assert "age" in facts.numeric_columns
    assert "status" in facts.categorical_columns

def test_compute_eda_signals(toy_dataframe):
    facts = compute_eda_facts(toy_dataframe)
    signals = compute_eda_signals(toy_dataframe, facts, missing_threshold=0.5)
    
    # Test the rules
    assert "mostly_null" in signals.high_missing_columns
    assert "customer_id" in signals.likely_id_columns
    
    # Test feature quality heuristic
    assert signals.feature_quality["customer_id"] == "drop_id"
    assert signals.feature_quality["mostly_null"] == "drop_high_missing"