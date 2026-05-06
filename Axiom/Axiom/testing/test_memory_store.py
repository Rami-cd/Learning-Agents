"""Tests for memory/memory_store.py — Redis is fully mocked."""
from __future__ import annotations

import json
import sys
import os
from unittest.mock import MagicMock, patch, call

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from memory.memory_store import MemoryStore

# ── Fixture ───────────────────────────────────────────────────────────────────

@pytest.fixture()
def store():
    with patch("memory.memory_store.redis.from_url") as mock_from_url:
        mock_client = MagicMock()
        mock_from_url.return_value = mock_client
        s = MemoryStore("redis://localhost:6379")
        s._mock = mock_client   # type: ignore  # expose for assertions
        yield s


# ── set ───────────────────────────────────────────────────────────────────────

def test_set_simple_value(store):
    store.set("key", {"a": 1})
    store._mock.set.assert_called_once_with("key", json.dumps({"a": 1}))


def test_set_with_ttl(store):
    store.set("key", "value", ttl=60)
    store._mock.setex.assert_called_once_with("key", 60, json.dumps("value"))


def test_set_without_ttl_uses_set_not_setex(store):
    store.set("key", 42)
    store._mock.set.assert_called_once()
    store._mock.setex.assert_not_called()


def test_set_serializes_nested_dict(store):
    value = {"nested": {"list": [1, 2, 3], "flag": True}}
    store.set("k", value)
    store._mock.set.assert_called_once_with("k", json.dumps(value))


def test_set_falls_back_to_str_for_non_serializable(store):
    # default=str should handle things like datetimes without raising
    from datetime import datetime
    dt = datetime(2024, 1, 1)
    store.set("k", {"ts": dt})   # should not raise
    store._mock.set.assert_called_once()


# ── get ───────────────────────────────────────────────────────────────────────

def test_get_existing_key(store):
    store._mock.get.return_value = json.dumps({"a": 1}).encode()
    result = store.get("key")
    assert result == {"a": 1}


def test_get_missing_key_returns_none(store):
    store._mock.get.return_value = None
    assert store.get("missing") is None


def test_get_string_value(store):
    store._mock.get.return_value = json.dumps("hello").encode()
    assert store.get("k") == "hello"


def test_get_list_value(store):
    store._mock.get.return_value = json.dumps([1, 2, 3]).encode()
    assert store.get("k") == [1, 2, 3]


def test_get_integer_value(store):
    store._mock.get.return_value = json.dumps(99).encode()
    assert store.get("k") == 99


# ── delete ────────────────────────────────────────────────────────────────────

def test_delete_calls_redis_delete(store):
    store.delete("key")
    store._mock.delete.assert_called_once_with("key")


# ── exists ────────────────────────────────────────────────────────────────────

def test_exists_true(store):
    store._mock.exists.return_value = 1
    assert store.exists("key") is True


def test_exists_false(store):
    store._mock.exists.return_value = 0
    assert store.exists("key") is False


# ── clear ─────────────────────────────────────────────────────────────────────

def test_clear_calls_flushdb(store):
    store.clear()
    store._mock.flushdb.assert_called_once()


# ── round-trip ────────────────────────────────────────────────────────────────

def test_set_then_get_round_trip(store):
    """Simulate a full write/read cycle."""
    payload = {"facts": {"shape": [200, 8], "target_type": "binary"}}
    serialized = json.dumps(payload)

    store.set("eda_state", payload)
    store._mock.get.return_value = serialized.encode()

    result = store.get("eda_state")
    assert result == payload


def test_pipeline_keys_independent(store):
    """Different keys don't interfere."""
    store.set("eda_state", {"a": 1})
    store.set("cleaning_data", {"b": 2})
    assert store._mock.set.call_count == 2