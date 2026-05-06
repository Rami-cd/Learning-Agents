from __future__ import annotations
import json
from typing import Any, cast
import redis

class MemoryStore:
    def __init__(self, url: str = "redis://localhost:6379") -> None:
        self._client = redis.from_url(url)

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        serialized = json.dumps(value, default=str)
        if ttl:
            self._client.setex(key, ttl, serialized)
        else:
            self._client.set(key, serialized)

    def get(self, key: str) -> Any:
        raw = self._client.get(key)
        if raw is None:
            return None
        raw_bytes = cast(bytes, raw)
        return json.loads(raw_bytes.decode('utf-8'))

    def delete(self, key: str) -> None:
        self._client.delete(key)

    def exists(self, key: str) -> bool:
        return bool(self._client.exists(key))

    def clear(self) -> None:
        self._client.flushdb()