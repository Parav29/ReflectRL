"""The one client every executor call goes through. Same request, same answer, no second GPU call.

Responses are cached in SQLite (safe across threads and processes) under a hash of everything that
can change the answer. Counters make cache behaviour checkable instead of assumed.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import requests

CACHE_DIR = Path(__file__).resolve().parent.parent / "runs" / "cache"
# Default cache file: runs/cache/llm-<port>-<weights>.sqlite. The cache key holds the request, whose "model" is only the served name
# ("executor"), so the file is per server and per the weights actually behind that name: swapping the 1.5B for the 3B, or Ollama for
# vLLM, can never serve one model's answers as another's.
DEFAULT_CACHE = "per-server"


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class Completion:
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    cached: bool


class LLMClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "executor",
        cache_path: str | Path | None = DEFAULT_CACHE,
        timeout: float = 600.0,
        retries: int = 2,
    ):
        self.base_url, self.model, self.timeout, self.retries = base_url.rstrip("/"), model, timeout, retries
        self.hits = self.misses = 0
        if cache_path == DEFAULT_CACHE:
            port = self.base_url.rsplit(":", 1)[-1].split("/")[0]
            cache_path = CACHE_DIR / f"llm-{port}-{self.weights()}.sqlite"
        self.cache_path = Path(cache_path) if cache_path else None
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self._db() as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, request TEXT, response TEXT, created REAL)")

    def weights(self) -> str:
        """What the server really serves under self.model: vLLM's model root (the HF id), or Ollama's family-size-quantization."""
        try:
            entries = requests.get(f"{self.base_url}/models", timeout=30).json()["data"]
            entry = next(e for e in entries if e["id"] == self.model or e["id"].startswith(self.model + ":"))
            if entry.get("root") and entry["root"] != entry["id"]:
                tag = entry["root"]
            else:  # Ollama: /v1/models names the alias only; /api/show has the weights
                host = self.base_url.removesuffix("/v1")
                d = requests.post(f"{host}/api/show", json={"model": entry["id"]}, timeout=30).json()["details"]
                tag = f"{d['family']}-{d['parameter_size']}-{d['quantization_level']}"
        except Exception as e:
            raise LLMError(f"cannot tell which model {self.base_url} serves as {self.model!r} ({e}); "
                           "start the server first, or pass cache_path explicitly or None") from e
        return re.sub(r"[^A-Za-z0-9.-]+", "_", tag)

    def _db(self) -> sqlite3.Connection:
        return sqlite3.connect(self.cache_path, timeout=60)

    def chat(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        top_p: float = 1.0,
        seed: int | None = None,
        use_cache: bool = True,
    ) -> Completion:
        """use_cache=False reads and writes nothing; use it to test the server itself (e.g. determinism)."""
        if use_cache and self.cache_path and temperature > 0 and seed is None:
            raise ValueError("caching a temperature>0 call without a seed would return one sample forever; pass seed= or use_cache=False")
        request = {
            "model": self.model, "messages": messages, "temperature": temperature,
            "top_p": top_p, "max_tokens": max_tokens, "seed": seed,
        }  # fmt: skip
        key = hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        cached = use_cache and self.cache_path

        if cached:
            with self._db() as db:
                row = db.execute("SELECT response FROM cache WHERE key = ?", (key,)).fetchone()
            if row:
                self.hits += 1
                return Completion(**{**json.loads(row[0]), "cached": True})

        self.misses += 1
        body = {k: v for k, v in request.items() if v is not None}
        comp = self._post(body)
        if cached:
            with self._db() as db:
                db.execute(
                    "INSERT OR IGNORE INTO cache VALUES (?, ?, ?, ?)",
                    (key, json.dumps(request), json.dumps({k: v for k, v in comp.__dict__.items() if k != "cached"}), time.time()),
                )
        return comp

    def _post(self, body: dict) -> Completion:
        last = None
        for attempt in range(self.retries + 1):
            try:
                r = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout)
            except requests.ConnectionError as e:
                last = f"connection failed: {e}"
            else:
                if r.status_code == 200:
                    d = r.json()
                    choice = d["choices"][0]
                    usage = d.get("usage", {})
                    return Completion(
                        choice["message"]["content"] or "", choice.get("finish_reason") or "",
                        usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), False,
                    )  # fmt: skip
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code < 500:
                    break  # a 4xx will not get better by retrying
            time.sleep(2**attempt)
        raise LLMError(last)

    def chat_many(self, batch: list[list[dict]], *, workers: int = 32, **kwargs) -> list[Completion]:
        """Send many conversations at once (the server batches them). Results keep the input order."""
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda m: self.chat(m, **kwargs), batch))
