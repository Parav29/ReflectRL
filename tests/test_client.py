import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from serving.client import LLMClient, LLMError


class Fake:
    """A stand-in for vLLM's /v1/chat/completions that counts the requests that reach it."""

    def __init__(self, status=200):
        self.calls, self.status = 0, status
        fake = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.calls += 1
                self.send_response(fake.status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if fake.status != 200:
                    self.wfile.write(b'{"error": "boom"}')
                    return
                text = "echo:" + body["messages"][-1]["content"] + f"|t={body['temperature']}|seed={body.get('seed')}"
                self.wfile.write(json.dumps({
                    "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 4},
                }).encode())  # fmt: skip

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def fake():
    f = Fake()
    yield f
    f.close()


def ask(text):
    return [{"role": "user", "content": text}]


def test_second_identical_call_is_a_cache_hit_and_never_reaches_the_server(fake, tmp_path):
    c = LLMClient(fake.url, cache_path=tmp_path / "c.sqlite")
    first, second = c.chat(ask("hi")), c.chat(ask("hi"))
    assert (first.cached, second.cached) == (False, True)
    assert first.text == second.text == "echo:hi|t=0.0|seed=None"
    assert fake.calls == 1 and (c.hits, c.misses) == (1, 1)


def test_anything_that_changes_the_answer_changes_the_key(fake, tmp_path):
    c = LLMClient(fake.url, cache_path=tmp_path / "c.sqlite")
    c.chat(ask("hi"))
    c.chat(ask("hi!"))
    c.chat(ask("hi"), max_tokens=7)
    c.chat(ask("hi"), top_p=0.5)
    assert fake.calls == 4 and c.hits == 0


def test_cache_persists_across_clients(fake, tmp_path):
    LLMClient(fake.url, cache_path=tmp_path / "c.sqlite").chat(ask("hi"))
    again = LLMClient(fake.url, cache_path=tmp_path / "c.sqlite").chat(ask("hi"))
    assert again.cached and fake.calls == 1


def test_use_cache_false_always_calls_and_writes_nothing(fake, tmp_path):
    c = LLMClient(fake.url, cache_path=tmp_path / "c.sqlite")
    c.chat(ask("hi"), use_cache=False)
    c.chat(ask("hi"), use_cache=False)
    assert fake.calls == 2 and not c.chat(ask("hi")).cached


def test_sampling_without_a_seed_refuses_to_cache(fake, tmp_path):
    c = LLMClient(fake.url, cache_path=tmp_path / "c.sqlite")
    with pytest.raises(ValueError, match="seed"):
        c.chat(ask("hi"), temperature=0.7)
    assert c.chat(ask("hi"), temperature=0.7, seed=1).text.endswith("seed=1")  # seeded: allowed
    assert c.chat(ask("hi"), temperature=0.7, use_cache=False)  # uncached: allowed


def test_chat_many_keeps_input_order_and_dedupes_through_the_cache(fake, tmp_path):
    c = LLMClient(fake.url, cache_path=tmp_path / "c.sqlite")
    out = c.chat_many([ask(str(i)) for i in range(20)], workers=8)
    assert [o.text.split("|")[0] for o in out] == [f"echo:{i}" for i in range(20)]
    again = c.chat_many([ask(str(i)) for i in range(20)], workers=8)
    assert all(o.cached for o in again) and fake.calls == 20


def test_server_errors_raise_and_are_not_cached(tmp_path):
    f = Fake(status=400)
    try:
        c = LLMClient(f.url, cache_path=tmp_path / "c.sqlite", retries=2)
        with pytest.raises(LLMError, match="HTTP 400"):
            c.chat(ask("hi"))
        assert f.calls == 1  # a 4xx is not retried
        f.status = 200
        assert not c.chat(ask("hi")).cached
    finally:
        f.close()


def test_default_cache_is_per_served_weights(tmp_path, monkeypatch):
    """Same served name, different weights behind it: different cache files, so answers never cross over."""
    import serving.client as sc

    monkeypatch.setattr(sc, "CACHE_DIR", tmp_path)
    for root in ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"):
        monkeypatch.setattr(sc.requests, "get", lambda *a, root=root, **k: type("R", (), {"json": lambda self: {"data": [{"id": "executor", "root": root}]}})())
        assert sc.LLMClient(base_url="http://127.0.0.1:8000/v1").cache_path.name == f"llm-8000-{root.replace('/', '_')}.sqlite"


def test_default_cache_refuses_when_the_server_is_unknown():
    with pytest.raises(LLMError, match="cannot tell which model"):
        LLMClient(base_url="http://127.0.0.1:9/v1")
