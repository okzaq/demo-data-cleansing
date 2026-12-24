"""HTTPの受付からAI判定までの動作確認（APIキー不要）。

Claude API は手元の偽サーバーで置き換えるため、外部通信も課金も発生しない。
"""

import json
import os
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import MAX_UPLOAD_BYTES, SAMPLES, app  # noqa: E402

client = TestClient(app)


@contextmanager
def _without_api_key():
    with patch.dict(os.environ):
        os.environ.pop("ANTHROPIC_API_KEY", None)
        yield


@contextmanager
def _fake_claude(text: str):
    """指定した本文を返す偽の Claude API。受け取ったリクエストのリストを渡す。"""
    received: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            received.append(body)
            payload = json.dumps({
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {
        "ANTHROPIC_API_KEY": "dummy",
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{server.server_port}",
    }
    try:
        with patch.dict(os.environ, env):
            yield received
    finally:
        server.shutdown()
        server.server_close()


def test_index():
    assert client.get("/").status_code == 200


def _upload(content: bytes):
    return client.post("/api/clean", files={"file": ("a.csv", content, "text/csv")})


def test_sample():
    with _without_api_key():
        for name in SAMPLES:
            assert client.get("/api/clean/sample", params={"name": name}).status_code == 200
    assert client.get("/api/clean/sample", params={"name": "none"}).status_code == 404


def test_upload_size_limit():
    assert _upload(b"a" * (MAX_UPLOAD_BYTES + 1)).status_code == 400


def test_upload_judged_by_claude():
    verdict = {"pair_id": 0, "same_entity": True, "confidence": 0.95, "reason": "偽応答"}
    answer = json.dumps({"verdicts": [verdict]}, ensure_ascii=False)
    with _fake_claude(answer) as received:
        response = _upload(SAMPLES["customers"].read_bytes())
    assert response.status_code == 200
    assert "偽応答" in response.text
    assert len(received) == 1
    assert received[0]["model"] == "claude-haiku-4-5"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
    print("all tests passed")
