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

from app.ai_judge import MAX_AI_PAIRS, MAX_FIELD_CHARS  # noqa: E402
from app.main import MAX_UPLOAD_BYTES, SAMPLES, app  # noqa: E402

client = TestClient(app)


@contextmanager
def _without_api_key():
    with patch.dict(os.environ):
        os.environ.pop("ANTHROPIC_API_KEY", None)
        yield


@contextmanager
def _fake_claude(text: str, status: int = 200, stop_reason: str = "end_turn"):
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
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "test"},
                    {"type": "text", "text": text},
                ],
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }).encode()
            self.send_response(status)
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


def _verdicts(*items) -> str:
    return json.dumps({"verdicts": [
        {"pair_id": i, "reason": "偽応答", "judgement": judgement, "same_probability": probability}
        for i, (judgement, probability) in enumerate(items)
    ]}, ensure_ascii=False)


def test_upload_judged_by_claude():
    with _fake_claude(_verdicts(("same", 0.95))) as received:
        response = _upload(SAMPLES["customers"].read_bytes())
    assert response.status_code == 200
    assert "偽応答" in response.text
    assert len(received) == 1
    assert received[0]["model"] == "claude-haiku-5-5"


def _facilities(answer: str, status: int = 200, stop_reason: str = "end_turn") -> dict:
    """施設サンプル（AIに回る組は2つ）を、偽の答えで処理する。"""
    with _fake_claude(answer, status, stop_reason):
        response = client.get("/api/clean/sample", params={"name": "facilities"})
    assert response.status_code == 200
    return response.json()


def test_contradictory_answer_is_held():
    # 「別」と判定しながら高い値を返す・範囲外の値を返す答えは、統合も別判定もせず保留にする
    for item in (("different", 0.9), ("same", 0.2), ("same", 90)):
        pairs = _facilities(_verdicts(item, ("different", 0.1)))["ai_pairs"]
        assert [p["verdict"] for p in pairs] == ["hold", "distinct"], item
        assert pairs[0]["confidence"] is None
        assert "食い違い" in pairs[0]["explanation"]


def test_unsure_answer_is_held_whatever_the_probability():
    # 「迷う」なら、確率が境目を越えて揺れても統合や別にしない。範囲外の確率は表示しない
    for probability, shown in ((0.6, 0.6), (0.45, None), (0.95, None)):
        pair = _facilities(_verdicts(("unsure", probability), ("same", 0.7)))["ai_pairs"]
        assert [p["verdict"] for p in pair] == ["hold", "hold"]
        assert [p["confidence"] for p in pair] == [shown, 0.7]
        assert pair[0]["explanation"] == "偽応答"


def test_failed_judgement_keeps_rule_results():
    # APIのエラー・答えの途中切れ・AIが回答を断った場合
    for answer, status, stop_reason in (
        ("", 401, "end_turn"),
        ('{"verdicts": [{"pair', 200, "max_tokens"),
        (_verdicts(("same", 0.95), ("same", 0.95)), 200, "refusal"),
    ):
        body = _facilities(answer, status, stop_reason)
        assert body["ai_status"] == "failed"
        assert [p["verdict"] for p in body["ai_pairs"]] == ["hold", "hold"]
        assert body["summary"]["merged_groups"] == 2  # ルールの統合は残る


def test_too_many_ambiguous_pairs():
    # 「山田 太郎」30行（435組）は互いに同名。似ているだけの1行が作る30組は、手がかりが弱い
    rows = ["氏名,住所", "山田 次郎," + "あ" * 1000] + [f"山田 太郎,架空市{i}" for i in range(30)]
    with _fake_claude(_verdicts(*[("different", 0.1)] * MAX_AI_PAIRS)) as received:
        body = _upload("\n".join(rows).encode()).json()
    pairs = body["ai_pairs"]
    assert len(pairs) == 465
    judged = [p for p in pairs if p["verdict"] == "distinct"]
    assert len(judged) == MAX_AI_PAIRS
    assert all(p["name_a"] == p["name_b"] for p in judged)
    assert all("残りは保留" in p["explanation"] for p in pairs if p["verdict"] == "hold")
    assert "あ" * (MAX_FIELD_CHARS + 1) not in received[0]["messages"][0]["content"]


def test_no_ambiguous_pairs():
    body = _upload("氏名,電話番号\n山田 太郎,1\n佐藤 花子,2\n".encode()).json()
    assert body["ai_status"] == "none"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
    print("all tests passed")
