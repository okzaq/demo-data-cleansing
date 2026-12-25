"""曖昧ペアのAI判定（Claude API）。

ルールで判断しきれなかったペアだけをまとめて1リクエストで判定する。
確信度が閾値未満のものはマージせず「保留」にして人間の確認に委ねる。

ANTHROPIC_API_KEY が未設定の環境ではモック判定で動作する
（ローカル開発・API費用ゼロでのデモ用）。
"""

from __future__ import annotations

import json
import logging
import os
from typing import Literal

import anthropic
from pydantic import BaseModel, Field, ValidationError

from .matching import MatchPair

logger = logging.getLogger(__name__)

# デモ用途のためコスト最優先で Haiku を使用（判定タスクには十分な精度）
MODEL = "claude-haiku-5-5"
EFFORT = "medium"         # AIがどれだけ考えてから答えるか
MAX_OUTPUT_TOKENS = 16000  # 考える分も含む上限。超えると答えが途切れ、全て保留になる

# 1回でAIに送る量の上限（答えの途切れとコスト暴走の防止）
MAX_AI_PAIRS = 100       # 超えた分は手がかりの弱い順に「保留」へ回す
MAX_FIELD_CHARS = 200    # 1項目の文字数。超えた分は切り捨てて送る

MERGE_THRESHOLD = 0.85   # これ以上の確信度で「同一」→ マージ
HOLD_THRESHOLD = 0.5     # これ以上なら「保留」アラート、未満は別人と確定

SYSTEM_PROMPT = f"""\
あなたは日本の顧客データ・施設データの名寄せ（同一エンティティ判定）の専門家です。
2件のレコードが同一の人物（または施設・法人）を指すかを判定してください。

判定の観点:
- 姓名の表記揺れ（旧字体/新字体、外字、通称）、結婚等による改姓の可能性
- 住所の転居可能性（同一人物でも住所が異なることはある）
- 入力ミスの可能性（電話番号の1桁違い、メールのドメイン違い等）
- 同姓同名の別人の可能性（生年月日や住所が明確に異なる場合）

まず reason に判定根拠を日本語で1文書き、その結論に合う judgement を次の3つから選ぶこと。
same_probability は「2件が同一である」確率 (0.0〜1.0) で、選んだ judgement の範囲で付けること。自分の判定への自信の度合いではない。
- same（{MERGE_THRESHOLD} 以上）: 同一だと言い切れる。違いは表記揺れや1桁の入力ミスだけで説明できる
- unsure（{HOLD_THRESHOLD} 以上 {MERGE_THRESHOLD} 未満）: 名前などが一致し同一の可能性は残るが、決め手がない（生年月日が空欄など）。人が確認する。
  氏名が一致し生年月日が空欄の組は、転居や番号変更もあり得るので、電話番号や番地の違いだけで different にしない
- different（{HOLD_THRESHOLD} 未満）: 別だと言える根拠がある（施設の種類が違うなど）。両方に生年月日があり、
  1桁の入力ミスでは説明できないほど違うなら、名前・勤務先・電話番号が似ていても必ず different にする
迷う場合は same を選ばないこと。誤マージは誤分割より重大な事故である。
"""


def _make_client() -> anthropic.Anthropic:
    """IDリンク型APIキーは anthropic-workspace-id ヘッダーが必須のため、
    環境変数 ANTHROPIC_WORKSPACE_ID があれば付与する。"""
    workspace_id = os.environ.get("ANTHROPIC_WORKSPACE_ID", "")
    headers = {"anthropic-workspace-id": workspace_id} if workspace_id else None
    return anthropic.Anthropic(default_headers=headers)


class PairVerdict(BaseModel):
    # AIはこの順に書く。理由より先に数字を書かせると、理由と合わない数字になりやすい
    pair_id: int
    reason: str
    judgement: Literal["same", "unsure", "different"]
    same_probability: float = Field(
        description="2件が同一である確率。0.0=確実に別、1.0=確実に同一。判定への自信の度合いではない"
    )


class JudgeResponse(BaseModel):
    verdicts: list[PairVerdict]


class JudgeError(Exception):
    """AIが最後まで答えなかった（安全上の理由で断った・途中で切れたなど）。"""


def _format_record(row: dict[str, str], field_map: dict[str, str]) -> dict[str, str]:
    """AIに渡すレコード表現。マッピング済みフィールドのみ（余計な列は渡さない）。"""
    return {
        f: row.get(header, "")[:MAX_FIELD_CHARS]
        for f, header in field_map.items()
        if row.get(header, "")
    }


def judge_pairs(
    pairs: list[MatchPair],
    rows: list[dict[str, str]],
    field_map: dict[str, str],
) -> tuple[list[MatchPair], str]:
    """曖昧ペアを判定し verdict / confidence / explanation を書き込む。

    戻り値: (判定済みペア, 判定の状態)
    状態は claude=AIで判定 / mock=モック / none=判定する組なし / failed=AIが使えず全て保留
    """
    if not pairs:
        return pairs, "none"

    if not os.environ.get("ANTHROPIC_API_KEY"):
        return _mock_judge(pairs, rows, field_map), "mock"

    ranked = sorted(pairs, key=lambda p: p.strength, reverse=True)
    asked = ranked[:MAX_AI_PAIRS]
    for pair in ranked[MAX_AI_PAIRS:]:
        _hold_without_ai(
            pair, f"曖昧な組が多いため、デモ版では手がかりの強い{MAX_AI_PAIRS}組だけをAIで判定し、残りは保留"
        )

    try:
        verdicts = _ask_claude(asked, rows, field_map)
    except (anthropic.APIError, ValidationError, JudgeError):
        # 混雑・設定の誤り・答えの途中切れ・回答の拒否など。整形とルールの結果は返し、曖昧な組は人の確認に回す
        logger.exception("AI判定に失敗")
        for pair in asked:
            _hold_without_ai(pair, "AI判定を実行できなかったため保留")
        return pairs, "failed"

    for idx, pair in enumerate(asked):
        verdict = verdicts.get(idx)
        if verdict is None:
            _hold_without_ai(pair, "AI判定が返らなかったため保留")
            continue
        probability = verdict.same_probability
        in_hold_range = HOLD_THRESHOLD <= probability < MERGE_THRESHOLD
        pair.confidence = probability
        pair.explanation = verdict.reason
        # 統合と「別」は、AIの3択と確率がそろったときだけ。境目の数字の揺れで結論を変えない
        if verdict.judgement == "same" and MERGE_THRESHOLD <= probability <= 1:
            pair.verdict = "merge"
        elif verdict.judgement == "different" and 0 <= probability < HOLD_THRESHOLD:
            pair.verdict = "distinct"
        elif verdict.judgement == "unsure" or (verdict.judgement == "same" and in_hold_range):
            pair.verdict = "hold"
            pair.confidence = probability if in_hold_range else None
        else:
            _hold_without_ai(
                pair, f"AIの答えに食い違いがあるため保留（AIの説明: {verdict.reason}）"
            )
    return pairs, "claude"


def _hold_without_ai(pair: MatchPair, explanation: str) -> None:
    """AIの答えを使えないペアを、確信度なしの「保留」にする。"""
    pair.verdict, pair.confidence, pair.explanation = "hold", None, explanation


def _ask_claude(
    pairs: list[MatchPair],
    rows: list[dict[str, str]],
    field_map: dict[str, str],
) -> dict[int, PairVerdict]:
    """渡されたペアを1リクエストで Claude に渡し、pair_id → 判定 を返す。"""
    payload = [
        {
            "pair_id": idx,
            "candidate_reason": pair.reason,
            "record_a": _format_record(rows[pair.index_a], field_map),
            "record_b": _format_record(rows[pair.index_b], field_map),
        }
        for idx, pair in enumerate(pairs)
    ]

    client = _make_client()
    response = client.messages.parse(
        model=MODEL,
        max_tokens=MAX_OUTPUT_TOKENS,
        output_config={"effort": EFFORT},
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": (
                "次の各ペアについて同一エンティティかを判定してください。\n\n"
                + json.dumps(payload, ensure_ascii=False, indent=1)
            ),
        }],
        output_format=JudgeResponse,
    )
    answer = response.parsed_output
    if response.stop_reason != "end_turn" or answer is None:
        raise JudgeError(response.stop_reason)
    return {v.pair_id: v for v in answer.verdicts}


def _mock_judge(
    pairs: list[MatchPair],
    rows: list[dict[str, str]],
    field_map: dict[str, str],
) -> list[MatchPair]:
    """APIキーなし環境用の決定的モック。候補根拠の強さだけで機械的に振り分ける。"""
    for pair in pairs:
        if "フリガナが一致" in pair.reason:
            pair.verdict, pair.confidence = "merge", 0.9
            pair.explanation = "[モック判定] フリガナ一致を同一とみなす"
        elif "類似度 0.9" in pair.reason or "類似度 1.00" in pair.reason:
            pair.verdict, pair.confidence = "hold", 0.7
            pair.explanation = "[モック判定] 名前が酷似するため要確認"
        else:
            pair.verdict, pair.confidence = "hold", 0.6
            pair.explanation = "[モック判定] 判断材料不足のため保留"
    return pairs
