# demo-data-cleansing

クラウドワークス応募用ポートフォリオの自主制作デモ。
**架空の要件・架空のデータで作成しており、実案件の納品物ではない**（READMEにも明記済み。外さないこと）。

## 何のデモか

表記揺れだらけの顧客/施設CSVを 3段階で処理する:

1. **ルールベース整形**（`app/normalize.py`）— NFKC・空白・㈱表記・住所の丁目番地・電話/郵便番号の統一。決定的に直せるものはAIに投げない
2. **ルール確定の統合**（`app/matching.py`）— メール完全一致などはAIを介さず統合。
   電話番号と生年月日が一致し名前が違う組（改姓など）は、AIに回さず必ず「保留」（AIは別人と言い切りやすく、他の組の判定も揺らすため）
3. **曖昧ペアのみAI判定**（`app/ai_judge.py`）— Claude API（Haiku）で判定。AIの3択（同一・迷う・別）と確率（0.85以上・0.5〜0.85・0.5未満）がそろったときだけ統合や「別」にし、それ以外とAPIが使えないときは「保留」として人間の確認に回す

「AI任せにせず、ルール＋AI判定＋人間の最終確認」という設計自体が営業上の主張。この構造を崩す変更はしない。

## 制約

- **デモの入力上限 500 行・アップロード 512KB・IPごと 30回/日**（コスト暴走防止。緩めない）。AIに送るのは1回 100組・1項目200文字まで（超えた組は「保留」）
- モデルは **claude-haiku-5-5 固定**（デモのコスト最優先。モデルや `EFFORT` を変えると判定の出方が変わるため、変更は要相談。変えたら両サンプルを実APIで繰り返し確認する）
- `ANTHROPIC_API_KEY` 未設定なら**モック判定**で動く（`_mock_judge`）。ローカル開発はキーなしで行い、実APIの確認は明示的に指示されたときだけ
- サンプルデータ（`data/*.csv`）はすべて架空。実在の人名・法人・住所を入れない

## 開発

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload   # http://localhost:8000
python -m pytest tests/ -q      # パイプラインのテスト（APIキー不要・モックで走る）
```

## 依存ライブラリ

- 直接使うものは `requirements.in` に書き、`requirements.txt` は下のコマンドで作る（全依存を `==` で固定。手で編集しない）
- 版を上げるときは `--upgrade` を付けて作り直し、テストを通してから公開する

```bash
uv pip compile requirements.in --universal --python-version 3.12 -o requirements.txt
```

## デプロイ

Vercel（FastAPIフレームワーク自動検出）。ルート直下の `main.py` がエントリポイント。
環境変数 `ANTHROPIC_API_KEY`（IDリンク型キーなら `ANTHROPIC_WORKSPACE_ID` も）は Vercel の Project Settings に設定する。
