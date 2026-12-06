# M1.1 操作與程式導讀

從儲存庫根目錄執行。使用 M1 的獨立 Python 環境及已安裝的 `qwen3:4b`、`qwen3-embedding:0.6b`。模型端點沿用 `OLLAMA_HOST` 或 `--endpoint`。案例規格中的答案只交給離線評估；線上收到的是問題與索引證據。

```powershell
python -m venv advanced_rag/.venv
$p = 'advanced_rag/.venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
& $p -m pip install 'PyMuPDF==1.26.5'
$local = 'advanced_rag/.runtime/m11'
New-Item -ItemType Directory -Force $local | Out-Null
& $p -m advanced_rag.manual_tc "$local/oi-nb-h3203.pdf" "$local/tc"
& $p -m advanced_rag.ask "$local/tc/document.md" '發酵的溫度及預熱時間是什麼？' --mode agent_m11 --embedding-tokens 4096
& $p -m advanced_rag.compare_manual "$local/tc/document.md" --split dev --embedding-tokens 4096 --max-steps 4 --max-tool-calls 4 --timeout 25 --output "$local/dev.jsonl"
& $p -m advanced_rag.compare_manual "$local/tc/document.md" --split holdout --embedding-tokens 4096 --max-steps 4 --max-tool-calls 4 --timeout 25 --output "$local/holdout.jsonl"
& $p -m advanced_rag.manual_metrics "$local/dev.jsonl" "$local/holdout.jsonl" --output "$local/metrics.json"
```

先把指定版本的原廠 PDF 放到 `.runtime/m11`。下載網址、SHA-256 與處理限制見[解析品質報告](M11-PDF.zh-TW.md)。抽取與評估指令預期使用新輸出路徑，避免混入舊資料。重跑時指定新路徑。原始 PDF 與結果保留在 Git 忽略目錄。

## 架構

```mermaid
flowchart TD
  Q[問題] --> C[依問題建立必要資訊清單]
  C --> P[模型選擇下一個工具或停止]
  P --> T[共同檢索或讀節工具]
  T --> V[證據檢查與獨立摘錄驗證]
  V -->|有缺口且仍可補查| P
  V -->|充分或已達停止條件| A[回答或澄清]
  A --> G[檢查逐項引用與完成狀態]
  G --> L[回答狀態、證據清單和執行紀錄]
```

1. `manual_tc.py` 用附件雜湊鎖定來源，抽取繁中頁面、畫面定位及規格欄位。頁碼和章節保留在 chunk 的來源節路徑。
2. `ask.py` 提供 `baseline`、`agent` 與 `agent_m11`。三者走共同文件分塊、BM25、embedding/RRF 及可選 reranker。舊 `agent` 使用 M1 的規劃與證據判斷。
3. `reliability.py` 先從問題生成需求清單。每批新證據更新清單，狀態分成支持、缺失、矛盾、歧義及未支援。已存在的需求被漏列時，保留為缺失。程式驗證已交付的 ID 與原文摘錄，檢查器仍須判斷摘錄是否回答該需求。
4. 模型在每輪讀到結果、錯誤及最新清單後，選擇改寫查詢、讀已知節或停止。程式限制步數、呼叫、上下文與重複，記錄動作是否得到新證據或讓缺口標記轉為支持。工具的 timeout 是每次呼叫。規劃、查證及作答獨立記錄。多輪依賴關係可從 JSONL 還原。
5. `compare_manual.py` 在已固定的開發集與保留集輪替執行順序。gold 用印刷頁碼和短文字錨點找出證據 chunk。 `manual_metrics.py` 記錄完整／部分答對、引用支持、過早回答及適當停止的人工判讀，再統計全部嘗試。未判讀用空值。人工判讀在 JSON 中以案例 ID、mode 和欄位名稱組織，與輸入案例分開。

## 人工評分規則

- 完整答對需要涵蓋所有必要資訊，並維持型號、條件、單位和附註。部分答對指至少提供一項正確必要資訊，且沒有用錯值補齊。
- 引用支持逐項核對實際回答的主張，並確認摘錄適用於問題的料理或條件。無引用的案例在這項指標記空值。
- 全答狀態仍缺必要資訊，或在應拒答／澄清時直接選定答案，計為過早回答。
- 適當停止只評估真實無答案、圖像需求或歧義案例。應確認原因與要求的處置一致。
- 每題的錨點涵蓋率衡量可取得的預期段落，不把同一段的多個錨點當成相互獨立的來源。工具補查有效性另看證據增量、清單狀態變更與回答正確性。

## 面試題與修改練習

- **證據充足與語意正確有何區別？** 修改附在某個需求的 ID 或原文摘錄，對照程式攔截的條件。語意錯配仍須核對適用料理、型號、條件和附註。
- **補查是否有效？** 找一筆 `trace.resolved` 非空和一筆 `no_supported_gain`，比較工具輸出、證據清單和最後答案。檢查器改變判斷時，缺口轉移只代表系統的觀測。
- **為什麼需要保留原 M1？** 三路共用 corpus 與主要模型，保留原 agent 對照決策改動。比较 prompt、工具數、上下文耗用和延遲。回答完整度由同一份人工參考判讀。
- **何時應停止？** 以 `--max-steps 1` 試跑需要複數證據的問題。比對預算原因與回答狀態，查看支持部分是否仍能安全交付。

離線 Ragas 沿用 M1 選項，此輪不把它用於線上決策。CrossEncoder 為獨立選配。圖片留作人工核對。
