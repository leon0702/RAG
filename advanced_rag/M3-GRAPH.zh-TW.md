# M3 具來源追溯的 Graph-based RAG

本實驗以 M2.2 Draft PR #6（`da64c79`）為基底，沿用 NB-H3203 香港來源繁中手冊與現有 Ollama 模型。具名來源、條件、否定與使用限制採小型人工編製的明示關係。程序以 Python、JSON、SQLite 記憶體索引及有界鄰接表實作。

## 哪些問題值得先查關係

- **單一關係**：薄餅預熱用甚麼模式、焗全雞的承油烤盤放第幾層、發酵放麵團之前需做甚麼。每題可回到單一明確上下文。
- **有原文支持的兩段關係**：TC13 薄餅使用鋁箔紙，再到 TC19 查使用時避免碰觸發熱管；TC13 焗全雞用搪瓷烤盤承油，再到 TC5 查烤盤不可單獨加熱油。每段保留原適用條件，兩段相接只安排證據，不創造新的事實邊。
- **一般文字檢索**：容積是 TC21 表格內的單點規格。這份關係資料刻意聚焦料理與操作，容量由全文查找。
- **無法支持或待釐清**：手冊沒有本機 Wi-Fi PIN 資料；「配件」泛稱可能指烤盤、烤網或旋轉烤叉。別名索引保留未解析候選，等使用者確認。手冊支持少量兩段證據，目前沒有足夠樣本評估長鏈關係。

關係先由實作助手回看已在 M1.1/M2 檢查的手冊頁和原文，再固定 JSON 種子及評估題。薄餅第 2 層與托盤承油用途有跨文字段落，建圖驗證要求補續摘錄與主摘錄在同頁同節相鄰。TC21 並排合併欄位、解析不明圖示與亂碼未用於生成可信邊。PDF、圖片與整批 run artifacts 留在本機。source review 為實作助手覆核，無第二位獨立審閱，也未測自動擷取。

## 資料與架構

```mermaid
flowchart LR
    P[版本鎖定的繁中手冊 Markdown] --> T[共用來源 chunks]
    S[14 筆人工編製關係] --> V[原文與頁碼驗證]
    T --> V
    V --> B[SQLite 欄位與多段 JOIN]
    V --> C[鄰接表有限遍歷]
    T --> A[BM25 + dense + RRF]
    Q[使用者問題] --> R[Agent 選擇工具]
    R --> A
    R --> C
    R --> I[選用讀節或已配置的讀圖]
    A --> E[原文來源證據]
    C --> E
    I --> E
    E --> H[證據檢查與原始引用]
```

1. `examples/nb-h3203-relations.json` 保存實體 ID、類型、同義／待釐清名稱、關係 ID、方向、條件、極性、明示性、建構與審查方式。來源固定 PDF SHA-256 `08def0c88a2372fe167196242f530dd616136a107e4cf224c85661fcce9eeb33` 及其擷取 Markdown 哈希。
2. `graph_store.py` 以共用分塊尋找頁號與原樣摘錄，拒絕來源版本、歧義摘錄、缺失摘錄、錯誤實體 ID。載入後每個邊含原 `source`、`chunk_id`、PDF 頁碼、印刷頁碼及原文。關係 ID 固定；重現 chunk ID 請維持相同文件路徑及分塊設定。原樣摘錄驗證負責來源存在，關係語意仍依人工覆核。
3. `RelationStore.query` 解析主體及別名，限制 4 個路徑、每路徑 3 跳與共 5 筆結果。每條是確切長度的有向 predicate 序列，結果包括每個邊及支持 chunks。SQLite 有 subject/predicate 索引，支援相同長度的參數化 JOIN。鄰接表以同樣順序走邊。兩者共用資料、驗證及排序意圖。任何無命中都會明示圖譜覆蓋有限。
4. `ask.py --mode agent_m2 --graph-records` 才啟用 `search_graph`。規劃器可先搜文字或查圖譜，圖譜無答案後可補查。可選的 VLM 仍需另外明確設定。工具 trace 分別保存圖譜路徑、工具錯誤及後續檢查結果。答案引用來源 chunks，`relation_id` 用於路徑追蹤。
5. `compare_graph.py` 只量取證，A 執行自然問題的既有 hybrid；B/C 使用同一人工路由的主體與 predicates。離線 B/C 只接收人工路由，線上 Agent 只接收問題；標準答案和必要來源標記不送入執行流程。這個對照將結構化資料與引擎差異分開，也明確暴露 B/C 使用的路由優勢。

## Retrieval-only 結果

每組 12 題，共 36 筆。在任何路由 prompt 調整前，凍結 6 題開發、6 題保留。兩題是無答案／歧義，證據召回分母為其餘 10 題。必要單位可是一條有多個來源的關係；該條的所有摘錄均取到才算支持。依實作助手用原文 rubric 核對，B/C 的 9 題完整來源均符合所問條件與料理，兩組所有路徑、條件、極性、來源和錯誤逐筆相同。

| 指標 | A 文字 | B SQLite | C 圖譜 |
| --- | ---: | ---: | ---: |
| 全部問題平均必要證據涵蓋 | 75% | 90% | 90% |
| 開發／保留平均涵蓋 | 70%／80% | 80%／100% | 80%／100% |
| 完整必要證據 | 6/10 | 9/10 | 9/10 |
| 兩段證據完整 | 0/3 | 3/3 | 3/3 |
| 四道單一條件或否定題完整 | 4/4 | 4/4 | 4/4 |
| 平均查詢延遲 | 214.31 ms | 0.081 ms | 0.015 ms |
| 平均回傳原文 chars（不含路徑元資料） | 230 | 54 | 54 |

A 使用同一 PDF 的封面模型文字及繁中 TC2–TC21、371 chunks、`qwen3-embedding:0.6b`、BM25＋RRF、k=5、工具文字 3,000 字元、reranker 未啟用。A 的三題兩段來源都只取到一半，薄餅預熱題還混入蛋糕步驟。B/C 的原文較聚焦，來源是手工整理與人工路由。B 的合理 JOIN 已得到相同完整度；此樣本沒有額外圖譜遍歷的證據收益。

A 全文查得到容量，B/C 標作 `outside_curated_scope`。未提供 Wi-Fi PIN 時 B/C 回 `no_graph_result`，配件泛稱則回 `ambiguous_entity` 候選，兩題均未補造關係。A 返回若干一般片段，這是相關性問題；retrieval-only 沒有生成答案。

查詢延遲含 A 的 Ollama embedding 網路與模型時間。B/C 都是單次記憶體查詢，小差距不能推論一般效能。A 準備 0.218 秒，371 個快取命中，冷索引成本未測。關係驗證與鄰接表建立 26.57 ms，共用載入後建 SQLite 索引再加 2.54 ms；人工建構覆核工時未計時。

## 真實 Agent

真實 Ollama 0.40.21，`qwen3:4b`（`359d7dd4bcda`）用於規劃、檢查與回答。未配置 VLM 或 reranker。順序執行，最多 4 步、4 次工具，總工具回傳 12,000 字元、單次 timeout 30 秒、整體 75 秒。開發個案保留每次嘗試；下表不是大型比較，也不把較早或較晚 prompt 的成功率合併宣稱為保留測試。

| 個案 | 實際動作與結果 | 呼叫／秒 |
| --- | --- | ---: |
| 最終薄餅預熱 | 主動呼叫 `search_graph`，主體薄餅、`heating_mode`。取回 `pizza_heat`，通過檢查，正確引用 TC13／PDF 55 回答上下管加熱。 | 1／6.35 |
| 容積 | 使用文字搜尋並改查容積，取得 TC21，正確回答 32 L。 | 2／9.04 |
| Stay On | 圖譜選錯路徑，`no_graph_result`，改查文字後正確引用 TC9 回答手動關閉定時器。 | 2／10.29 |
| 薄餅／箔紙原題 | 文字直接取到 TC19 防碰觸限制，正確回答發熱管。只有一段證據；不足以據此聲稱取回兩段。 | 1／8.10 |
| 明確要求薄餅雙段來源 | 起始選成烤盤，圖譜路徑未命中；文字補查後錯用 TC15 薯條片段，兩次重複請求被攔下。部分回答錯誤。 | 4／25.43 |
| 薄餅預熱早期路由 | 主動查圖譜，但選中配件／限制路徑。剛好同一 TC13 chunk 有預熱描述，回答正確。這筆不計入圖譜路徑選對。 | 1／6.66 |
| Wi-Fi PIN | 文字沒有查到必要事實，重複被攔下，檢查器把文字需求標為未支援而產生驗證錯誤。沒猜 PIN。 | 3／11.57 |

最初規劃偏好文字，調整僅針對開發題：開放圖譜先查，再移除容易被模型照抄的固定路徑示例。評估種子、資料和前述 A/B/C 原始輸出保持不變。未測真實長鏈、影像關係、自動擷取精度或跨文件效果。

## 重現

從儲存庫根目錄執行。使用既有、已鎖定的本機 Markdown 資產和 Ollama 端點。輸出路徑應為新檔。

```powershell
$p = 'advanced_rag/.venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
$manual = 'advanced_rag/.runtime/m11/tc/document.md'
$records = 'advanced_rag/examples/nb-h3203-relations.json'
$cases = 'advanced_rag/examples/nb-h3203-m3-cases.json'
$out = 'advanced_rag/.runtime/m3/repro'
New-Item -ItemType Directory -Force $out | Out-Null
& $p -m advanced_rag.graph_store $manual $records --build "$out/relations.json"
& $p -m advanced_rag.graph_store $manual $records --entity 披薩 --path 'uses_accessory,avoid_contact' --method flat
& $p -m advanced_rag.graph_store $manual $records --entity 披薩 --path 'uses_accessory,avoid_contact' --method graph
& $p -m advanced_rag.compare_graph $manual $records $cases "$out/retrieval.jsonl" --embedding-tokens 4096 --timeout 30
& $p -m advanced_rag.ask $manual '薄餅食譜的預熱使用哪種加熱模式？' --mode agent_m2 --graph-records $records --embedding-tokens 4096 --max-steps 4 --max-tool-calls 4 --timeout 30 --overall-timeout 75 --output "$out/agent.json"
& $p -m unittest discover -s advanced_rag/tests
```

68 項單元／模擬測試通過。新增驗證包括未知實體與 predicate、歧義、否定條件、來源變更或無來源、跳數與結果限制、SQL/圖譜多跳來源對照、Agent 工具參數與重複停止。真實結果和實作助手的判讀如上。
