# RAG 整合架構與實作狀態

本文件記錄文件 RAG、Agentic RAG、GraphRAG、多模態與評估的整合方向。
不是所有方塊都已實作；目前完成的是可選文字 Agent 與固定檢索 baseline。
原始兩份 notebook、根目錄 README、資料與依賴檔皆不修改。

## 共同資料底座

離線：來源文件 → 解析／品質檢查 → 結構化區塊與關聯 → 各種索引。
線上：問題 → Agent 選工具 → 證據 → 必要時補查 → 有引用的答案／澄清／無法回答。
評估：固定問題與標註證據，比較固定流程及 Agent，不用單一分數取代錯誤分析。

```mermaid
flowchart TD
    D["來源文件與版本"] --> P["解析：文字、表格、原頁"]
    P --> T["文字索引與章節關聯"]
    P --> G["實體關係索引：規劃"]
    P --> V["圖片定位與視覺索引：規劃"]
    Q["使用者問題"] --> A["Agent：工具選擇與停止"]
    T --> A
    G --> A
    V --> A
    A --> E["證據與引用"]
    E --> A
    E --> F["回答、澄清或資料不足"]
```

## 已實作與未實作

| 元件 | 狀態 | 實際限制 |
|---|---|---|
| 原 notebook BM25＋FAISS＋BGE reranker | 原有 | 保留原程式；不是新 Agent 的預設執行流程 |
| Markdown 章節背景與來源行號 | 已實作 | 檢索文字加背景，不是 LLM 生成的 contextual retrieval |
| 表格／圖片 | 部分 | 表格保持完整，過長時拒絕 embedding；圖片僅保留，不理解 |
| PDF 抽取 | 基礎已實作 | 頁面 PNG、表格與 manifest；未 OCR、跨頁合表或恢復語意章節 |
| 批次 embedding／SQLite cache | 已實作 | 真實模型／GPU 未實測；資料仍放 RAM，不是 out-of-core |
| `search_documents` | 已實作 | 預設 BM25；指定 embedding 模型可用 cosine＋RRF，未接新 reranker |
| `read_section` | 已實作 | 精確章節或無歧義數字章節；來源限於提供的 corpus |
| Agent Tool Calling loop | 已實作，模型待驗證 | 原生 Ollama API；未使用 LangGraph、MCP 或多 Agent |
| 固定檢索 baseline | 已實作 | 一次搜尋＋同一回答模型；不是原 notebook 的等價複製 |
| RAGAS export／四項評分 adapter | 已實作，實際套件／judge 待驗證 | optional；不自動執行外部評分 |
| `search_graph`／GraphRAG | 規劃 | 未建立知識圖譜，不向模型宣告此工具 |
| `inspect_image`／VLM | 規劃 | 不把圖片路徑或圖說當成視覺證據 |
| ColPali 類頁面檢索 | 規劃 | 依圖說召回是否不足再決定 |
| 權限／文件版本生命週期 | 規劃 | 單一使用者本機原型，不具企業多租戶能力 |

## Chunking / embedding 的設計決策

1. 文字保留章節；chunk 有搜尋用 `index_text` 與原始 `text`。
2. 小 chunk 用於搜尋，Agent 再讀章節。表格過長時需後續做重複表頭的列群切分。
3. 現有 chunk ID 包含來源、位置與內容；同一路徑文件變更會改變對應 chunk ID。
   這不是完整文件版本管理。未來應另設 document_id、版本、page/region、parent_id、image_ids。
4. 圖片路徑／圖說只是定位資訊。圖說沒涵蓋內容時，需影像檢索才能提高圖像召回。
5. Token 預算包含背景與 embedding prompt；切換模型／revision／文件 prompt 需重建索引。
6. 批次與快取改善計算流程，不保證品質。比較不同模型時固定解析、問題集與評分方式。
7. 檔案路徑目前也在 index_text；後續比較可改用語意文件標題並把路徑留在 metadata。

## Agent 執行與責任界線

模型看到兩個工具的 schema，自行決定呼叫順序、是否改查詢、是否讀章節及何時停止。
`run_agent` 不以關鍵字強制指定工具，因此後續動作能依前次結果改變。

Final schema：`status`、`answer`、`citations`。成功回答至少引用一個已讀的文字／表格 chunk。
圖片 chunk 目前不允許作為成功回答的引用。驗證只確認 citation ID 是已讀證據，**不代表
每句答案都被支持**；語意支持與正確性仍要人工或 RAGAS 檢查。

限制：最多模型步數、工具呼叫數、單次與累積工具內容字元數、重複呼叫阻擋、HTTP timeout。
字元預算不是精確 context token 預算；未設定總 wall-clock/cost 上限。沒有 checkpoint 或跨輪
對話記憶。超限回傳 `budget_exhausted`，模型／協定錯誤回傳 `execution_error`，不能當成功。

文件當作不可信資料處理，工具不開啟模型提供的任意檔案。不宣稱 prompt injection 已解決。
圖表問題若無法由文字支持，模型應回報 `unsupported`／資料不足；目前僅靠提示與引用類型
限制，仍可能錯誤聲稱看懂圖片，必須用測試檢查。

## GraphRAG 擴充契約（尚未啟用）

`search_graph(query, document_scope)` 應回傳：實體、關係路徑、適用條件、版本、原文 evidence IDs。
先定義 schema，例如 Equipment → uses → Part、Fault → affects → Equipment。
需要別名合併、錯誤關係檢查、關係更新／刪除、可追溯原文。若已有權威 BOM/SQL 關聯，優先
使用它，不必全部讓 LLM 抽取。Microsoft community summaries/global search 是另一個需獨立
驗證的範圍；簡單的章節連結不是完整 GraphRAG。

## 多模態擴充契約（尚未啟用）

`inspect_image(image_id, question)`：圖片 ID 只能來自受控 manifest；後端定位原圖並呼叫 VLM。
回傳原頁／區域、可辨識標示、觀察與不確定性。保留與 chunk 的雙向關聯。
先做文字找圖＋讀原圖；若定位召回差，再比較圖片描述索引與直接頁面影像檢索。
評估數值、單位、箭頭、圖例、表格合併儲存格及圖文矛盾。VLM 的觀察不是自動可信的真值。

## 評估方案

- 人工標註問題、題型、reference、必要證據與可回答性；開發／保留測試分開。
- 題型：局部事實、型號、指代、跨章節、多證據、表格、圖像、矛盾、無答案、注入內容。
- ID Recall@K/MRR 適合單次排名；Agent 最終證據集合另報 coverage、工具成功、延遲與成本。
- RAGAS：ContextPrecision、ContextRecall、Faithfulness、FactualCorrectness。
- Agent 累積證據是多次結果，順序不是單次搜尋排名；ContextPrecision 分數要連同
  context scope 說明，不直接與單次 top-k 指標混用。
- 回答正確／faithful／切題是不同概念；拒答用可回答性標註另外評估，不能排除後當完整成功率。
- 對照分別開關：結構／背景、上下文擴展、reranker、Agent、VLM、graph。不能一次全加再歸因。
- 非模擬環境尚未產生品質、GPU throughput、judge 成本或 p95 數據。

## 下一階段

1. 在使用者本機 Ollama 上跑文字 baseline／Agent，記錄模型版本與真實失敗。
2. 加可選 cross-encoder reranker，對比原 notebook 與新增入口。
3. 用真實文件建立約 30 題起始評估集，校準 judge。
4. 加圖片 ID／chunk 關聯及 VLM，測試圖表問題。
5. 加圖譜建置與 search_graph，測試關係問題；有收益才擴大。
6. 補文件更新、權限、矛盾／過期證據、長上下文、conversation state 與 tracing。
