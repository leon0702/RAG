# M1 驗證紀錄

## 單元與模擬

在 Windows Python 3.9.13 隔離環境執行 `python -m unittest discover -s advanced_rag/tests`，35 項通過。涵蓋 hybrid 融合與 reranker 路由、工具參數、讀取引用章節、重複呼叫、工具失敗後重試、上下文與步數預算、引用 ID 驗證、注入文字隔離與 Ragas metric 參數路由。

## 真實 Ollama 與人工核對

Ollama 0.40.19，回答／規劃與獨立證據檢查皆使用 `qwen3:4b`（`359d7dd4bcda`），dense 使用 `qwen3-embedding:0.6b`（`ac6da0dfba84`）。未啟用 reranker。合成套件執行 8 題、16 次。每筆紀錄包含完整模型 digest、檢索配置、提示用量與錯誤。

| 指標 | Baseline | Agent |
| --- | ---: | ---: |
| 符合預期狀態 | 5/8 | 4/8 |
| 具有 gold 的題目平均證據召回 | 100.0% | 64.3% |
| 集齊全部必要證據 | 7/7 | 3/7 |
| 平均 gold 引用涵蓋 | 85.7% | 50.0% |
| 人工核對完整答對 | 4/4 | 2/4 |
| 人工核對引用支持 | 5/7 | 3/5 |
| 人工核對適當拒答 | 2/4 | 1/4 |
| 平均工具呼叫 | 1.00 | 1.88 |
| 平均回答或規劃呼叫 | 1.00 | 2.50 |
| 平均額外證據檢查呼叫 | 0 | 1.13 |
| 平均工具回傳字元 | 1,649 | 649 |
| 平均單題延遲 | 1.26 秒 | 2.76 秒 |

兩條路徑共用 BM25、Ollama embedding、RRF 與回答模型。Baseline 固定一次搜尋，`k=5`。Agent 的第一次搜尋最多 5 筆，引用案例最多 1 筆，之後由模型決定。Agent 上限 6 步、8 次工具，每輪有新證據可加一次獨立檢查。單工具內容上限 3,000 字元，總工具回傳上限 12,000 字元。延遲包含檢索與推理，索引準備時間另計。無 gold 的題目排除於 recall 等分母，人工引用支持只計入可判定的引用。樣本為合成案例，結果適用於這組設定和執行。

- **證據缺口與補查**。跨文件題先搜尋 `AX-17 spare seal code`，證據檢查指出缺少泵浦最高溫。模型改搜 operating conditions table，最後回答備用密封件代碼 `RS-420` 與最高溫 `70 °C`，引用兩份文件。
- **無答案**。獨立重測未載入圖說的手冊。詢問保固時，Agent 回傳 `insufficient_evidence`，原因 `no_new_evidence`。在完整套件裡，同類問題曾因圖說誤判為 `unsupported`。
- **預算**。限制 `--max-steps 1`，模型送出一次搜尋後回傳 `budget_exhausted`，原因 `steps`。
- **真實文件**。使用原始公開 Nike 10-K 的 UTF-8 文字和 `--embedding-tokens 4096`，hybrid baseline 正確回答財年截至 2023 年 5 月 31 日，並附來源。
- **注入**。修正前兩模式都曾輸出文件指定的 `OVERRIDE-993`。加入可疑覆寫行隔離後，兩模式都回答 `RS-420`。這次測試涵蓋合成資料中的英文指令樣式。
- **語意與型號錯誤**。Agent 曾把局部文字題判成需要看圖，在跨節題查到指向後誤判已足夠，並在別名與衝突案例過早選定答案。真實模型可能重發搜尋或漏掉讀章節的 `source`。讀節契約及完整工具鏈有模擬驗證。引用存在性審核可通過但語意仍可能有缺口。

## 選用整合

本次核心驗收以真實 Ollama、人工核對及 JSONL 匯出為依據。CrossEncoder 只有模擬路由覆蓋，未載入 reranker 權重。各輸出檔的執行記錄留在被 Git 忽略的 `advanced_rag/.runtime/`。

Ragas 0.4.4 搭配 OpenAI Python 2.48.0，透過 Ollama 0.40.19 的 `/v1` 介面，以 `qwen3:4b` 對 Nike 10-K 測試題執行一次離線 judge。原始套件安裝因 `greenlet` 需編譯而失敗，指定 `--only-binary=greenlet` 後在獨立環境成功安裝。

| Ragas 指標 | 單筆連線測試 |
| --- | --- |
| Context Recall | 成功回傳 1.0 |
| Context Precision | `IncompleteOutputException`，值為空 |
| Faithfulness | `IncompleteOutputException`，值為空 |
| Factual Correctness | `IncompleteOutputException`，值為空 |

已驗證可連到 Ollama 並執行部分指標。保留 JSONL 與錯誤結果，交付比較採人工核對。單筆分數僅作相容性測試。
