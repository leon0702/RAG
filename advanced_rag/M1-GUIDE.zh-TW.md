# M1 操作與程式導讀

## 執行

從儲存庫根目錄執行。已驗證 Windows 的 Python 3.9.13 核心流程。核心 CLI 使用標準函式庫。先用 `ollama list` 確認已有 `qwen3:4b` 和 `qwen3-embedding:0.6b`。CLI 會讀取 `OLLAMA_HOST`，也可用 `--endpoint` 指定服務。未指定時使用 localhost。

```powershell
python -m venv advanced_rag/.venv
$python = 'advanced_rag/.venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
New-Item -ItemType Directory -Force advanced_rag/.runtime | Out-Null
& $python -m advanced_rag.ask advanced_rag/examples/manual.md 'What is the maximum pressure?' --mode baseline
& $python -m advanced_rag.ask advanced_rag/examples/reference.md 'What are the model and maximum pressure of the pump that transfers cooling water?' --agent-initial-k 1
& $python -m advanced_rag.compare --case reference --case missing --output advanced_rag/.runtime/sample.json
& $python -m advanced_rag.ask advanced_rag/examples/manual.md 'Find AX-17 and follow its operating conditions reference.' --max-steps 1
& $python -m unittest discover -s advanced_rag/tests
```

用 `--document` 加入其他 Markdown 或 UTF-8 文字檔。原始 PDF 請先用既有 `python -m advanced_rag.pdf --help` 查詢轉換方式。文字版 PDF 需檢查章節、換頁和表格復原。使用原始掃描或看圖問題時，系統只能讀到圖說。用原有 Nike 10-K 文字檔驗證時，需用 `--embedding-tokens 4096`，預設值會拒絕超過保守長度限制的表格。單個表格維持原子性，過大的表格需先用重複標頭整理成數個表格。

- `--chat-model` 和 `--checker-model` 各自指定已安裝的 Ollama 模型。預設共用模型標籤，分開發出請求並記錄耗用量。
- `--embedding-model`、`--embedding-tokens`、`--document-prompt` 和 `--query-prompt` 控制向量檢索。Qwen3 embedding 預設使用英文 retrieval instruction 加在 query 前，passage 無 instruction。改模型時按模型文件配置語言及模板。Ollama 禁止靜默截斷，解析階段以 UTF-8 bytes 做保守估算。
- `--lexical-only` 可做 BM25 控制組；`--embedding-backend sentence-transformers` 使用已快取且固定 revision 的模型。Sentence Transformers 和 PDF 為獨立環境的選用依賴。
- `--reranker-path` 讀取現有本機 CrossEncoder 目錄。依模型卡選擇適用語言及 token 上限。重排前先計算 query 與 passage 的成對 token 長度。超長時保留融合順序並寫入 trace。
- 每次工具回傳與總工具回傳各有字元上限。Ollama 另有模型 context window、輸出 token 上限與單次請求 timeout。報告同時記錄實際工具字元及 Ollama prompt/output token。為長問題或多語文件保留額外 context 餘裕。
- `--output` 只建立新檔案。使用 `.runtime/` 放 JSON、SQLite 快取、評估環境及執行記錄。送入配置中的 Ollama 主機的資料包含問題、embedding 輸入及工具回傳。

## 架構與閱讀順序

```mermaid
flowchart TD
    D[Markdown 或文字語料] --> P[解析章節、表格和引用]
    P --> R[BM25 與 dense 排名]
    R --> F[RRF 與可選 reranker]
    Q[使用者問題] --> A[Ollama 選擇下一個動作]
    Q --> B[Baseline 固定搜尋一次]
    A --> T[工具驗證與預算]
    T --> F
    T --> S[按來源讀章節]
    F --> E[本輪證據]
    S --> E
    E --> C[獨立證據檢查]
    C --> A
    E --> V[回答與引用存在性檢查]
    F --> B
    B --> V
    A --> V
    V --> X[執行記錄及離線評估]
```

1. `core.py` 的 `parse_markdown` 保存原文和搜尋表示。查看 `Chunk` 的章節、行號、來源與 refs，區分索引資料和可引用的原始資料。
2. `agent.py` 的 `DocumentTools.execute` 先各取候選，再用 reciprocal rank fusion 合併。RRF 以名次融合 BM25 與 cosine，避免直接混加不同分數尺度。工具只能從明確載入的 corpus 選節。
3. `agent.py` 的 `run_agent` 驗證參數、去除重複呼叫並追蹤證據。工具結果或檢查發現缺口後，模型透過 JSON Schema 產生搜尋參數。讀到結果後，模型可補查、改寫查詢或停止。結構化規劃取代了舊版 CLI 的原生 tool-call envelope，工具執行仍由 Python 驗證。格式錯誤時，可在剩餘步數內嘗試一次無工具的結構化輸出。
4. `evidence.py` 的檢查 prompt 有充分性、缺口、矛盾、是否需要讀圖和下一步五項。機器檢查可能誤判。查看 `evidence_checks` 的錯誤與建議，獨立核對原文。
5. `parse_final` 會將 `E1` 之類的短 ID 映射到已實際提供給模型的 chunk。驗證通過代表模型看過該筆證據。完整及部分回答只接受文字或表格引用，圖說可用於說明讀圖限制。每項主張是否受引用支持，需要人工逐項核對。
6. `compare.py` 把 gold 摘錄定位到這次解析的 chunk ID。執行順序交替，分別統計工具數、模型數、證據涵蓋、延遲及人工標註覆蓋率。

## 離線評估

`compare` 預設對同一題與同一份 corpus 執行兩種模式。用 `--cases` 換成同格式的人工標註 JSON。每筆 `gold` 是文件名與唯一摘錄的配對。每份必要證據要有獨立標註。無答案案例的 recall 為空值。Baseline 固定一次搜尋，加一次回答。Agent 預設最多六個推理步、八次工具呼叫，並可額外進行獨立證據檢查。因此這是不同計算配置的系統比較。補查案例另用 `agent_initial_k=1` 保留資訊缺口，baseline 仍用 `k=5`。每筆執行記錄包含實際耗用量。

人工檢查 `reference`、`response`、`citations` 和 `evidence`。用 JSON 填寫 `answer_correct`、`citations_support_claims`、`appropriate_abstention` 與 `notes`。將評語放在案例 ID 及模式下，例如 `{"reference":{"agent":{"answer_correct":true,"citations_support_claims":true}}}`。以下命令只合併人工標註，無推理費用。

```powershell
& $python -m advanced_rag.compare --existing advanced_rag/.runtime/sample.json --review advanced_rag/.runtime/review.json --output advanced_rag/.runtime/reviewed.json
```

`advanced_rag.evaluation` 將單題 answered 執行結果和人工參考匯出為 JSONL。拒答、部分回答和中斷在 compare 報告中評估。Ragas adapter 是選用離線流程，可以加 `--ollama-endpoint` 使用指定 Ollama 的 OpenAI 相容介面。建議使用獨立虛擬環境和固定版本，先用一筆人工已核對的 JSONL 確認每項 metric 都成功，再擴大評估。Ragas 0.4 的 collections API 與 Ollama 設定方式見[官方 0.4 快速入門](https://docs.ragas.io/en/v0.4.0/getstarted/quickstart/)。

以下是已測試的 Windows judge 套件版本。依據驗證結果，`qwen3:4b` 只有部分 Ragas 指標完成，請使用人工比較作為這次交付的評估結果。

```powershell
python -m venv advanced_rag/.runtime/ragas-env
$judge = 'advanced_rag/.runtime/ragas-env/Scripts/python.exe'
& $judge -m pip install --only-binary=greenlet 'ragas==0.4.4' 'openai==2.48.0'
$env:RAGAS_DO_NOT_TRACK = 'true'
& $judge -m advanced_rag.ragas_eval advanced_rag/.runtime/m1-ragas-input.jsonl --judge-model qwen3:4b --ollama-endpoint --output advanced_rag/.runtime/ragas-report.json
```

## 面試題與動手修改

| 面試題 | 回答重點與修改練習 |
| --- | --- |
| 怎麼證明流程是 Agentic？ | 指出由模型產生的工具參數與下一步如何依結果改變。比較找到 2.1 節引用與找不到保固期的 traces。修改搜尋 `k` 後重跑相同案例。 |
| Hybrid 與 reranker 怎麼分工？ | Hybrid 先增加候選召回，reranker 對少量候選做 query–passage 配對打分。用 `--lexical-only` 比較型號和指代兩種案例。 |
| 怎麼區分證據查到、被引用和支持答案？ | Recall 比較檢索結果與 gold。Membership 驗證引用曾送入上下文。語意支持逐項核對主張。試著把引用換成同文件中無關章節，看 membership 仍會成立。 |
| 如何避免模型在文件中被指揮？ | 分離 system 指令與不可信資料。工具 schema、語料白名單及預算在 Python 執行。交付版會在工具輸出隔離符合規則的明顯英文覆寫指令，保留索引原文並在 trace 記錄完整隔離的 chunk。規則仍可能漏掉改寫、跨行或跨語言攻擊，也可能隔離合法內容。 |
| 什麼時候停止？ | 說明步數、工具呼叫、字元、重複和連續無新增證據的限制。把 `--max-steps` 設為 1，檢查 stop_reason 和已讀證據。 |
| 怎麼知道多走幾步值得？ | 比較相同題目的必要證據、主張正確性與計算成本。也可給 baseline 和 Agent 相同工具預算，觀察改變的變因。 |

## Roadmap

- GraphRAG 可由現有來源、章節和關聯產生 graph index。先建立可測的 entity resolution 和引用回溯，再曝露查圖工具。
- VLM 與 ColPali 可共用頁碼、asset 路徑及文字來源。像素解讀與跨模態 evidence 需獨立測試。
- 多 Agent、模型微調與多租戶授權保留在後續版本。加入任何新工具前，先定義輸入、輸出、來源信任及更細的預算。
