# M4 統一 CLI 與五分鐘展示

## 問手冊

在儲存庫根目錄，沿用既有 Python 環境與 Ollama 端點。NB-H3203 profile 指向 `advanced_rag/.runtime/m11/tc/` 的已抽取繁中手冊與頁面 manifest。若是全新的 checkout，使用[PDF 解析報告](M11-PDF.zh-TW.md)所列雜湊匹配的原廠 PDF，依序執行 `advanced_rag.manual_tc` 和 `advanced_rag.page_assets` 建立該目錄。圖譜種子隨 repo 提供。

```powershell
$p = 'advanced_rag/.venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
& $p -m advanced_rag.ask --profile nb-h3203 '規格表標示的容積是多少？' --mode baseline
& $p -m advanced_rag.ask --profile nb-h3203 'TC12 插入插頭圖的粗黑箭頭指向哪邊？'
```

有 profile 時預設完整 Agent，即 `--mode full`，開放文字、讀節、圖譜及已配置影像工具。使用者只輸入自然語言問題。若端點沒有視覺模型或缺少圖譜，CLI 會回報具體的前置錯誤；需要降級時用 `--no-vision` 或 `--no-graph`，摘要中的能力欄會反映停用狀態。Standalone baseline 只需文字模型與嵌入。既有 `ask INPUT QUESTION --mode agent_m2` 等入口保持可用。

摘要列出回答、引用或取回樣本、印刷／PDF 頁碼、工具結果、需求狀態、停止原因與時間。沒有引用時顯示的取回樣本是診斷資訊。完整 trace 預設以唯一檔名保存在 `advanced_rag/.runtime/m4/`，也可指定 `--trace 新檔名.json`。用 `--format json` 取得原始結果。早期重複呼叫與最終結果分開呈現，成功回答的 trace 仍可能包含工具未命中。

## 重現比較

```powershell
& $p -m advanced_rag.ask --profile nb-h3203 --evaluate advanced_rag/examples/nb-h3203-m4-cases.json --only-case capacity --only-case arrow --trace advanced_rag/.runtime/m4/repro-smoke.jsonl
& $p -m advanced_rag.ask --profile nb-h3203 --evaluate advanced_rag/examples/nb-h3203-m4-cases.json --trace advanced_rag/.runtime/m4/repro-paired.jsonl
& $p -m unittest discover -s advanced_rag/tests
```

評估按題輪替兩組先後，逐次完成推論。每筆只送出問題與模式至既有 `Runtime.run`；案例事實、頁碼、可接受答案與評分 rubric 留在離線列。資料集為歷史開發題的再利用。真正的 timeout 或無效輸出保留整筆。每筆 trace 有文件雜湊、模型 digest、模式能力與預算；GPU 常駐和冷啟可能影響不同重跑的實際延遲。

## 五分鐘展示

| 時間 | 操作 | 性質與重點 |
| --- | --- | --- |
| 0:00–0:45 | 執行上方 baseline 容積命令 | **即時**。展示自然語言、TC21、32 L 與 trace 路徑。 |
| 0:45–2:00 | 執行上方完整 Agent 箭頭命令 | **即時**。看是否自行搜尋、定位與讀圖；若這次停住，切到 **歷史** M4 smoke 的箭頭記錄，該筆已取得視覺引用。 |
| 2:00–3:15 | 開啟 `advanced_rag/.runtime/m3/agent-smoke-stay.json` | **歷史 M3**。圖譜路徑未命中後轉查文字，從 TC9 取回 Stay On 的手動停止說明。 |
| 3:15–4:15 | 開啟 `advanced_rag/.runtime/m4/paired.jsonl` 中定時器或模糊插腳的兩組紀錄 | **歷史 M4**。依 trace 區分來源、找錯片段、沒有視覺支持、檢查器拒絕與模型輸出。 |
| 4:15–5:00 | 查看 [M4 驗證報告](M4-VERIFICATION.zh-TW.md) | **歷史 M4**。分開看文字可回答題、像素題和應停止題，說明額外工具與延遲。 |

程式閱讀順序為 `ask.py` 的 profile 入口與 `Runtime.run`、`session_cli.py` 的摘要與循序評估、`reliability.py` 的證據清單，以及 `vision.py`／`graph_store.py` 的來源受限工具。M4 對工具選擇、語意分類與引用門檻維持既有行為。
