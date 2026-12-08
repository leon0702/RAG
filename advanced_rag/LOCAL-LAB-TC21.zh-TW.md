# TC21 規格表抽取與索引對照

基底為 PR #15（`46e909ed17f8640ffcf2b5df5db38642cc8e9ad3`）。使用既有 NB-H3203 繁中原始 PDF，SHA-256 `08def0c88a2372fe167196242f530dd616136a107e4cf224c85661fcce9eeb33`，並以 Poppler 渲染 PDF 第 63 頁核對版面。

## 抽取修正

原頁 TC21 左側為產品規格，右側是跨三個水平列的「功能切換（約）」功率區。PyMuPDF 原抽取把右側的「下管 750 W」附在左側「定時器」的同一橫列。修正版依欄位位置拆成兩張 Markdown 表，並用原始儲存格縱向範圍補回「自動溫度調節器」「尺寸（約）」等合併欄位。左表保留「項目／尺寸項目／設定或數值／適用條件」，右表保留「功能切換（約）／功率」。爐心溫度的跨行文字「溫度」接回原字，完整保留上下管同時加熱且同溫的條件，以及 70–230 ºC、誤差 ±30 ºC。定時器保留表列的 120 分鐘／Stay On。

`manual_tc.py --split-tc21` 產生可選的修正版資料。原有 PDF、圖像與學習版索引可沿用。實測舊抽取 Markdown SHA 重建一致、修正版 TC21 頁面 PNG 與原 manifest 中的頁圖位元組一致、表格之前全文一致。修正版 Markdown SHA 為 `af8e8656000e22169890ea2fa6e4aebd56370345491bb2b1f44cdc6e04466192`。另存修正資料是為了保留 PR #15 與既有圖譜所釘選的來源雜湊。

- **整表模式**：修正後的兩張邏輯表，各自作為整塊索引。
- **逐列模式**：只對 TC21 的兩張修正版表建立逐列 chunk。每列帶同表欄頭、單位和適用條件，保留來源、章節、列行號及原頁 manifest。其他分塊方式沿用 PR #15。引用皆可回到 TC21／PDF 63。

## 三題實測

舊整表、修正後整表、修正後逐列共 9 次實際 Ollama 搜尋與回答。模型、Hybrid／RRF、每路和融合池 40、最終 top 5、正文 3000 字元、序列化估算 6500、標題提升與原回答 prompt 固定，BGE 和相鄰擴展關閉。為避免隔離工作目錄的絕對路徑改變 BM25 或向量，實驗三組共用原版的 `index_text` 來源前綴，實際引用仍保存各版本文件路徑。判讀由實作助手回到原頁核對。

| 測試題 | 舊整表 | 修正後整表 | 修正後逐列 |
| --- | --- | --- | --- |
| 容積 | 規格表第 1，32 L 正確 | 規格表第 1，32 L 正確 | 容積列第 1，32 L 正確 |
| 定時器 | 規格表第 5，120 分鐘／Stay On 正確 | 規格表第 16，未送入；TC9 只支持 Stay On，回答欠缺 120 分鐘 | 定時器列第 1，120 分鐘／Stay On 正確 |
| 爐心溫度 | 規格表第 1，數值、誤差與條件齊全 | 規格表第 1，數值、誤差與條件齊全 | 爐心溫度列第 1，數值、誤差與條件齊全 |

必要證據及嚴格回答分別為 **3/3、2/3、3/3**。修正後整表的定時器紀錄雖是 `answered`，因缺 120 分鐘仍判漏答。逐列三題均引用 TC21／PDF 63。每組平均入選正文約 694／499／423 字元，皆無預算略過。單次均值檢索約 129／72／84 毫秒，含暖機差異，樣本小。逐列把目標排在第 1，模型仍可能收到其他規格列；此輪結果只涵蓋 TC21 三道開發題。

## 重現

在 repository 根目錄使用既有虛擬環境與 Ollama，為每次執行指定新的產物路徑。

```powershell
$p = 'advanced_rag/.venv/Scripts/python.exe'
$work = 'advanced_rag/.runtime/tc21-repro'
& $p -m advanced_rag.manual_tc "$env:USERPROFILE/Downloads/oi-nb-h3203.pdf" $work --split-tc21
& $p -m advanced_rag.page_assets $work
& $p -m advanced_rag.compare_tc21 "$work/assets.json" "$work/comparison.jsonl"
& $p -m advanced_rag.non_agent answer '規格表的定時器有多久及哪個連續模式？' --layout structured --tc21-rows --page-manifest "$work/assets.json"
```

對照輸出保存候選、實際證據、採用摘錄、來源頁與延遲。另用 CLI 驗證逐列模式能取到定時器原文；完整相容性回歸共 88 項通過。
## 非 Agent 前端操作

在 repository 根目錄準備修正版，再啟動前端。首次建立資料時，`$work` 應是新目錄。已有修正版時可沿用，或在啟動前設定 `RAG_TC21_MANIFEST` 指向它的 `assets.json`。

```powershell
$p = 'advanced_rag/.venv/Scripts/python.exe'
$work = 'advanced_rag/.runtime/tc21-corrected'
if (-not (Test-Path "$work/assets.json")) {
    & $p -m advanced_rag.manual_tc "$env:USERPROFILE/Downloads/oi-nb-h3203.pdf" $work --split-tc21
    & $p -m advanced_rag.page_assets $work
}
& $p -m advanced_rag.launch_lab --port 8510
```

開啟 [TC21 本機實驗室](http://127.0.0.1:8510)，保持「結構分塊」，從側欄的「TC21 索引」切換「修正後逐列」及「修正後整表」。修正版準備好時預設逐列，另可選 PR #15 原始整表。沒有修正版時，畫面會提示準備步驟。兩種修正模式共用同一份 manifest 和搜尋用來源前綴。側欄設定也適用方法比較和文件分塊；關係查詢及原本學習版來源仍使用釘選的原始資料。

逐題按「只搜尋」，查看「回答輸入」，再按「根據這批證據回答」。切換後舊結果失效。搜尋與回答 JSON 都有 `tc21_index`，並保留頁碼、chunk 與列行號。PR #15 的每路 40、top 5、短標題提升和上下文預算沿用；BGE 及相鄰擴展預設關閉。

### Chrome 重測

實際用 Chrome 順序執行兩組各三題，逐筆確認搜尋和回答的證據完全一致。切換時舊回答按鈕停用，沒有新生成 trace。各組均未因預算略過片段。

| 問題 | 修正後逐列 | 修正後整表 |
| --- | --- | --- |
| 定時器 | 第 1，引用 TC21 的 120 分鐘／Stay On | TC21 第 16，未送入；引用 TC9 的 Stay On，缺 120 分鐘 |
| 容積 | 第 1，引用 TC21 的 32 L | 第 1，引用 TC21 的 32 L |
| 爐心溫度 | 第 1，引用 TC21 的範圍、誤差與同溫條件 | 第 1，引用 TC21 的範圍、誤差與同溫條件 |

瀏覽器完整通過逐列 3/3、整表 2/3。整表定時器雖有摘錄，仍判漏答。六組搜尋與回答以本機 `advanced_rag/.runtime/lab/tc21-ui/browser-index.json` 追溯。89 項回歸通過。
