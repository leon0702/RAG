# M2.1 讀圖診斷與重現

本輪只使用已安裝的 `qwen2.5vl:3b`（`fb90415cde1e`）及 `qwen3:4b`。Ollama 本輪回報 0.40.21，先前 M2 紀錄是 0.40.19。本輪內固定服務版本和模型，對照採同輪結果。原 PDF SHA-256 由擷取器驗證，原 M2 結果未覆寫。

## 真實直接讀圖

逐一人工核對三個裁切目標。完整頁保有同樣資訊，三個裁切都是從原 PDF 以人工框選重新渲染，沒有加註答案、另畫箭頭或對原 PNG 插值。裁切不評估 Agent 的自動定位。文字參考值只寫入離線規格與紀錄，請求只含 prompt、問題與 PNG。

| 題目 | 現有頁 1.4×，JSON | 原 PDF 高解析頁 3×，JSON | 原 PDF 裁切 5×，JSON | 同張裁切，自由文字 | 同張現有頁，自由文字補查 |
| --- | --- | --- | --- | --- | --- |
| TC12 四顆大旋鈕 | 不清晰，附答 2 | 不清晰，附答 3 | 不清晰 | 錯，3 | 未執行 |
| TC8 散熱孔放大圖相對玻璃門 | 不清晰，重述問題 | 不清晰，重述問題 | 不清晰，附答右 | 對，右 | 對，右 |
| TC12 插入插頭的黑箭頭 | 不清晰，附答左 | 不清晰，附答左 | 不清晰，附答左且另提右 | 對，左 | 對，左 |

- 第一階段共 9 次，固定問題、prompt、schema、seed 42、temperature 0、4,096 context、512 輸出 tokens 及 60 秒 timeout。圖片變因合併了渲染尺度、範圍、上下文及傳輸尺寸，裁切效果不能單獨歸因為畫素增加。高解析全頁為 1,208 × 1,769，診斷上限明確調為 3,000,000 pixels，檔案上限 4,000,000 bytes。傳輸依輸入雜湊驗證，未縮圖。原始頁為 564 × 826；裁切依題為 423 × 1,145、1,210 × 691、444 × 269。
- 第二階段同一張裁切只移除 Ollama `format`，prompt 及 token 預算維持一致。9 筆 JSON 都可解析，且都自報 `unclear`。相對位置與箭頭呈現**輸出協定下的不同結果**，不是 JSON 語法解析錯誤。旋鈕數在自由文字仍錯，屬視覺理解失誤。模型自報不清晰不構成圖片品質不足的證據。
- 12 次主矩陣加 2 次現有完整頁補查都完成。未觀察到 HTTP 傳輸、圖片解碼、JSON 格式、timeout 或 token 截斷錯誤，因此未觸發只更改 token 上限的追加對照。診斷工具仍分開驗證及保存這些失敗分支、`done_reason` 和原始回應。
- 主矩陣平均 2.03 秒，18,552 輸入／376 輸出 tokens。兩次完整頁補查平均 0.64 秒，2,255／14 tokens。循序執行可能有快取與冷啟差異。37 筆資源採樣中 GPU 峰值為 7,834 MiB，取得的 Ollama 模型駐留樣本未顯示 CPU offload。這些數字屬直接讀圖診斷。

## 給定完整證據的文字元件測試

兩道規格題都提供同一張 TC21 規格表，無檢索。直接與門控回答使用同一 `qwen3:4b`。原 prompt 與小修後各執行四次，結果一致。

| 題目 | 直接回答 | 需求與檢查後 |
| --- | --- | --- |
| 容積 | 正確，32 L | 正確，逐項摘錄 `32 L` |
| 定時器時間及連續模式 | 誤報證據不足 | 正確摘錄 `120 分鐘/ Stay On` 支持時間，卻誤判另一個需求為不支援，門控停止 |

定時器列已在提供證據內，直接回答與檢查器都漏判內容，JSON 解析成功。門控拒絕使用缺少有效摘錄的結果。這是正確證據下的模型判斷問題，與 M2 端到端未取回規格列分開。最小 prompt 調整提醒先核對原文與混合語言欄值，測試中未改善該題。紀錄保存兩版 prompt、原始回覆和摘錄狀態。

## 接回三題 Agent

真實直接讀圖通過後，才以原完整頁資產及實驗性 `--vision-format free` 執行三題。沒有打開全套配對。新的讀圖分支只在有可用頁面時提供候選 ID，schema 限制 `image_id`、`question`，無效工具回覆包含缺少／額外欄位及已發現候選。三題各送出一次合法讀圖請求。原 schema 模式仍是預設；自由文字保守處理明示不確定、空值與截斷，實測顯示仍可能猜測。

| 題目 | 觀察及最後結果 | 秒 |
| --- | --- | ---: |
| TC12 箭頭 | 搜尋定位正確，成功取得「左邊」。新版證據檢查未驗證支持，警示 `evidence_review_incomplete`。無最終引用回答。 | 14.20 |
| TC21 純文字容積 | 答對 32 L 並引用視覺觀察，但是檢索只回傳頁面標記，發生一次不必要讀圖。 | 11.08 |
| TC8 模糊插腳 | 讀取正確頁面，仍猜「右」，Agent 將其引用為部分回答。無法從這個頁面可靠核對方向，屬停止失敗。 | 14.80 |

未達成完整的視覺引用回答驗收。下一個最小實驗可固定已成功取得的箭頭觀察，只測量檢查器的證據別名、逐字摘錄與接受率。文字誤用圖片則可用相同語料獨立測試頁面標記與原文字表格的排名；先量測這兩類缺口再擴大配對。

## 重現指令

從儲存庫根目錄執行。下列路徑沿用本機 Git 忽略的 M1.1 渲染資料。每次需使用新的輸出名稱。所有真實請求須循序執行。

```powershell
$p = 'advanced_rag/.venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
$base = 'advanced_rag/.runtime/m11'
$run = 'advanced_rag/.runtime/m21/reproduction'
New-Item -ItemType Directory -Force $run | Out-Null

& $p -m advanced_rag.diagnose_vision prepare "$base/oi-nb-h3203.pdf" "$base/tc" "$run/images"
& $p -m advanced_rag.diagnose_vision run "$run/images/inputs.json" "$run/direct.jsonl"
& $p -m advanced_rag.diagnose_vision run "$run/images/inputs.json" "$run/full-free.jsonl" --full-free-controls
& $p -m advanced_rag.diagnose_checker "$base/tc/document.md" "$run/checker.jsonl" --timeout 30
& $p -m advanced_rag.ask "$base/tc/document.md" 'TC12 插入電源插頭的圖中，粗黑箭頭指向頁面的左邊還是右邊？' --mode agent_m2 --page-manifest "$base/tc/assets.json" --vision-model qwen2.5vl:3b --vision-format free --embedding-tokens 4096 --max-steps 4 --max-tool-calls 4 --timeout 30 --overall-timeout 75 --output "$run/arrow.json"
& $p -m unittest discover -s advanced_rag/tests
```

57 項單元／模擬測試通過，包含 manifest 候選 ID、工具欄位契約、有界錯誤修正、自由文字不清晰、截斷與 JSON 格式分類。測試不作為真實模型能力的證據。
