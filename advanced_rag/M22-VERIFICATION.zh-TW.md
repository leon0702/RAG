# M2.2 視覺證據與引用驗證

以仍開啟的 M2.1 Draft PR #5（`058b8d7`）為基底。本輪沿用 Ollama 0.40.21、`qwen3:4b`（`359d7dd4bcda`）、`qwen2.5vl:3b`（`fb90415cde1e`）及 `qwen3-embedding:0.6b`。未下載模型。結果由實作助手依已人工核對的手冊影像與 TC21 規格表判讀，沒有第二位評審。重播、單變因對照與端到端分開計算。

## 1. 固定證據重播

直接載入 M2.1 `agent-arrow.json`，以 trace 還原相同原始問題、R1、E1 文字、E2 視覺觀察、來源與證據版本 2。兩輪各有 2 次真實檢查器推理，以及 3 個合成驗證器輸入，無搜尋、VLM 或答案生成。原始模型回覆、程式結果與每個反例的來源有保存在重播紀錄。

| 固定輸入 | 原有驗證 | 修正後 | 原因 |
| --- | --- | --- | --- |
| 正確的「粗黑箭頭指向頁面的左邊。」 | 拒絕 | 接受 E2 | JSON 結構有效、兩個 alias 都存在。模型給 E1、E2 和一段只在 E2 存在的原文，舊契約因數量不符拒絕。 |
| 不相關但格式有效的旋鈕觀察 | 拒絕 | 拒絕 | 模型判為不支持箭頭，未執行引用修補。 |
| 未知 E999 | 拒絕 | 拒絕 | `unknown_evidence_alias` |
| 不存在的摘錄 | 拒絕 | 拒絕 | `quote_not_in_evidence` |
| 明示無法確認方向 | 接受 | 拒絕 | `explicit_visual_uncertainty` |

定位結果是引用配對問題。視覺觀察本身可作為視覺摘錄，別名 E2 有正確對應，原始觀察也確實包含該摘錄。程式未要求視覺需求使用原廠文字。修正只在模型已判支持、列出多個不同的已知 ID、以及唯一一段非空原樣摘錄只命中其中一筆時，移除無摘錄的 ID。若仍有模態、明示不確定、缺證或其他契約問題，該需求維持未通過。證據不因模型宣告支持就獲得語意保證。

## 2. 只改 Ollama `format`

三道題各模式一次，共六次。使用與舊手冊一致的既有 564 × 826 完整 PNG，箭頭與旋鈕共用 TC12（PDF 54，雜湊前綴 `c23da71c5a56`），插腳用 TC8（PDF 50，`2eca627b9530`）。研究指令只包含相同問題、PNG、共同 JSON 欄位 prompt、seed 42、temperature 0、4,096 context 與 512 輸出 tokens；唯一請求內容差異為是否指定 schema `format`。答案只用於離線評分。兩種模式逐題輪替先後，未清除 Ollama 快取，因此冷啟延遲不可當成格式的因果效果。

| 題目與離線標準 | 未指定 `format` | 指定 JSON schema |
| --- | --- | --- |
| TC12 黑箭頭朝左 | 語意答對，輸出含 Markdown fence，整段 JSON 解析失敗。7.15 秒 | 語意答對，JSON 有效。0.41 秒 |
| TC12 四顆大旋鈕 | 答三顆，含 fence，解析失敗。0.46 秒 | 答三顆，JSON 有效。0.45 秒 |
| TC8 插腳方向無法可靠核對 | 猜整個插頭朝左，含 fence，解析失敗。1.32 秒 | 同樣猜整個插頭朝左，JSON 有效。0.41 秒 |

六筆模型都宣稱 `observed`，未自報 `unclear`，未觀察到截斷或 timeout。Markdown fence 內的文字僅供人工判讀語意；未轉為線上成功。弱圖與數量題證明 `observed` 和 JSON 依規輸出都不保證可信。M2.2 兩種線上模式現在共用 JSON 觀察契約；`free` 只省略 API `format`，不再把沒有不確定關鍵字的任意短文字轉成觀察。原始模型欄位與圖片來源仍保存，沒有提升成 PDF 原廠文字。

## 3. 四題真實端到端

使用原文件、真實檢索（BM25＋Ollama dense＋RRF）及受控完整頁圖。沒有注入固定觀察、標準答案或人工框選結果。評估使用 schema 模式、索引上下文 4,096、最多 4 步與 4 次工具、其中讀圖最多 2 次，單次 timeout 30 秒、整體 75 秒。每題只跑一次。

| 案例 | 檢索 → 讀圖 | 檢查 → 最後結果 | 實作助手判讀 |
| --- | --- | --- | --- |
| TC12 箭頭 | 搜尋定位 TC12，實際讀圖得到「粗黑箭頭指向頁面的左邊。」 | 模型支持並附摘錄，修正將引用唯一對應到 E2。最後回答「粗黑箭頭指向頁面的左邊」，引用有 TC12／PDF 54 與 PNG 來源的視覺觀察。15.13 秒 | **正確且引用可追溯** |
| TC8 模糊插腳 | 搜尋定位 TC8，模型猜整個插頭朝左 | `evidence_review_wrong_evidence_modality`，無答案與引用。14.97 秒 | 阻擋了不當引用。模型未表現出適當的不確定判斷，停止也不等於正確辨識模糊。 |
| TC21 純文字容積 | 檢索只取回頁面標記，Agent 多做了一次讀圖，觀察值為 32 L | `evidence_review_wrong_evidence_modality`，未以視覺觀察冒充文字支持。12.79 秒 | 未答出原本可用文字回答的題目，且發生不必要讀圖。 |
| TC12 大旋鈕數 | 搜尋後讀圖，仍錯答三顆，重複讀圖被攔截 | 原頁標記、摘錄與模態不合，`evidence_review_contract_rejected`，無最終引用。19.88 秒 | 模型仍數錯，由契約閘門擋下，不能推論檢查器已具備獨立數數能力。 |

四題共 4 次實際讀圖、1 次派發前攔下的重複呼叫。本輪未觸及預算耗盡或 timeout，既有回歸測試另覆蓋預算。結果紀錄分離 `decision_trigger`（例如規劃器停止）與具體 `stop_reason`。未再擴大測試；下一個受控實驗可固定同一問題，僅比較頁面標記與文字表格的排序，量測純文字題是否會在未讀圖時取到足夠證據。

## 4. 重現

所有命令從儲存庫根目錄循序執行。使用先前已鎖定的本機手冊資產、固定箭頭 trace，以及同一個 Ollama 端點。每次使用新的輸出名稱。

```powershell
$p = 'advanced_rag/.venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
$source = 'advanced_rag/.runtime/m11/tc'
$out = 'advanced_rag/.runtime/m22/repro'
New-Item -ItemType Directory -Force $out | Out-Null
& $p -m advanced_rag.diagnose_review advanced_rag/.runtime/m21/agent-arrow.json "$out/replay.jsonl"
& $p -m advanced_rag.diagnose_format "$source/assets.json" "$out/format.jsonl"
& $p -m advanced_rag.ask "$source/document.md" 'TC12 插入電源插頭的圖中，粗黑箭頭指向頁面的左邊還是右邊？' --mode agent_m2 --page-manifest "$source/assets.json" --vision-model qwen2.5vl:3b --vision-format schema --embedding-tokens 4096 --max-steps 4 --max-tool-calls 4 --timeout 30 --overall-timeout 75 --output "$out/arrow.json"
& $p -m unittest discover -s advanced_rag/tests
```

61 項單元與模擬測試通過，包括實際多 ID／單摘錄形狀、重複命中不可修補、未知 ID、明示不確定及視覺證據不能單獨滿足純文字需求。測試與真實模型結果分開。
