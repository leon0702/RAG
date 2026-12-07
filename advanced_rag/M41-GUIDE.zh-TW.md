# M4.1 非 Agent RAG 操作與程式導讀

本流程依使用者選擇執行一次操作。原有 Agent 仍可用 `advanced_rag.ask`，沿用原路由、預算與檢查器。

## 準備

在儲存庫根目錄沿用 M4 的 Python 環境與 Ollama。手冊抽取與圖片 manifest 的重建流程見 [M4 操作指南](M4-GUIDE.zh-TW.md) 和 [手冊解析報告](M11-PDF.zh-TW.md)。確認 `OLLAMA_HOST` 指向既有本機服務。命令使用 `--trace` 時以新檔名寫入，避免覆蓋既有結果。省略時 JSON 寫到 stdout。

```powershell
$env:PYTHONUTF8 = '1'
$p = 'advanced_rag/.venv/Scripts/python.exe'
$out = 'advanced_rag/.runtime/m41/learn'
$cases = 'advanced_rag/examples/nb-h3203-m4-cases.json'
```

## 1. 看原文分塊與頁碼

```powershell
& $p -m advanced_rag.non_agent chunks --layout structured --trace "$out/chunks.json"
$chunk = ((Get-Content "$out/chunks.json" -Raw -Encoding utf8 | ConvertFrom-Json)[0].chunks |
  Where-Object { $_.kind -eq 'table' } | Select-Object -First 1)
& $p -m advanced_rag.non_agent chunks --layout structured --chunk $chunk.id
```

`core.parse_markdown` 解析章節、原文段落與 Markdown 表格。`non_agent.structured_chunks` 以頁內食譜標題與料理方法的位置判斷可分組的單元，再於過長時遞迴切分。`page_assets.PageAssets.link` 用原始頁標記保留印刷頁、PDF 頁與合法圖片 ID。觀察 `text`、`line_start/end`、`parent_section`、`adjacent_ids` 和 `warnings`。TC21 表頭與容積列同一塊；欄名有編輯補充，兩組並排欄不要讀成同一事實。TC15 的食譜抽取次序交錯，保留原段並標警示。單段事實通常直接搜尋即可，定位錯誤時先回到這一步。

## 2. 同一組 chunks 比較三種排序

```powershell
foreach ($method in @('bm25', 'dense', 'hybrid')) {
  & $p -m advanced_rag.non_agent retrieve --cases $cases --layout current --method $method --trace "$out/current-$method.json"
}
```

`DocumentTools.rank` 共用既有 `bm25`、`cosine_rank`、`rrf`。輸入是原問題。案例檔中的答案、事實與頁碼只供離線覆核。查看 `ranked` 的前 20 名與 `evidence` 的實際入選內容。BM25 可擅長貼近原文的詞，Dense 可找語義相近內容，Hybrid 可合併兩種候選排名；本次只有 BM25 在前五找到定時器規格。比較時 BM25 也共用相同索引及成本紀錄，如需純文字離線排序可加 `--lexical-only`；CLI runtime 仍檢查既有 Ollama 模型資訊。

## 3. 開關相鄰擴展，檢查遺失位置

```powershell
& $p -m advanced_rag.non_agent retrieve --cases $cases --layout structured --trace "$out/structured.json"
& $p -m advanced_rag.non_agent retrieve --cases $cases --layout structured --expand --trace "$out/expanded.json"
```

`neighbors` 僅加入同來源、同一章節或食譜單元的前後塊；無法解析的食譜不擴展。先放前五名，再放相鄰內容；超預算略過整塊並記錄 ID。先看 `ranked`，再看 `expanded`，最後核對 `evidence` 與 `omitted_by_budget`。定時器表格在擴展候選中出現，卻因上下文估算上限未送出；多取段落也帶入無關內容。片段已完整時可關閉擴展。

## 4. 直接回答並核對引用

```powershell
& $p -m advanced_rag.non_agent answer '規格表標示的容積是多少？' --layout structured --method hybrid --trace "$out/capacity.json"
& $p -m advanced_rag.non_agent answer --cases $cases --layout structured --method hybrid --trace "$out/direct.json"
```

`non_agent.direct` 呼叫既有 `answer_messages` 和 `OllamaChat.chat`，以 `parse_final` 驗證引用 ID 確實已送出，答覆必須有文字或表格來源。查看 `messages`、`raw_reply`、`citations`、`inference` 和 `semantic_review`。證據文字及頁碼來自送入的擷取片段；確定性驗證僅檢查來源存在及已展示，語意由離線 rubric 核對。清潔題的文字答對，但漏引用「不可放洗碗機」。只想量檢索時使用 `retrieve`，可避免生成模型的影響。

## 5. 文字定位後，手動讀圖

```powershell
& $p -m advanced_rag.non_agent retrieve '插入電源插頭 TC12 使用方法' --method bm25 --trace "$out/locate.json"
$hits = (Get-Content "$out/locate.json" -Raw -Encoding utf8 | ConvertFrom-Json)[0].ranked
$hits | Select-Object -First 5 rank,section,@{n='image_id';e={$_.page_image.image_id}}
& $p -m advanced_rag.non_agent image 'TC12 插入電源插頭的圖中，粗黑箭頭指向頁面的左邊還是右邊？' --image-id $hits[0].page_image.image_id --trace "$out/arrow.json"
& $p -m advanced_rag.non_agent image 'TC12 中央直排的圖有幾顆大型圓形旋鈕？不計下方小指示燈。' --image-id img_3925c35d54479f55cb545e3f --trace "$out/dials.json"
& $p -m advanced_rag.non_agent image '只看 TC8 插頭圖的外輪廓，圖片中插腳朝畫面的哪個方向？' --image-id img_889d2f98f63dfaf33e232819 --trace "$out/plug.json"
```

先檢查定位結果確為 TC12，再手動選 ID。`ImageInspector.inspect_image` 讀 manifest 允許的 PNG 並核對雜湊，送原圖給 VLM。觀察 `manual_selection`、`image_sha256`、`inference.raw_observation` 與頁碼。定位示例的查詢明示頁碼，正式三題亦由助手選來源。這是工具層練習。清晰箭頭正確、旋鈕錯誤、模糊圖誤猜。規格表有文字即可用時，通常省略讀圖。

## 6. 查平面關係與圖譜路徑

```powershell
& $p -m advanced_rag.non_agent flat '披薩' --path 'uses_accessory,avoid_contact' --trace "$out/flat.json"
& $p -m advanced_rag.non_agent graph '披薩' --path 'uses_accessory,avoid_contact' --trace "$out/graph.json"
```

`RelationStore.query` 解析別名，使用同一組已覆核關係。Flat 使用 SQLite 連接；Graph 用有界鄰接遍歷。查看每段的來源摘錄、條件與 TC13、TC19。兩組在此回傳相同路徑；輸入是手選的實體和 predicate。當關係仍未覆蓋或單點事實易搜尋時，直接查手冊原文。

## 7. 用 trace 排查錯誤

```powershell
$r = (Get-Content "$out/direct.json" -Raw -Encoding utf8 | ConvertFrom-Json) |
  Where-Object case_id -eq 'timer'
$r | Select-Object status,context_chars,omitted_by_budget,semantic_review,inference
$r.ranked | Where-Object { $_.text -match '120 分鐘' } | Select-Object rank,section,line_start
$r.messages
```

原文缺段先看抽取，原文存在但候選沒進前五名先看排序，`expanded` 有而 `evidence` 沒有先看預算。若 `messages` 已含所需事實但答錯或少引用，回到生成與引用。完整結果與建議設定見 [M4.1 驗證報告](M41-VERIFICATION.zh-TW.md)。
