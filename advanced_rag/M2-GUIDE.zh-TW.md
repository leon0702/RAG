# M2 操作、架構與程式導讀

M2 提供文字限定與可選視覺兩種設定，共用需求清單、BM25＋dense＋RRF、回答模型及評估案例。主要服務使用 Ollama。預設文字模型依然是 `qwen3:4b`，向量是 `qwen3-embedding:0.6b`。視覺模型須明確指定，並通過已安裝標籤與 `vision` capability 檢查。

## 重現

從 repository 根目錄執行。沿用 [M1.1 解析設定](M11-PDF.zh-TW.md)，把固定版本的 PDF 和渲染輸出放在 `advanced_rag/.runtime/`。M2 的 manifest 可直接由既有的 M1.1 渲染目錄建立。指令需要新的輸出路徑。若 manifest 已存在且原 Markdown 未更動，可直接使用。

```powershell
$p = 'advanced_rag/.venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
$render = 'advanced_rag/.runtime/m11/tc'
$run = 'advanced_rag/.runtime/m2'
New-Item -ItemType Directory -Force $run | Out-Null
& $p -m unittest discover -s advanced_rag/tests
& $p -m advanced_rag.page_assets $render
& $p -m advanced_rag.ask "$render/document.md" '規格表標示的容積是多少？' --mode agent_m2 --page-manifest "$render/assets.json" --embedding-tokens 4096
& $p -m advanced_rag.compare_vision "$render/document.md" --page-manifest "$render/assets.json" --embedding-tokens 4096 --max-steps 4 --max-tool-calls 4 --timeout 25 --overall-timeout 45 --output "$run/text.jsonl"
```

取得授權並在相同 Ollama 端點安裝指定 VLM 後，加入 `--vision-model`。兩種模式按題輪替順序，整次比較循序執行。案例答案和預期圖片頁碼不會送入 Agent。

```powershell
& $p -m advanced_rag.compare_vision "$render/document.md" --page-manifest "$render/assets.json" --vision-model qwen2.5vl:3b --split dev --embedding-tokens 4096 --max-steps 4 --max-tool-calls 4 --timeout 25 --overall-timeout 45 --output "$run/dev-paired.jsonl"
& $p -m advanced_rag.compare_vision "$render/document.md" --page-manifest "$render/assets.json" --vision-model qwen2.5vl:3b --split holdout --embedding-tokens 4096 --max-steps 4 --max-tool-calls 4 --timeout 25 --overall-timeout 45 --output "$run/holdout-paired.jsonl"
```

在沒有視覺模型的情況下，評估為每題記錄一筆文字實際結果和一筆視覺 `not_run`。選用的 reranker 與 Ragas 沿用獨立配置，均不影響圖片工具是否可用。

## 架構

```mermaid
flowchart TD
    D[固定版本繁中 PDF] --> T[文字層與頁面 manifest]
    D --> I[本機完整頁面 PNG]
    Q[問題] --> R[固定需求 ID 和所需證據類型]
    R --> P[Ollama 規劃動作]
    P --> S[搜尋文字或讀節]
    T --> S
    S --> C[按證據版本逐項檢查]
    P --> V[已啟用時可進行頁面檢查]
    I --> V
    V --> C
    C -->|仍有缺口| P
    C -->|有支持或必須停止| A[回答、引用及停止狀態]
```

1. `reliability.py` 在問題分解階段由程式配置 `R1`、`R2` 等每題固定 ID。新增到該輪清單的需求會保留原問題和建立原因。檢查階段使用封閉清單，陌生 ID 為輸出錯誤，顯示標籤只能寫入 `reviewed_label`。這避免後續改寫變成新需求。自動補列原始分解漏掉的需求留待後續實驗。
2. 當加入新證據，`evidence_version` 加一。合法的 `missing` 表示檢查得到缺項，`unchecked` 表示檢查略過、引文或證據類型驗證失敗。逾時、傳輸錯誤和無效輸出是不同狀態。新版查證失敗時，上一版保留在歷史，回答及規劃收到的是當前版本狀態。
3. `page_assets.py` 用原 PDF 雜湊與原始頁碼計算穩定 `image_id`，附印刷頁碼、版本及圖檔雜湊。文字 chunk 的來源型態是 `pdf_text_layer`；抽取附加的頁面標記是 `generated_page_marker`；VLM 回傳另存 `vlm_observation`。本版沒有 OCR 或自動辨識真實圖號。使用完整頁面的 `page_image`，裁切欄位預留為空。
4. `vision.py` 的 `ImageInspector.inspect_image` 驗證 manifest ID、路徑、檔案雜湊、檔案大小與畫素數，再將原 PNG 和問題放進 Ollama `/api/chat`。成功的觀察才會產生能引用的證據 ID，模糊、輸出非法和 timeout 都回傳明確狀態。模型自報內容和逐字引用驗證仍需要人工核對語意。
5. `agent.py` 僅在已配置 VLM 時讓規劃器選 `inspect_image`。文字限定組可看到同一批頁面定位資料，但無法讀像素。依前輪缺口自行改查、讀節、看圖或停止。標為視覺的必要資訊必須用成功觀察支持。若要求圖文皆有，須引用兩類證據。
6. 預設每題可嘗試讀圖兩次，每張 PNG 上限 4,000,000 bytes、2,000,000 pixels。VLM 單次 timeout 30 秒、context 4,096 tokens、輸出上限 512 tokens。M2 設 90 秒整體預算，評估指令改為 45 秒，HTTP timeout 會取剩餘時間上限。初始化、索引建置時間另計；本機重排或網路阻塞無法在任意時點硬中斷，回到迴圈再執行預算判斷。

## 評分與程式閱讀

- 先核對樣張而非以文字摘要推定答案。原 M1.1 的兩道題保留作不清晰案例，對於無法可靠判定的角度或插腳方向，拒絕猜測算適當停止。
- 用 `case.pages` 和 `inspected_pages` 核對定位。再看 `pixels_sent`、`status`、`cited_visual_pages`。僅檢索到頁面標記、送出圖後模糊、取得觀察、作答引用觀察是不同事件。
- 評分時每題標 `answer_correct`、`citation_support`、`hallucination`、`appropriate_stop`。純文字題查看 `unnecessary_image_calls`。混合題逐項核對圖片與文字主張。沒有可評模型結果時留空，保留錯誤和未執行原因。
- 面試練習可切換圖片次數限制，觀察純文字和方向題的 trace。再用同一個需求 ID 改寫檢查器的標籤，確認清單和引用映射沒有變動。用模擬 timeout 觀察證據版本和停止理由。

## 下一階段的 GraphRAG 小型對照實驗

從同一份人工審閱且較小的關係資料開始，定義可重現的查詢集。比較原文字檢索、直接結構化關係查詢及圖譜檢索；使用同一回答模型、證據預算、來源標註及評分規則。量測多跳覆蓋、來源支持、延遲及維護成本，再判斷圖譜是否增加價值。
