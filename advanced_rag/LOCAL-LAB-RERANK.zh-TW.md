# 非 Agent 前端重排與回答診斷

基底為 PR #11（`42a71bcdfe69d8d493dc5ada49469846edcc4b65`）。使用既有 NB-H3203 繁中分塊、Ollama 聊天與嵌入模型。Agent 路由、模型和預算沿用既有設定。實作助手依[既有 PDF 覆核案例](examples/nb-h3203-local-lab-regression.json)判讀。

## 安裝、比較與前端

在專案根目錄執行。路徑應指向本機已存在的模型快照，其內須有權重、模型設定和 tokenizer 檔。

```powershell
Set-Location D:\Work\Python_Code\RAG
$p = 'advanced_rag/.venv/Scripts/python.exe'
& $p -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
& $p -m pip install -r advanced_rag/requirements-reranker.txt
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$env:RAG_RERANKER_PATH = "$env:USERPROFILE/.cache/huggingface/hub/models--BAAI--bge-reranker-base/snapshots/2cfc18c9415c912f9d8155881c133215df768a70"
& $p -m advanced_rag.compare_reranker --reranker-path $env:RAG_RERANKER_PATH --output advanced_rag/.runtime/paired-new.jsonl
& $p -m advanced_rag.launch_lab
```

在 [本機前端](http://127.0.0.1:8501) 勾選「使用本機 BGE 重排」再輸入問題。切換選項會讓舊答案與證據失效。若快照、依賴或推論不可用，介面會說明未重排原因；超出配對 token 上限時 trace 會標記跳過。CLI 單題用 `& $p -m advanced_rag.non_agent retrieve '問題' --layout structured --reranker-path $env:RAG_RERANKER_PATH`，拿掉路徑參數便關閉。建議維持預設關閉；手動開啟觀察順位及延遲。

## 程式導讀與控制變因

`DocumentTools.rank` 取 Hybrid 候選，`LocalReranker.score` 驗證分數有限，`assemble_retrieval` 套用選定順序及預算。固定一次取 20 個候選，A/B 共用原始 ID、順序、top 5、上限 3000 正文字元及 6500 UTF-8 序列化估算單位。固定結構分塊且關閉相鄰擴展。BGE 重排後才執行既有唯一短標題規則，該規則最多把一段提升至首位，可覆蓋分數順序。CLI、網頁搜尋及方法比較的結構模式都套用相同階段。Trace 記錄原順位、分數順位、BGE 分數、最終順位、證據與略過；分數只用於同一問題的候選排序。

本機使用 Python 3.9.13、Torch 2.6.0+cpu、sentence-transformers 3.4.1、transformers 4.49.0。離線快照實際載入，定時器真實表格／另一候選的模型分數約 0.3693／0.0011。BGE 模型卡列中英，未提供本手冊繁中問答的保證。 [BAAI 模型卡](https://huggingface.co/BAAI/bge-reranker-base)

## 基底重現與全雞獨立診斷

保留 PR #11 的原始 trace。本輪基底重播定時器漏取 120 分鐘，全雞重現無依據的加熱油建議；型號這次首次重播逾時，保留失敗，PR #11 原成功紀錄仍在。排序深度獨立診斷顯示 TC5 禁止事項原文在正確分塊中。BM25 擴到全索引時排 23，Dense 排 15，擴寬兩路再融合排 11；在正式固定 20 的 Hybrid 候選內則缺席。這是候選寬度診斷，沒有部署召回改法，也不能把擴寬的結果計入 BGE 成績。

| 人工固定證據 | 基底 prompt | 第一版修正 | 最終修正 |
| --- | --- | --- | --- |
| 只有食譜 | 回報不足，漏答已支持的接油資訊 | 誤提用烤叉加熱油 | 回報不足，仍漏答有支持的接油資訊 |
| 食譜與 TC5 限制 | 正確保留接油和禁止事項 | 正確 | 正確 |
| 僅相關配件描述 | 回報不足 | 回報不足，附帶讀錯部件 | 直接表達無法確認 |

固定證據由助手為診斷選取，與自動取證分開計算。最終提示要求逐子題區分明示許可、禁止及資料不足，防止從一種用途類推另一種用途。即使如此，模型仍可能放棄部分可答內容。本次保留兩次提示迭代與全部原始輸出，未做特定答案字串過濾。
## 固定候選結果

| 題目 | A 原排序 | B BGE 重排 | 答案與引用判讀 |
| --- | --- | --- | --- |
| 型號 | 封面進上下文 | 封面進上下文 | 兩組正確，引用封面 |
| 容積 | TC21 進上下文 | TC21 進上下文 | 兩組正確，引用 32 L |
| 定時器 | TC21 規格表原排第 6，未進 top 5 | 表格升第 1，進模型 | A 適當表示目前證據不足。B 引用 TC21 並給出 120 分鐘與 Stay On，但擅稱「預設時間」，嚴格評分未通過 |
| 清潔 | 兩段 TC20 均送入 | 兩段 TC20 均送入 | 兩組答對且都引用 |
| 薄餅 | TC13 正確食譜 | TC13 正確食譜 | 兩組皆答對並引用，其他食譜仍有入選 |
| 全雞與油 | TC13 有、TC5 不在候選 | TC13 有、TC5 不在候選 | 兩組都答對接油，但都再次提出無依據的烤叉加熱油建議。這是錯誤，不可照做 |
| 爐心溫度 | TC21 規格表 | TC21 規格表 | 兩組都保留範圍及上下管同溫條件並引用 |

以本表七題為分母，必要證據取齊 A 5/7、B 6/7；嚴格完整答對及所有核心說法有引用支持均 5/7。兩組皆無預算略過。兩組都保留全雞不可靠建議的失敗原文。平均檢索時間 A 0.077 秒、B 6.124 秒；B 模型載入 7.666 秒（另一次首次 smoke 16.287 秒），平均重排 6.047 秒。平均正文 556／668 字元，平均回答 1.737／1.853 秒。14 筆逐配對驗證原候選 ID 和順位一致。這個小樣本支持重排能改善部分證據順位，完整答對收益不足以抵銷本機 CPU 延遲。

## 標題規則診斷

- 「這台是哪個型號？」與「這份文件介紹的是哪個型號？」均能取到封面；底層本來就排第一，沒有實質順位收益。
- 「手冊對應哪款烤箱？」沒有精確匹配，封面未進前 20。此規則無法替代召回。
- 反例「型號相同就可以不用拔電源直接清潔嗎？」把原排第 9 的封面升到第 1，雖然題意是清潔限制。保留反例並維持既有標題規則，避免把修改標題規則混入本次重排對照。

## 瀏覽器與回歸

實際 Chrome 手動流程重播（Playwright 操作），依序完成定時器、全雞、型號改寫、容量四題。模型分別回報不足、給出錯誤加熱建議、答 NB-H3203、答 32 L。切換 BGE 後確認原答案與搜尋快照失效，且沒有觸發新生成；重新按搜尋後 BGE 真實執行。單元及 Agent 相容性回歸 81 項通過。視覺案例未重跑。

本機逐筆紀錄保留在 `advanced_rag/.runtime/lab/reranking/`。配對 `paired.jsonl`、前後固定證據 `before-fixed-*`／`after-fixed-*`／`final-fixture-*`、召回 `recall-*`、標題反例 `heading-*`、瀏覽器連結索引 `browser-index.json` 分開保存。

同一個定時器問題另以 CLI 真實重排。與 Chrome 的候選 ID、原始／最終排名及實際證據完全相同（cli-parity.json）。
