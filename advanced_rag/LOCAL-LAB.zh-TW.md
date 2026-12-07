# NB-H3203 本機 RAG 手冊實驗室

在瀏覽器學習 M4.1 的非 Agent 流程。搜尋、回答、讀圖與關係查詢各自透過按鈕觸發。搜尋頁預設結構分塊、Hybrid、top 5、關閉相鄰擴展。

## 安裝與啟動

從儲存庫根目錄執行。使用 M4.1 已建立的 Python 虛擬環境及 Ollama 模型。

```powershell
Set-Location D:\Work\Python_Code\RAG
$env:PYTHONUTF8 = '1'
$p = 'advanced_rag/.venv/Scripts/python.exe'
& $p -m pip install -r advanced_rag/requirements-ui.txt
& $p -m advanced_rag.launch_lab
```

開啟 [本機介面](http://127.0.0.1:8501)。啟動器只在 IPv4 loopback 提供服務，停用 Streamlit 用量遙測。終端按 Ctrl+C 停止服務。若 8501 已占用，使用 `& $p -m advanced_rag.launch_lab --port 8502`。既有 `OLLAMA_HOST` 沿用原設定。Python 安裝步驟只安裝 UI 依賴。

第一次開啟若顯示手冊缺少，依 [M4.1 操作指南](M41-GUIDE.zh-TW.md) 準備繁中 Markdown 和 manifest。若模型不可用，確認 Ollama 服務及既有 `qwen3:4b`、`qwen3-embedding:0.6b`、`qwen2.5vl:3b`。Ollama 離線時，仍可使用文件分塊、頁面預覽和關係查詢。搜尋及比較使用共用文字索引，包含 BM25 模式。

## 練習一：從原文到回答

1. 到「文件分塊」，選 TC21，篩選 `32 L`。查看規格表的 chunk ID、表頭、頁碼和原頁預覽。預覽由 manifest 控制，僅顯示頁面。
2. 到「搜尋與回答」，輸入「規格表標示的容積是多少？」。按「只搜尋」，從候選排名切換到「回答輸入」，找 TC21 的表格。
3. 按「根據這批證據回答」。開啟引用原文，比對容積列。進階 trace 有實際模型輸入、原始輸出與來源。把 top k 改為 4，確認舊結果過期且回答按鈕停用。

## 練習二：找出證據在哪個階段遺失

1. 進入「方法比較」，輸入「規格表標示定時器最多可設定多久，以及是否有連續模式？」。
2. 執行比較後切換 BM25、Dense、Hybrid。檢查 TC21 表格是否在候選、擴展後與最終輸入；排序延遲、上下文組裝與索引取得分開顯示。
3. 開啟相鄰擴展再比較。若表格出現在「略過內容」，查看超出剩餘預算的註記。比較頁只執行檢索，不送出回答請求。

## 練習三：手動操作圖片與關係工具

1. 到「圖片理解」選「清晰箭頭」，確認 TC12 預覽，再按「送出原圖給 VLM」。查看原始觀察、頁碼、耗時。可換「旋鈕計數」與「模糊插腳」，核對模型是否猜測。
2. 到「關係查詢」選「披薩」，依序加入 `uses_accessory`、`avoid_contact`，選「並排比較」。比對兩邊的 TC13、TC19、條件與否定摘錄。路徑由使用者手動指定，資料來自有限的人工編製關係。

## Trace 與程式入口

- 每次操作用獨立檔名保存在 `advanced_rag/.runtime/lab/`；可展開進階 trace 或下載 JSON。回答 trace 帶原搜尋檔名，保留相同證據。下載檔排除已設定的 Ollama 端點和憑證字串。
- `local_lab.py` 負責畫面、快取和搜尋快照。`non_agent.py` 共用檢索、分塊頁碼、直接回答及手動工具適配；底層沿用 `Runtime`、`DocumentTools`、`ImageInspector` 與 `RelationStore`。
- 搜尋或比較按鈕觸發索引取得。快取依文件及 manifest 雜湊、分塊方式、模型 digest 與 runtime 設定區分。回答只讀搜尋快照。引用 ID 通過驗證代表該片段確實送入模型；語意支持度仍須核對原文。

## 驗證紀錄

Windows、Python 3.9.13、Streamlit 1.50.0。使用既有 Chrome 及 Playwright 控制實際瀏覽器，循序操作本機介面。Playwright 僅供此次驗證，平常使用不必安裝。

| 驗證 | 實際結果 |
| --- | --- |
| 容積搜尋與直接回答 | 回答 32 L，引用 TC21／PDF 63。兩份 trace 的證據完整比對相同。實際下載 JSON。修改問題後回答按鈕停用。 |
| 定時器方法比較 | 使用同一帶「規格表標示」的問題、同一結構分塊和 top 5；三法均取到 TC21 的 120 分鐘／Stay On。單次排序約 29／67／80 ms，組裝約 8–9 ms。這次措辭與設定和 M4.1 對照有差異。 |
| 文件與預覽 | 按 TC21 及 32 L 篩選出表格，預覽原頁成功。 |
| 真實讀圖 | 送出 TC12 PNG，qwen2.5vl:3b 回報粗黑箭頭向左。旋鈕與模糊圖保留為練習，本次瀏覽器輪只測箭頭。 |
| 平面與圖譜 | 人工選「披薩」與兩跳路徑，兩法返回同一條件與原文。 |
| Ollama 離線 | 使用另一個本機執行個體和不可用端點。搜尋顯示修復訊息，文件預覽、平面和圖譜查詢仍可用。 |

另執行 79 項單元、回歸及 Streamlit 模擬測試，含按鈕與過期狀態、固定搜尋快照和 trace 遮蔽。模型結果僅按本次手冊內容核對。完整 trace、圖片和暫存瀏覽器測試檔均留在 Git 忽略目錄。

首次操作問題、前後對照與 11 題覆核見 [前端診斷報告](LOCAL-LAB-DIAGNOSIS.zh-TW.md)。

本機 BGE 重排安裝與答案可靠性結果見 [重排對照與診斷](LOCAL-LAB-RERANK.zh-TW.md)。

候選寬度與標題提升比較見 [檢索分層對照](LOCAL-LAB-RETRIEVAL.zh-TW.md)。

固定證據重播與直接回答合約見 [回答可靠性驗證](LOCAL-LAB-ANSWERS.zh-TW.md)。

固定的 NB-H3203 非 Agent 學習版見 [啟動與問法驗證](LOCAL-LAB-LEARNING.zh-TW.md)。
