# RAG 文件問答（桌面版）

多策略 RAG 文件問答系統，使用 **CustomTkinter** 介面，搭配 **Groq** 生成回答、**ChromaDB** 向量檢索，並可把回答推播到 **LINE** 與 **Telegram**。

> ⚠️ **本專案為本地桌面程式（Tkinter）**，請下載到自己的電腦執行，無法部署到 Render 等雲端伺服器。

## 功能

- 載入 **PDF / DOCX**，自動切片並建立向量索引（記憶體版，關閉程式即清除）
- 8 種檢索策略：混合搜尋、語意搜尋、關鍵字、重新排序、多查詢、壓縮、父子文檔、HyDE
- 由 Groq 模型依檢索片段生成回答，並標註 `[片段n]` 依據
- 回答可**自動或手動推播**到 LINE（廣播）與 Telegram
- 問答紀錄可匯出 **Word / CSV**
- 淺色 / 深色 / 跟隨系統外觀

## 安裝

需要 Python 3.10 以上。

```bash
pip install -r requirements.txt
```

> `torch` 與 `sentence-transformers` 體積較大，首次安裝需要一些時間。
> Linux 使用者需另外安裝 tkinter（例如 `sudo apt install python3-tk`），並建議安裝中文字型（Noto Sans CJK TC）。

## 執行

```bash
python line_rag_desktop.py
```

第一次執行會自動下載嵌入模型（預設 `intfloat/multilingual-e5-small`），請稍候。

## 設定

所有金鑰都可以直接在視窗內輸入，也可以事先設定環境變數：

| 環境變數 | 說明 |
|---|---|
| `GROQ_API_KEY` | Groq API Key |
| `LINE_CHANNEL_ACCESS_TOKEN` | LINE 官方帳號的 Channel Access Token |
| `TELEGRAM_BOT_TOKEN` | Telegram Bot Token |
| `TELEGRAM_CHAT_ID` | Telegram Chat ID |
| `EMBED_MODEL` | 嵌入模型（選用），可換成 `intfloat/multilingual-e5-base`、`BAAI/bge-m3` |

macOS / Linux 範例：

```bash
export GROQ_API_KEY="gsk_..."
python line_rag_desktop.py
```

Windows（PowerShell）範例：

```powershell
$env:GROQ_API_KEY = "gsk_..."
python line_rag_desktop.py
```

## 使用方式

1. 左側「AI 設定」輸入 Groq API Key，按「套用並驗證」
2. 點「選擇文件」載入 PDF 或 DOCX
3. 選擇檢索策略與片段數量（Top-K）
4. 在下方輸入問題，按 Enter 送出
5. 「檢索片段」分頁可查看這次回答所依據的原文

### LINE 推播

1. 在 LINE Developers 建立 Messaging API 頻道，取得 Channel Access Token
2. 到「推播通知」分頁貼上 Token，按「驗證 Token」
3. 注意：推播為**廣播**，會發送給所有加入該官方帳號的好友，並計入每月訊息額度；內容上限 500 字，超過會自動截斷

### Telegram 推播

1. 在 Telegram 搜尋 **@BotFather**，傳送 `/newbot` 建立 Bot 並取得 Token
2. 對你的 Bot 傳一則訊息（例如 `/start`）
3. 到「推播通知」分頁貼上 Bot Token，按「偵測 Chat ID」自動填入（群組 ID 為負數，需先把 Bot 加入群組並在群組發言）
4. 按「發送測試訊息」確認收得到
5. 單則訊息上限 4096 字，超過會自動分段

### 推播方式

- **自動**：勾選「回答後自動推播到 LINE / Telegram」
- **手動**：按「推播最近一則回答」，可編輯內容並選擇推播目標

## 隱私說明

- 文件與向量庫只存在你的電腦記憶體中，關閉程式即清除
- 生成回答時，你的問題與檢索到的文件片段會送到 **Groq**
- 只有在你推播時，「問題＋回答」才會送到 LINE / Telegram
- 程式不會把金鑰寫入任何檔案，請勿把金鑰提交到 Git

## Screenshots｜功能展示

### 1. RAG 文件問答

使用 CustomTkinter 建立桌面介面，
整合 PDF／DOCX 文件處理、Groq API
與多種檢索策略。

![RAG Desktop](rag_chat.png)

### 2. 文件檢索與來源片段

顯示 Top-K 檢索結果、文件頁碼與片段內容，
方便確認回答所參考的文件來源。

![Retrieved Context](rag_retrieval.png)

### 3. Telegram 推播測試

透過 Telegram Bot 接收 RAG 問答結果。

![Telegram Push](telegram_push.png)

### 4. LINE 推播測試

透過 LINE Messaging API 推播問答結果，
已完成基本功能測試。

![LINE Push](line_push.png)

## Known Limitations｜目前限制

- PDF 文字解析可能出現公式或特殊符號亂碼。
- LLM 回答仍可能不完整或有判斷錯誤。
- 尚未建立完整的 RAG 自動化評估流程。
- 專案定位為課堂練習與 AI 輔助開發原型。

