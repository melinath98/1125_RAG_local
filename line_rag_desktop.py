"""多策略 RAG 文件問答系統 —— CustomTkinter 桌面版(Groq + ChromaDB + LINE / Telegram 推播)
執行:python line_rag_desktop.py

Groq Key               視窗內輸入,或環境變數 GROQ_API_KEY
LINE Channel Token     視窗內輸入,或環境變數 LINE_CHANNEL_ACCESS_TOKEN
Telegram Bot Token     視窗內輸入,或環境變數 TELEGRAM_BOT_TOKEN
Telegram Chat ID       視窗內輸入(可按「偵測 Chat ID」自動取得),或環境變數 TELEGRAM_CHAT_ID"""
import csv
import os
import queue
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import chromadb
import customtkinter as ctk
import numpy as np
import requests
from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.shared import Pt, RGBColor
from docx.table import Table
from docx.text.paragraph import Paragraph
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

# ── 設定 ──
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")  # 可換 multilingual-e5-base、BAAI/bge-m3
MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
CHUNK, OVERLAP, CHILD, CHILD_OVERLAP, MAX_CTX = 500, 100, 200, 40, 7000
GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()
LINE_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
LINE_MAX = 500  # LINE 推播文字上限(字)
TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
TG_MAX = 4096  # Telegram 單則訊息上限(字)

STRATEGIES = {
    "hybrid": ("混合搜尋", "語意 + 關鍵字，RRF 融合排名（推薦）"),
    "semantic": ("語意搜尋", "向量相似度檢索"),
    "tfidf": ("關鍵字", "字元 n-gram，適合專有名詞、條號、數字"),
    "rerank": ("重新排序", "LLM 對候選片段批次評分後重排"),
    "multi_query": ("多查詢", "LLM 改寫 3 個角度問題聯合檢索"),
    "compress": ("壓縮", "LLM 抽取每段最相關的句子"),
    "parent_child": ("父子文檔", "小片段定位，回傳完整大片段"),
    "hyde": ("HyDE", "先生成假設答案再檢索"),
}
_SENT = re.compile(r"(?<=[。！？!?；;])|\n+")


def split_text(text, size, overlap):
    sents = [s.strip() for s in _SENT.split(re.sub(r"[ \t　\xa0]+", " ", text)) if s and s.strip()]
    chunks, buf, fresh = [], "", 0
    for p in (s[i:i + size] for s in sents for i in range(0, len(s), size)):
        if fresh and len(buf) + len(p) + 1 > size:
            chunks.append(buf); buf, fresh = (buf[-overlap:].lstrip() if overlap else ""), 0
        buf = f"{buf} {p}" if buf else p; fresh += len(p)
    return chunks + ([buf.strip()] if fresh else [])


# ═══ 共用核心:嵌入模型 + 向量庫(只載入一次)═══
class Core:
    def __init__(self):
        import torch  # 延後匯入,視窗才能先顯示
        from sentence_transformers import SentenceTransformer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedder = SentenceTransformer(EMBED_MODEL, device=device)
        self.embedder.max_seq_length = min(512, self.embedder.max_seq_length or 512)
        self.e5 = "e5" in EMBED_MODEL.lower()
        self.db = chromadb.EphemeralClient()  # 記憶體向量庫,關閉程式即清除
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", EMBED_MODEL.split("/")[-1])[:40]
        self.col = self.db.get_or_create_collection(f"p_{slug}", metadata={"hnsw:space": "cosine"})
        self.ccol = self.db.get_or_create_collection(f"c_{slug}", metadata={"hnsw:space": "cosine"})


_CORE, _CORE_LOCK = None, threading.Lock()


def get_core():
    global _CORE
    with _CORE_LOCK:
        if _CORE is None:
            _CORE = Core()
    return _CORE


# ═══ RAG 引擎 ═══
class RAG:
    def __init__(self):
        self.client, self.model, self.sid, self.name = None, MODELS[0], None, ""
        self.chunks, self.labels, self.n_child, self.tfidf, self.tm = [], [], 0, None, None
        self.set_key(GROQ_KEY)

    @property
    def core(self):
        return get_core()

    def cleanup(self):
        if self.sid and _CORE is not None:
            for c in (_CORE.col, _CORE.ccol):
                try: c.delete(where={"sid": self.sid})
                except Exception: pass
        self.sid = None

    # ── Groq ──
    def set_key(self, key):
        self.client = Groq(api_key=key.strip()) if key and key.strip() else None

    def list_models(self):
        if not self.client: return []
        try:
            ids = [m.id for m in self.client.models.list().data if getattr(m, "active", True) is not False]
        except Exception: return []
        return sorted(i for i in ids if not any(s in i.lower() for s in ("whisper", "tts", "orpheus", "guard", "playai")))

    def llm(self, prompt, max_tokens=300, temp=0.3, system=None, raise_err=False):
        if not self.client: return None
        kw = dict(model=self.model, temperature=temp, max_completion_tokens=max_tokens,
                  messages=([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}])
        if "gpt-oss" in self.model:  # 推理模型：推理 token 也計入上限
            kw.update(max_completion_tokens=max(max_tokens * 3, 1024), reasoning_effort="low", include_reasoning=False)
        try:
            try: r = self.client.chat.completions.create(**kw)
            except Exception as e:
                if "reasoning" not in str(e).lower(): raise
                kw.pop("reasoning_effort", None); kw.pop("include_reasoning", None)
                r = self.client.chat.completions.create(**kw)
            return re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S).strip()
        except Exception:
            if raise_err: raise
            return None

    # ── 文件載入 ──
    def load(self, path):
        t0, path = time.time(), Path(path)
        if path.suffix.lower() not in (".pdf", ".docx"): return "✗ 僅支援 PDF / DOCX"
        try:
            core = self.core
            segs = self._pdf(path) if path.suffix.lower() == ".pdf" else self._docx(path)
            pairs = [(c, lab) for lab, txt in segs for c in split_text(txt, CHUNK, OVERLAP)]
            if not pairs: return "✗ 無可擷取文字（可能是掃描檔，需先 OCR）"
            self.cleanup()
            self.sid, self.name = f"{int(time.time())}_{uuid.uuid4().hex[:6]}", path.name
            self.chunks, self.labels = [p[0] for p in pairs], [p[1] for p in pairs]
            self._add(core.col, [f"{self.sid}_{i}" for i in range(len(pairs))], self.chunks,
                      [{"sid": self.sid, "idx": i} for i in range(len(pairs))])
            kids = [(f"{self.sid}_{p}_{c}", t, p) for p, par in enumerate(self.chunks)
                    for c, t in enumerate(split_text(par, CHILD, CHILD_OVERLAP))]
            self.n_child = len(kids)
            self._add(core.ccol, [k[0] for k in kids], [k[1] for k in kids], [{"sid": self.sid, "idx": k[2]} for k in kids])
            self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, max_features=50000)
            self.tm = self.tfidf.fit_transform(self.chunks)
            return f"✓ {self.name}\n{len(self.chunks)} 片段 · {time.time() - t0:.1f}s"
        except Exception as e:
            return f"✗ 載入失敗：{type(e).__name__}: {e}"

    def _pdf(self, path):
        return [(f"第 {i} 頁", t) for i, p in enumerate(PdfReader(str(path)).pages, 1) if (t := p.extract_text() or "").strip()]

    def _docx(self, path):
        doc, segs, head, buf, nt = Document(str(path)), [], "前言", [], 0
        flush = lambda: (segs.append((head, "\n".join(buf))), buf.clear()) if buf else None
        for el in doc.element.body.iterchildren():
            if isinstance(el, CT_P):
                para = Paragraph(el, doc); txt = para.text.strip()
                if not txt: continue
                style = (para.style.name if para.style is not None else "") or ""
                if style.lower().startswith(("heading", "title")) or style.startswith(("標題", "标题")):
                    flush(); head = txt[:40]
                buf.append(txt)
            elif isinstance(el, CT_Tbl):
                nt += 1; rows = []
                for row in Table(el, doc).rows:
                    cells = []
                    for c in row.cells:
                        t = re.sub(r"\s+", " ", c.text).strip()
                        if t and (not cells or cells[-1] != t): cells.append(t)
                    if cells: rows.append(" | ".join(cells))
                if rows: flush(); segs.append((f"表格 {nt}（{head}）", "\n".join(rows)))
        flush()
        return segs

    # ── 向量與檢索 ──
    def _enc(self, texts, query=False):
        core = self.core
        if core.e5: texts = [("query: " if query else "passage: ") + t for t in texts]
        return core.embedder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).tolist()

    def _add(self, col, ids, docs, metas, b=2000):
        for i in range(0, len(docs), b):
            col.add(ids=ids[i:i + b], documents=docs[i:i + b], metadatas=metas[i:i + b], embeddings=self._enc(docs[i:i + b]))

    def vec(self, qs, k, child=False):
        total = self.n_child if child else len(self.chunks)
        if not total: return [[] for _ in qs]
        core = self.core
        res = (core.ccol if child else core.col).query(query_embeddings=self._enc(qs, True), n_results=max(1, min(k, total)),
                                                       where={"sid": self.sid}, include=["metadatas"])
        return [[int(m["idx"]) for m in ms] for ms in res["metadatas"]]

    def kw(self, q, k):
        s = (self.tm @ self.tfidf.transform([q]).T).toarray().ravel()
        return [int(i) for i in np.argsort(-s)[:k] if s[i] > 0]

    @staticmethod
    def rrf(lists, k):
        sc = {}
        for lst in lists:
            for r, i in enumerate(dict.fromkeys(lst)): sc[i] = sc.get(i, 0) + 1 / (61 + r)
        return sorted(sc, key=sc.get, reverse=True)[:k]

    def retrieve(self, q, strategy, k):  # 回傳 [(片段索引, 文字)]
        hybrid = lambda n: self.rrf([self.vec([q], n * 2)[0], self.kw(q, n * 2)], n)
        if strategy == "semantic": idx = self.vec([q], k)[0]
        elif strategy == "tfidf": idx = self.kw(q, k)
        elif strategy == "parent_child": idx = list(dict.fromkeys(self.vec([q], k * 4, True)[0]))[:k]
        elif strategy == "multi_query":
            r = self.llm(f"將以下問題改寫成 3 個角度不同的繁體中文問題，每行一題，不加編號：\n{q}", 200, 0.7) or ""
            extra = [e for e in (l.strip("-•*·0123456789.、)） ") for l in r.splitlines()) if len(e) > 3][:3]
            idx = self.rrf(self.vec([q] + extra, k * 2), k)
        elif strategy == "hyde":
            h = self.llm(f"請針對以下問題寫一段約 100 字、語氣像文件原文的假設性答案（繁體中文）：\n{q}", 250, 0.7)
            idx = self.rrf(self.vec([q, h] if h else [q], k * 2), k)
        elif strategy == "rerank":
            cands = hybrid(min(max(k * 3, 6), 12)); idx = cands[:k]
            if self.client and len(cands) > 1:
                lst = "\n\n".join(f"[{n}] {self.chunks[i][:400]}" for n, i in enumerate(cands, 1))
                r = self.llm(f"問題：{q}\n\n候選片段：\n{lst}\n\n評估每段與問題的相關度（0-10），只輸出「編號:分數」每行一個。",
                             15 * len(cands), 0) or ""
                sc = {int(a): float(b) for a, b in re.findall(r"\[?(\d+)\]?\s*[:：]\s*(\d+(?:\.\d+)?)", r)}
                idx = [cands[n] for n in sorted(range(len(cands)), key=lambda n: (-sc.get(n + 1, -1), n))[:k]]
        else: idx = hybrid(k)
        hits = [(i, self.chunks[i]) for i in idx]
        if strategy == "compress" and self.client and hits:
            def comp(h):
                r = self.llm(f"從以下文本逐字擷取與問題「{q}」最相關的 1-3 句，不改寫不解釋；完全無關請輸出「無」。\n\n{h[1]}", 250, 0)
                return (h[0], r if r and r != "無" else h[1][:300])
            with ThreadPoolExecutor(min(4, len(hits))) as ex: hits = list(ex.map(comp, hits))
        return hits

    def answer(self, q, strategy, k, model):
        if not self.chunks: return "請先載入 PDF 或 DOCX 文件。", ""
        self.model, t0 = model or MODELS[0], time.time()
        hits = self.retrieve(q, strategy, int(k)); t1 = time.time()
        blocks, used = [], 0
        for n, (i, txt) in enumerate(hits, 1):
            b = f"[片段{n}｜{self.labels[i]}]\n{txt}"
            if used and used + len(b) > MAX_CTX: break
            blocks.append(b); used += len(b)
        ctx = "\n\n".join(blocks)
        src = f"{self.name} · {STRATEGIES[strategy][0]} · {len(blocks)} 片段 · 檢索 {t1 - t0:.2f}s\n{'─' * 40}\n\n{ctx}"
        if not hits: return "找不到相關片段，請換個問法或策略。", src
        if not self.client: return "⚠ 尚未設定 Groq API Key（檢索結果請看「檢索片段」頁）", src
        try:
            ans = self.llm(f"請只根據上下文回答。若上下文沒有相關資訊，請說「文件中未提及」，不要編造。\n"
                           f"每個重點後以 [片段n] 標註依據，使用繁體中文條列整理。\n\n上下文：\n{ctx}\n\n問題：{q}",
                           1024, 0.2, "你是嚴謹的文件問答助手，只依據提供的上下文作答。", True)
        except Exception as e:
            return f"✗ 生成失敗：{type(e).__name__}: {e}", src
        return f"{ans or '（模型未回傳內容）'}\n\n<sub>{self.model} · 檢索 {t1 - t0:.1f}s · 生成 {time.time() - t1:.1f}s</sub>", src


# ═══ 匯出：Word / CSV ═══
def export_csv(records, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig：Excel 開啟中文不亂碼
        w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)


def _md_runs(par, text):  # 將 **粗體** 轉成 Word 粗體
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if part: par.add_run(part).bold = bool(i % 2)


def export_docx(records, path, with_src=True):
    doc = Document()
    st = doc.styles["Normal"]; st.font.name, st.font.size = "Microsoft JhengHei", Pt(11)
    st.element.rPr.rFonts.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia", "Microsoft JhengHei")
    doc.add_heading("RAG 文件問答紀錄", 0)
    meta = doc.add_paragraph(f"文件：{records[-1]['文件']}　·　匯出時間：{datetime.now():%Y-%m-%d %H:%M}　·　共 {len(records)} 題")
    meta.runs[0].font.color.rgb = RGBColor(0x6B, 0x72, 0x80)
    for n, r in enumerate(records, 1):
        doc.add_heading(f"Q{n}．{r['問題']}", level=1)
        info = doc.add_paragraph(f"{r['時間']}　·　{r['策略']}　·　{r['模型']}")
        info.runs[0].font.size, info.runs[0].font.color.rgb = Pt(9), RGBColor(0x6B, 0x72, 0x80)
        for line in r["回答"].splitlines():
            line = line.rstrip()
            if not line.strip(): continue
            if m := re.match(r"^\s*#{1,6}\s+(.*)", line): doc.add_heading(m.group(1).replace("**", ""), level=2); continue
            if m := re.match(r"^(\s*)[-*•]\s+(.*)", line):
                par = doc.add_paragraph(style="List Bullet 2" if len(m.group(1)) >= 2 else "List Bullet"); _md_runs(par, m.group(2))
            elif m := re.match(r"^\s*\d+[.)]\s+(.*)", line):
                par = doc.add_paragraph(style="List Number"); _md_runs(par, m.group(1))
            else: _md_runs(doc.add_paragraph(), line)
        if with_src and r["參考片段"]:
            h = doc.add_paragraph(); run = h.add_run("參考片段"); run.bold, run.font.size = True, Pt(9)
            for blk in r["參考片段"].split("\n\n"):
                p = doc.add_paragraph(blk.strip()); p.paragraph_format.left_indent = Pt(12)
                for run in p.runs: run.font.size, run.font.color.rgb = Pt(8.5), RGBColor(0x55, 0x5B, 0x66)
    doc.save(path)


# ═══ 介面輔助 ═══
def _font_family():
    if sys.platform.startswith("win"): return "Microsoft JhengHei UI"
    if sys.platform == "darwin": return "PingFang TC"
    return "Noto Sans CJK TC"


FONT = _font_family()


def F(size=13, weight="normal"):
    return ctk.CTkFont(family=FONT, size=size, weight=weight)


def split_meta(ans):
    m = re.search(r"<sub>(.*?)</sub>", ans, flags=re.S)
    return re.sub(r"\n*<sub>.*?</sub>", "", ans, flags=re.S).strip(), (m.group(1) if m else "")


def clean_md(t):  # 簡易 Markdown → 純文字
    t = t.replace("**", "")
    t = re.sub(r"^\s*#{1,6}\s*", "", t, flags=re.M)
    t = re.sub(r"^(\s*)[-*]\s+", r"\1• ", t, flags=re.M)
    return t.strip()


def build_push_text(question, answer, limit=LINE_MAX):
    """組成「Q / A」推播文字,去掉 [片段n] 標註,超過字數上限自動截斷"""
    q = re.sub(r"\s+", " ", question).strip()
    if len(q) > 100: q = q[:99] + "…"
    a = re.sub(r"\s*\[片段\d+\]", "", clean_md(answer)).strip()
    text = f"Q：{q}\nA：{a}"
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def send_line_broadcast(token, text):
    """廣播文字訊息給所有已加入官方帳號的好友(LINE Messaging API v3)"""
    from linebot.v3.messaging import ApiClient, BroadcastRequest, Configuration, MessagingApi, TextMessage
    with ApiClient(Configuration(access_token=token)) as client:
        MessagingApi(client).broadcast(BroadcastRequest(messages=[TextMessage(text=text)]))


def verify_line_token(token):
    """以取得官方帳號名稱來驗證 Token,回傳帳號顯示名稱"""
    from linebot.v3.messaging import ApiClient, Configuration, MessagingApi
    with ApiClient(Configuration(access_token=token)) as client:
        return MessagingApi(client).get_bot_info().display_name



# ═══ Telegram Bot API(僅用 requests,不需額外 SDK)═══
def tg_api(token, method, payload=None, timeout=15):
    """呼叫 Telegram Bot API;錯誤訊息會去除含 Token 的網址,避免外洩到畫面或紀錄"""
    url = f"https://api.telegram.org/bot{token}/{method}"
    try:
        r = requests.post(url, json=payload or {}, timeout=timeout)
    except requests.RequestException as e:
        raise RuntimeError(f"無法連線 Telegram（{type(e).__name__}）") from None
    try:
        data = r.json()
    except ValueError:
        raise RuntimeError(f"Telegram 回應格式錯誤（HTTP {r.status_code}）") from None
    if not data.get("ok"):
        raise RuntimeError(f"Telegram：{data.get('description', '未知錯誤')}")
    return data["result"]


def verify_tg_token(token):
    """以 getMe 驗證 Bot Token,回傳 @bot_username"""
    me = tg_api(token, "getMe")
    return "@" + (me.get("username") or me.get("first_name", "bot"))


def detect_tg_chat(token):
    """從最近的 getUpdates 找出對話 → (chat_id, 名稱);找不到回傳 None
    需先對 Bot 傳一則訊息(/start);群組請先把 Bot 加入並在群組發言"""
    for u in reversed(tg_api(token, "getUpdates", {"limit": 100, "timeout": 0})):
        for key in ("message", "edited_message", "channel_post", "my_chat_member"):
            chat = (u.get(key) or {}).get("chat")
            if chat:
                name = chat.get("title") or chat.get("username") or chat.get("first_name") or chat.get("type", "")
                return chat["id"], name
    return None


def send_telegram(token, chat_id, text):
    """送出文字訊息;超過 4096 字會自動分段"""
    cid = int(chat_id) if re.fullmatch(r"-?\d+", str(chat_id).strip()) else str(chat_id).strip()
    for i in range(0, len(text), TG_MAX):
        tg_api(token, "sendMessage", {"chat_id": cid, "text": text[i:i + TG_MAX], "disable_web_page_preview": True})


APPEARANCE = {"跟隨系統": "system", "淺色": "light", "深色": "dark"}

# ═══ 配色 ═══
ACCENT, ACCENT_HOVER = ("#4f46e5", "#6366f1"), ("#4338ca", "#4f46e5")
LINE_GREEN, TG_BLUE = "#06c755", "#229ed9"
CARD, BORDER = ("#ffffff", "#262b36"), ("#e5e7eb", "#343a48")
HEADER_BG = ("#ffffff", "#1b1f2a")
GHOST = dict(fg_color=("gray80", "gray28"), hover_color=("gray70", "gray38"), text_color=("gray15", "gray90"))
PILL_OFF = (("gray85", "gray25"), ("gray45", "gray60"))   # (底色, 文字色)
PILL_ON = (("#d1fae5", "#064e3b"), ("#047857", "#6ee7b7"))


# ═══ 主視窗 ═══
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("RAG 文件問答 · LINE / Telegram 推播")
        self.geometry("1220x800")
        self.minsize(980, 640)

        self.rag = RAG()
        self.records = []
        self.ui_q = queue.Queue()
        self.busy, self.asking = 0, False
        self.pills = {}
        self.skey = {v[0]: k for k, v in STRATEGIES.items()}  # 顯示名稱 → 策略代碼

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self._build_header()
        self._build_sidebar()
        self._build_main()
        self._build_status()
        self._apply_tags()
        self.after(80, self._poll)

        self.set_pill("groq", bool(GROQ_KEY))
        self.set_pill("line", bool(LINE_TOKEN))
        self.set_pill("tg", bool(TG_TOKEN and TG_CHAT_ID))

        self.chat_add("系統", "歡迎使用！\n"
                      "1. 左側「AI 設定」輸入 Groq API Key 並按「套用」\n"
                      "2. 點「選擇文件」載入 PDF / DOCX，選擇檢索策略\n"
                      "3. 在下方輸入問題\n"
                      "4.（選用）「推播通知」分頁可設定 LINE 與 Telegram，把回答自動或手動推播出去", "meta")
        self.run_bg(get_core, lambda _: self.set_status("✓ 嵌入模型就緒，可以載入文件"),
                    "載入嵌入模型中（首次需下載，請稍候）…")
        if GROQ_KEY:
            self.after(300, self.apply_key)

    # ── 執行緒與 UI 佇列(背景工作不直接碰 UI)──
    def ui(self, fn, *args):
        self.ui_q.put((fn, args))

    def _poll(self):
        try:
            while True:
                fn, args = self.ui_q.get_nowait()
                try: fn(*args)
                except Exception as e: print("UI error:", e)
        except queue.Empty:
            pass
        self.after(80, self._poll)

    def run_bg(self, work, done=None, msg="", on_error=None, final=None):
        self.begin(msg)

        def target():
            try: res, err = work(), None
            except Exception as e: res, err = None, e
            self.ui(self._finish, done, res, err, on_error, final)
        threading.Thread(target=target, daemon=True).start()

    def _finish(self, done, res, err, on_error, final):
        self.end()
        if final: final()
        if err is not None:
            self.set_status(f"✗ {type(err).__name__}: {err}")
            if on_error: on_error(err)
        elif done:
            done(res)

    def begin(self, msg=""):
        self.busy += 1
        if msg: self.set_status(msg)
        if self.busy == 1:
            self.pbar.grid(row=0, column=1, padx=12, pady=6)
            self.pbar.start()

    def end(self):
        self.busy = max(0, self.busy - 1)
        if self.busy == 0:
            self.pbar.stop()
            self.pbar.grid_remove()

    def set_status(self, text):
        self.status.configure(text=text)

    # ── 小工具:卡片與元件 ──
    def _card(self, parent, title, color=None):
        card = ctk.CTkFrame(parent, corner_radius=14, fg_color=CARD, border_width=1, border_color=BORDER)
        card.pack(fill="x", padx=4, pady=(0, 10))
        kw = {"text_color": color} if color else {}
        ctk.CTkLabel(card, text=title, anchor="w", font=F(14, "bold"), **kw).pack(fill="x", padx=14, pady=(12, 2))
        return card

    def _note(self, parent, text, size=12, pady=(4, 0)):
        lb = ctk.CTkLabel(parent, text=text, anchor="w", justify="left", wraplength=262,
                          font=F(size), text_color=("gray40", "gray60"))
        lb.pack(fill="x", padx=14, pady=pady)
        return lb

    def _btn(self, parent, text, cmd, pad=(8, 0), **kw):
        kw.setdefault("fg_color", ACCENT); kw.setdefault("hover_color", ACCENT_HOVER)
        b = ctk.CTkButton(parent, text=text, command=cmd, height=34, corner_radius=10, font=F(13), **kw)
        b.pack(fill="x", padx=14, pady=pad)
        return b

    def _secret(self, parent, placeholder):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=(6, 0))
        row.grid_columnconfigure(0, weight=1)
        e = ctk.CTkEntry(row, show="•", placeholder_text=placeholder, font=F(13), height=34, corner_radius=10)
        e.grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(row, text="👁", width=34, height=34, corner_radius=10, font=F(13), **GHOST,
                      command=lambda: e.configure(show="" if e.cget("show") else "•")).grid(row=0, column=1, padx=(6, 0))
        return e

    def _entry(self, parent, placeholder):
        e = ctk.CTkEntry(parent, placeholder_text=placeholder, font=F(13), height=34, corner_radius=10)
        e.pack(fill="x", padx=14, pady=(6, 0))
        return e

    # ── 建立介面 ──
    def _build_header(self):
        bar = ctk.CTkFrame(self, corner_radius=0, height=64, fg_color=HEADER_BG)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        bar.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(bar, text="📚", width=44, height=44, corner_radius=12, fg_color=ACCENT,
                     text_color="white", font=F(22)).grid(row=0, column=0, rowspan=2, padx=(16, 10), pady=10)
        ctk.CTkLabel(bar, text="RAG 文件問答", anchor="w", font=F(18, "bold")).grid(row=0, column=1, sticky="sw", pady=(10, 0))
        ctk.CTkLabel(bar, text="多策略檢索 · Groq 生成 · LINE / Telegram 推播", anchor="w", font=F(12),
                     text_color=("gray40", "gray60")).grid(row=1, column=1, sticky="nw", pady=(0, 10))

        pf = ctk.CTkFrame(bar, fg_color="transparent")
        pf.grid(row=0, column=2, rowspan=2, padx=8)
        for key, name in (("groq", "Groq"), ("line", "LINE"), ("tg", "Telegram")):
            pill = ctk.CTkLabel(pf, text=f"  ● {name}  ", corner_radius=12, height=26, font=F(12),
                                fg_color=PILL_OFF[0], text_color=PILL_OFF[1])
            pill.pack(side="left", padx=3)
            self.pills[key] = (pill, name)

        ap = ctk.CTkOptionMenu(bar, values=list(APPEARANCE), width=110, height=30, corner_radius=10,
                               font=F(12), dropdown_font=F(12), fg_color=ACCENT, button_color=ACCENT_HOVER,
                               button_hover_color=ACCENT_HOVER, command=self.on_appearance)
        ap.set("跟隨系統")
        ap.grid(row=0, column=3, rowspan=2, padx=(4, 16))

    def set_pill(self, key, ok):
        pill, name = self.pills[key]
        fg, tc = PILL_ON if ok else PILL_OFF
        pill.configure(fg_color=fg, text_color=tc)

    def _build_sidebar(self):
        self.side = ctk.CTkTabview(self, width=318, corner_radius=14, segmented_button_selected_color=ACCENT,
                                   segmented_button_selected_hover_color=ACCENT_HOVER)
        self.side.grid(row=1, column=0, sticky="nsew", padx=(12, 4), pady=12)
        try: self.side._segmented_button.configure(font=F(13, "bold"))
        except Exception: pass
        t1, t2 = self.side.add("AI 設定"), self.side.add("推播通知")
        for t in (t1, t2):
            t.grid_rowconfigure(0, weight=1)
            t.grid_columnconfigure(0, weight=1)
        s1 = ctk.CTkScrollableFrame(t1, fg_color="transparent"); s1.grid(row=0, column=0, sticky="nsew")
        s2 = ctk.CTkScrollableFrame(t2, fg_color="transparent"); s2.grid(row=0, column=0, sticky="nsew")

        # --- AI 設定 ---
        c = self._card(s1, "🔑 Groq API")
        self.key_entry = self._secret(c, "gsk_…")
        self.key_entry.bind("<Return>", lambda e: self.apply_key())
        self._btn(c, "套用並驗證", self.apply_key)
        self.key_status = self._note(c, "✓ 使用環境變數 GROQ_API_KEY" if GROQ_KEY else "⚠ 尚未設定", pady=(4, 0))
        ctk.CTkLabel(c, text="模型", anchor="w", font=F(12, "bold")).pack(fill="x", padx=14, pady=(8, 0))
        self.model_box = ctk.CTkComboBox(c, values=MODELS, font=F(13), dropdown_font=F(13), height=34, corner_radius=10)
        self.model_box.set(MODELS[0])
        self.model_box.pack(fill="x", padx=14, pady=(4, 14))

        c = self._card(s1, "📄 文件")
        self._btn(c, "選擇文件（PDF / DOCX）", self.pick_file, pad=(6, 0))
        self.file_status = self._note(c, "尚未載入文件", pady=(4, 14))

        c = self._card(s1, "🔍 檢索")
        self.strategy_menu = ctk.CTkOptionMenu(c, values=[v[0] for v in STRATEGIES.values()], command=self.on_strategy,
                                               font=F(13), dropdown_font=F(13), height=34, corner_radius=10,
                                               fg_color=ACCENT, button_color=ACCENT_HOVER, button_hover_color=ACCENT_HOVER)
        self.strategy_menu.set(STRATEGIES["hybrid"][0])
        self.strategy_menu.pack(fill="x", padx=14, pady=(6, 0))
        self.desc = self._note(c, STRATEGIES["hybrid"][1])
        self.k_label = ctk.CTkLabel(c, text="片段數量 Top-K：4", anchor="w", font=F(12, "bold"))
        self.k_label.pack(fill="x", padx=14, pady=(8, 0))
        self.topk = ctk.CTkSlider(c, from_=1, to=10, number_of_steps=9, command=self.on_k,
                                  button_color=ACCENT, button_hover_color=ACCENT_HOVER, progress_color=ACCENT)
        self.topk.set(4)
        self.topk.pack(fill="x", padx=14, pady=(4, 14))

        # --- 推播通知 ---
        c = self._card(s2, "💚 LINE", LINE_GREEN)
        self.line_entry = self._secret(c, "Channel Access Token")
        self._btn(c, "驗證 Token", self.verify_line_click, fg_color=LINE_GREEN, hover_color="#05a847")
        self.line_status = self._note(c, "✓ 使用環境變數 LINE_CHANNEL_ACCESS_TOKEN" if LINE_TOKEN else "⚠ 尚未設定")
        self._note(c, f"為「廣播」：會發給所有加入官方帳號的好友並計入每月額度；上限 {LINE_MAX} 字，超過自動截斷。",
                   size=11, pady=(2, 14))

        c = self._card(s2, "💙 Telegram", TG_BLUE)
        self.tg_token_entry = self._secret(c, "Bot Token（@BotFather 取得）")
        self.tg_chat_entry = self._entry(c, "Your Chat ID（例：123456789）")
        if TG_CHAT_ID: self.tg_chat_entry.insert(0, TG_CHAT_ID)
        row = ctk.CTkFrame(c, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=(8, 0))
        row.grid_columnconfigure((0, 1), weight=1, uniform="tg")
        for i, (txt, cmd) in enumerate((("偵測 Chat ID", self.detect_tg_click), ("驗證 Bot", self.verify_tg_click))):
            ctk.CTkButton(row, text=txt, command=cmd, height=34, corner_radius=10, font=F(13), fg_color=TG_BLUE,
                          hover_color="#1b84b8").grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 4, 4 if i == 0 else 0))
        self._btn(c, "發送測試訊息", self.test_tg_click, pad=(6, 0), **GHOST)
        self.tg_status = self._note(c, "✓ 使用環境變數 TELEGRAM_BOT_TOKEN" if TG_TOKEN else "⚠ 尚未設定")
        self._note(c, "步驟：① 在 Telegram 找 @BotFather → /newbot 取得 Token　② 對你的 Bot 傳一則訊息（/start）"
                      "　③ 按「偵測 Chat ID」自動填入。單則上限 4096 字。", size=11, pady=(2, 14))

        c = self._card(s2, "📤 推播方式")
        self.auto_line = ctk.CTkCheckBox(c, text="回答後自動推播到 LINE", font=F(12), checkbox_height=20, checkbox_width=20,
                                         fg_color=LINE_GREEN, hover_color="#05a847")
        self.auto_line.pack(anchor="w", padx=14, pady=(8, 0))
        self.auto_tg = ctk.CTkCheckBox(c, text="回答後自動推播到 Telegram", font=F(12), checkbox_height=20, checkbox_width=20,
                                       fg_color=TG_BLUE, hover_color="#1b84b8")
        self.auto_tg.pack(anchor="w", padx=14, pady=(8, 0))
        self._btn(c, "推播最近一則回答…", self.push_dialog, pad=(10, 14))

    def _build_main(self):
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=1, column=1, sticky="nsew", padx=(4, 12), pady=12)
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=1)

        self.tabs = ctk.CTkTabview(main, corner_radius=14, segmented_button_selected_color=ACCENT,
                                   segmented_button_selected_hover_color=ACCENT_HOVER)
        self.tabs.grid(row=0, column=0, sticky="nsew")
        try: self.tabs._segmented_button.configure(font=F(13, "bold"))
        except Exception: pass
        t1, t2 = self.tabs.add("💬 對話"), self.tabs.add("📑 檢索片段")
        for t in (t1, t2):
            t.grid_rowconfigure(0, weight=1)
            t.grid_columnconfigure(0, weight=1)

        self.chat = ctk.CTkTextbox(t1, wrap="word", font=F(14), state="disabled", corner_radius=10)
        self.chat.grid(row=0, column=0, sticky="nsew")
        self.src_box = ctk.CTkTextbox(t2, wrap="word", font=F(12), state="disabled", corner_radius=10)
        self.src_box.grid(row=0, column=0, sticky="nsew")

        row = ctk.CTkFrame(main, fg_color="transparent")
        row.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        row.grid_columnconfigure(0, weight=1)
        self.entry = ctk.CTkEntry(row, placeholder_text="輸入問題，Enter 送出", height=44, corner_radius=22, font=F(14))
        self.entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.entry.bind("<Return>", self.ask)
        self.send_btn = ctk.CTkButton(row, text="送出 ➤", width=96, height=44, corner_radius=22, font=F(14, "bold"),
                                      fg_color=ACCENT, hover_color=ACCENT_HOVER, command=self.ask)
        self.send_btn.grid(row=0, column=1)

        tools = ctk.CTkFrame(main, fg_color="transparent")
        tools.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self.with_src = ctk.CTkCheckBox(tools, text="Word 包含參考片段", font=F(12), checkbox_height=20, checkbox_width=20,
                                        fg_color=ACCENT, hover_color=ACCENT_HOVER)
        self.with_src.select()
        self.with_src.pack(side="left")
        for txt, cmd, kw in (("清除對話", self.clear_chat, GHOST), ("匯出 CSV", self.save_csv, {}),
                             ("匯出 Word", self.save_docx, {}), ("📤 推播", self.push_dialog, {})):
            kw = dict(kw) or dict(fg_color=ACCENT, hover_color=ACCENT_HOVER)
            ctk.CTkButton(tools, text=txt, width=92, height=32, corner_radius=10, font=F(12), command=cmd, **kw
                          ).pack(side="right", padx=(6, 0))

    def _build_status(self):
        bar = ctk.CTkFrame(self, height=32, corner_radius=0, fg_color=HEADER_BG)
        bar.grid(row=2, column=0, columnspan=2, sticky="ew")
        bar.grid_columnconfigure(0, weight=1)
        self.status = ctk.CTkLabel(bar, text="就緒", anchor="w", font=F(12), text_color=("gray35", "gray65"))
        self.status.grid(row=0, column=0, sticky="ew", padx=14, pady=4)
        self.pbar = ctk.CTkProgressBar(bar, mode="indeterminate", width=160, progress_color=ACCENT)

    # ── 顯示 ──
    def _apply_tags(self):
        dark = ctk.get_appearance_mode() == "Dark"
        t = self.chat._textbox
        pad = dict(lmargin1=12, lmargin2=12, rmargin=12)
        t.tag_configure("user_h", foreground="#34d399" if dark else "#047857", font=(FONT, 11, "bold"), spacing1=12, lmargin1=4)
        t.tag_configure("bot_h", foreground="#a5b4fc" if dark else "#4338ca", font=(FONT, 11, "bold"), spacing1=12, lmargin1=4)
        t.tag_configure("sys_h", foreground="#9ca3af", font=(FONT, 11, "bold"), spacing1=12, lmargin1=4)
        t.tag_configure("user_b", background="#064e3b" if dark else "#ecfdf5", spacing1=3, spacing3=3, **pad)
        t.tag_configure("bot_b", background="#1e1b4b" if dark else "#eef2ff", spacing1=3, spacing3=3, **pad)
        t.tag_configure("sys_b", foreground="#9ca3af", spacing1=3, spacing3=3, **pad)
        t.tag_configure("meta", foreground="#9ca3af", font=(FONT, 10), **pad)

    def on_appearance(self, label):
        ctk.set_appearance_mode(APPEARANCE[label])
        self.after(80, self._apply_tags)

    def chat_add(self, who, text, tag="bot", meta=""):
        pre = {"user": "user", "bot": "bot"}.get(tag, "sys")
        tb = self.chat
        tb.configure(state="normal")
        tb.insert("end", f"{who}\n", f"{pre}_h")
        tb.insert("end", text.strip() + "\n", f"{pre}_b")
        if meta: tb.insert("end", meta + "\n", "meta")
        tb.configure(state="disabled")
        tb.see("end")

    def set_src(self, text):
        self.src_box.configure(state="normal")
        self.src_box.delete("1.0", "end")
        self.src_box.insert("1.0", text)
        self.src_box.configure(state="disabled")

    # ── 事件 ──
    def on_strategy(self, label):
        self.desc.configure(text=STRATEGIES[self.skey[label]][1])

    def on_k(self, v):
        self.k_label.configure(text=f"片段數量 Top-K：{int(round(v))}")

    def apply_key(self):
        key = self.key_entry.get().strip() or GROQ_KEY
        self.rag.set_key(key)
        if not key:
            self.key_status.configure(text="⚠ 未設定 Key")
            self.set_pill("groq", False)
            return

        def done(ms):
            if not ms:
                self.key_status.configure(text="✗ Key 無效或無法取得模型")
                self.set_pill("groq", False)
                return
            cur = self.model_box.get()
            self.model_box.configure(values=ms)
            self.model_box.set(cur if cur in ms else (MODELS[0] if MODELS[0] in ms else ms[0]))
            self.key_status.configure(text=f"✓ Key 有效 · {len(ms)} 個模型")
            self.set_pill("groq", True)
            self.set_status("✓ Key 已套用")

        self.run_bg(self.rag.list_models, done, "驗證 Key…")

    def pick_file(self):
        path = filedialog.askopenfilename(title="選擇文件", filetypes=[
            ("PDF / DOCX", "*.pdf *.docx"), ("PDF", "*.pdf"), ("Word", "*.docx")])
        if not path: return
        self.file_status.configure(text="載入中…")

        def done(msg):
            self.file_status.configure(text=msg)
            self.set_status(msg.splitlines()[0])

        self.run_bg(lambda: self.rag.load(path), done, "載入文件中…")

    def ask(self, event=None):
        if self.asking: return
        q = self.entry.get().strip()
        if not q: return
        if not self.rag.chunks:
            self.chat_add("系統", "請先載入 PDF 或 DOCX 文件。", "meta")
            return
        self.entry.delete(0, "end")
        self.chat_add("你", q, "user")
        strategy = self.skey[self.strategy_menu.get()]
        k, model = int(round(self.topk.get())), self.model_box.get().strip()
        self.asking = True
        self.send_btn.configure(state="disabled")

        def done(res):
            ans, src = res
            body, meta = split_meta(ans)
            self.chat_add("助理", clean_md(body), "bot", meta)
            self.set_src(src)
            self.records.append({
                "時間": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "文件": self.rag.name, "問題": q,
                "回答": body, "策略": STRATEGIES[strategy][0], "模型": self.rag.model,
                "參考片段": src.split("─" * 40, 1)[-1].strip()})
            self.set_status("✓ 完成")
            warn = []
            if self.auto_line.get():
                token = self.line_token()
                if token: self.send_line(token, build_push_text(q, body, LINE_MAX))
                else: warn.append("LINE Token")
            if self.auto_tg.get():
                token, chat = self.tg_token(), self.tg_chat()
                if token and chat: self.send_tg(token, chat, build_push_text(q, body, TG_MAX))
                else: warn.append("Telegram Token / Chat ID")
            if warn: self.set_status(f"⚠ 已勾選自動推播，但尚未設定 {'、'.join(warn)}")

        def final():
            self.asking = False
            self.send_btn.configure(state="normal")

        self.run_bg(lambda: self.rag.answer(q, strategy, k, model), done, "檢索與生成中…",
                    on_error=lambda e: self.chat_add("系統", f"✗ {type(e).__name__}: {e}", "meta"), final=final)

    # ── LINE 推播 ──
    def line_token(self):
        return self.line_entry.get().strip() or LINE_TOKEN

    def verify_line_click(self):
        token = self.line_token()
        if not token:
            self.line_status.configure(text="⚠ 請先貼上 Token")
            return

        def done(name):
            self.line_status.configure(text=f"✓ Token 有效 · 官方帳號：{name}")
            self.set_pill("line", True)
            self.set_status("✓ LINE Token 已驗證")

        def fail(e):
            self.line_status.configure(text="✗ Token 無效或無法連線")
            self.set_pill("line", False)

        self.run_bg(lambda: verify_line_token(token), done, "驗證 LINE Token…", on_error=fail)

    def send_line(self, token, text):
        self.run_bg(lambda: send_line_broadcast(token, text),
                    lambda _: self.set_status("✓ 已推播到 LINE"), "推播到 LINE…",
                    on_error=lambda e: messagebox.showerror("LINE 推播失敗", f"{type(e).__name__}: {str(e)[:400]}"))

    # ── Telegram 推播 ──
    def tg_token(self):
        return self.tg_token_entry.get().strip() or TG_TOKEN

    def tg_chat(self):
        return self.tg_chat_entry.get().strip() or TG_CHAT_ID

    def verify_tg_click(self):
        token = self.tg_token()
        if not token:
            self.tg_status.configure(text="⚠ 請先貼上 Bot Token")
            return

        def done(name):
            self.tg_status.configure(text=f"✓ Bot 有效 · {name}")
            self.set_pill("tg", bool(self.tg_chat()))
            self.set_status("✓ Telegram Bot 已驗證")

        def fail(e):
            self.tg_status.configure(text=f"✗ {e}")
            self.set_pill("tg", False)

        self.run_bg(lambda: verify_tg_token(token), done, "驗證 Telegram Bot…", on_error=fail)

    def detect_tg_click(self):
        token = self.tg_token()
        if not token:
            self.tg_status.configure(text="⚠ 請先貼上 Bot Token")
            return

        def done(res):
            if not res:
                self.tg_status.configure(text="✗ 找不到對話：請先對你的 Bot 傳一則訊息（/start）後再按一次")
                return
            cid, name = res
            self.tg_chat_entry.delete(0, "end")
            self.tg_chat_entry.insert(0, str(cid))
            self.tg_status.configure(text=f"✓ 已填入 Chat ID：{cid}" + (f"（{name}）" if name else ""))
            self.set_pill("tg", True)
            self.set_status("✓ 已偵測 Telegram Chat ID")

        self.run_bg(lambda: detect_tg_chat(token), done, "偵測 Chat ID…",
                    on_error=lambda e: self.tg_status.configure(text=f"✗ {e}"))

    def test_tg_click(self):
        token, chat = self.tg_token(), self.tg_chat()
        if not (token and chat):
            self.tg_status.configure(text="⚠ 請先填入 Bot Token 與 Chat ID")
            return

        def done(_):
            self.tg_status.configure(text="✓ 測試訊息已送出，請到 Telegram 查看")
            self.set_pill("tg", True)
            self.set_status("✓ 已發送 Telegram 測試訊息")

        self.run_bg(lambda: send_telegram(token, chat, f"✅ RAG 問答系統連線測試成功\n{datetime.now():%Y-%m-%d %H:%M:%S}"),
                    done, "發送測試訊息…", on_error=lambda e: self.tg_status.configure(text=f"✗ {e}"))

    def send_tg(self, token, chat, text):
        self.run_bg(lambda: send_telegram(token, chat, text),
                    lambda _: self.set_status("✓ 已推播到 Telegram"), "推播到 Telegram…",
                    on_error=lambda e: messagebox.showerror("Telegram 推播失敗", f"{type(e).__name__}: {str(e)[:400]}"))

    # ── 手動推播對話框(可同時選 LINE / Telegram)──
    def push_dialog(self):
        if not self.records:
            messagebox.showinfo("提示", "目前沒有問答紀錄可推播")
            return
        line_tok, tg_tok, tg_chat = self.line_token(), self.tg_token(), self.tg_chat()
        line_ok, tg_ok = bool(line_tok), bool(tg_tok and tg_chat)
        if not (line_ok or tg_ok):
            messagebox.showwarning("推播", "請先到「推播通知」分頁設定 LINE 或 Telegram")
            return
        r = self.records[-1]

        dlg = ctk.CTkToplevel(self)
        dlg.title("推播最近一則回答")
        dlg.geometry("560x500")
        dlg.minsize(440, 380)
        dlg.transient(self)
        dlg.grid_columnconfigure(0, weight=1)
        dlg.grid_rowconfigure(2, weight=1)

        targets = ctk.CTkFrame(dlg, fg_color="transparent")
        targets.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 4))
        ctk.CTkLabel(targets, text="推播到：", font=F(13, "bold")).pack(side="left")
        v_line, v_tg = ctk.BooleanVar(value=line_ok), ctk.BooleanVar(value=tg_ok)
        cb_line = ctk.CTkCheckBox(targets, text="LINE", variable=v_line, font=F(13), fg_color=LINE_GREEN, hover_color="#05a847",
                                  state="normal" if line_ok else "disabled", checkbox_height=20, checkbox_width=20)
        cb_tg = ctk.CTkCheckBox(targets, text="Telegram", variable=v_tg, font=F(13), fg_color=TG_BLUE, hover_color="#1b84b8",
                                state="normal" if tg_ok else "disabled", checkbox_height=20, checkbox_width=20)
        cb_line.pack(side="left", padx=(12, 0)); cb_tg.pack(side="left", padx=(12, 0))

        ctk.CTkLabel(dlg, text="LINE 為廣播給所有好友；可在下方編輯後再送出。", anchor="w", font=F(12),
                     text_color=("gray40", "gray60")).grid(row=1, column=0, sticky="ew", padx=16)
        tb = ctk.CTkTextbox(dlg, wrap="word", font=F(13), corner_radius=10)
        tb.grid(row=2, column=0, sticky="nsew", padx=16, pady=8)
        tb.insert("1.0", build_push_text(r["問題"], r["回答"], LINE_MAX if (line_ok and not tg_ok) or v_line.get() else TG_MAX))

        bottom = ctk.CTkFrame(dlg, fg_color="transparent")
        bottom.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 14))
        bottom.grid_columnconfigure(0, weight=1)
        counter = ctk.CTkLabel(bottom, text="", anchor="w", font=F(12))
        counter.grid(row=0, column=0, sticky="w")
        send_btn = ctk.CTkButton(bottom, text="送出推播", width=100, height=34, corner_radius=10, font=F(13, "bold"),
                                 fg_color=ACCENT, hover_color=ACCENT_HOVER)
        send_btn.grid(row=0, column=2, padx=(8, 0))
        ctk.CTkButton(bottom, text="取消", width=80, height=34, corner_radius=10, font=F(13), **GHOST,
                      command=dlg.destroy).grid(row=0, column=1, padx=(8, 0))

        def limit():
            ls = ([("LINE", LINE_MAX)] if v_line.get() else []) + ([("Telegram", TG_MAX)] if v_tg.get() else [])
            return min(ls, key=lambda x: x[1]) if ls else None

        def refresh(_=None):
            n, lim = len(tb.get("1.0", "end-1c").strip()), limit()
            if lim is None:
                counter.configure(text="請至少選一個推播目標", text_color="#ef4444")
                send_btn.configure(state="disabled")
                return
            ok = 0 < n <= lim[1]
            counter.configure(text=f"{n} / {lim[1]} 字" + ("" if n <= lim[1] else f"（超過 {lim[0]} 上限）"),
                              text_color=("gray40", "gray60") if ok or n == 0 else "#ef4444")
            send_btn.configure(state="normal" if ok else "disabled")

        def go():
            text, lim = tb.get("1.0", "end-1c").strip(), limit()
            if lim is None or not (0 < len(text) <= lim[1]): return
            to_line, to_tg = v_line.get(), v_tg.get()
            dlg.destroy()
            if to_line: self.send_line(line_tok, text)
            if to_tg: self.send_tg(tg_tok, tg_chat, text)

        send_btn.configure(command=go)
        cb_line.configure(command=refresh); cb_tg.configure(command=refresh)
        tb.bind("<KeyRelease>", refresh)
        refresh()

        def modal():
            try:
                dlg.grab_set()
                dlg.focus()
            except Exception:
                pass
        dlg.after(200, modal)

    def clear_chat(self):
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        self.set_src("")
        self.records.clear()
        self.set_status("已清除對話")

    def save_docx(self):
        if not self.records:
            messagebox.showinfo("提示", "目前沒有問答紀錄可匯出")
            return
        path = filedialog.asksaveasfilename(defaultextension=".docx", filetypes=[("Word", "*.docx")],
                                            initialfile=f"RAG問答紀錄_{datetime.now():%Y%m%d_%H%M%S}.docx")
        if not path: return
        try:
            export_docx(self.records, path, bool(self.with_src.get()))
            self.set_status(f"✓ 已匯出 {path}")
        except Exception as e:
            messagebox.showerror("匯出失敗", f"{type(e).__name__}: {e}")

    def save_csv(self):
        if not self.records:
            messagebox.showinfo("提示", "目前沒有問答紀錄可匯出")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                            initialfile=f"RAG問答紀錄_{datetime.now():%Y%m%d_%H%M%S}.csv")
        if not path: return
        try:
            export_csv(self.records, path)
            self.set_status(f"✓ 已匯出 {path}")
        except Exception as e:
            messagebox.showerror("匯出失敗", f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    ctk.set_appearance_mode("system")
    ctk.set_default_color_theme("blue")
    App().mainloop()
