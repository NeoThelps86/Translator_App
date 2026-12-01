"""
Hanzi Draw - handwrite Chinese with your mouse.

Features
  * Draw characters (Traditional or Simplified mode) on a canvas
  * Handwriting recognition (Google Input Tools handwriting endpoint) with candidate list
  * Build up words / phrases / sentences one character at a time
  * Mandarin pinyin (pypinyin) + Cantonese Jyutping (ToJyutping)
  * English meaning per character (CC-CEDICT, downloaded once and cached)
  * English translation of whole phrases / sentences (Google Translate via deep-translator,
    with a CC-CEDICT word-by-word fallback if offline)
  * Audio in Cantonese (zh-HK) and Mandarin (zh-CN) using Microsoft Edge neural voices (edge-tts)

Needs an internet connection for recognition, translation and audio.
Run:  pip install -r requirements.txt   then   python main.py
"""
import asyncio
import ctypes
import hashlib
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import webbrowser
import zipfile
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from tkinter import ttk, messagebox, filedialog

import requests

from opencc import OpenCC                      # Simplified <-> Traditional
from pypinyin import pinyin, Style             # Mandarin pinyin
import ToJyutping                              # Cantonese Jyutping

try:
    import edge_tts
    AUDIO_OK = True
except Exception as _e:                        # audio is optional
    AUDIO_OK = False
    AUDIO_ERR = str(_e)

try:                                           # word-frequency data: used to rank "most common" first
    import jieba
    jieba.setLogLevel(60)
    FREQ_OK = True
except Exception:
    FREQ_OK = False

try:                                           # clipboard / file images
    from PIL import Image, ImageGrab, ImageTk
    PIL_OK = True
except Exception:
    PIL_OK = False

try:
    from deep_translator import GoogleTranslator
    TRANSLATE_OK = True
except Exception:
    TRANSLATE_OK = False

# --------------------------------------------------------------------------- config
APP_DIR = os.path.join(os.path.expanduser("~"), ".hanzi_draw")
AUDIO_DIR = os.path.join(APP_DIR, "audio")
CEDICT_PATH = os.path.join(APP_DIR, "cedict_ts.u8")
HISTORY_PATH = os.path.join(APP_DIR, "history.json")
MAX_HISTORY = 200
CEDICT_URL = "https://www.mdbg.net/chinese/export/cedict/cedict_1_0_ts_utf-8_mdbg.zip"
HANDWRITING_URL = "https://inputtools.google.com/request"
VOICES = {"yue": "zh-HK-HiuMaanNeural", "cmn": "zh-CN-XiaoxiaoNeural"}
# Speaking speed relative to normal. More negative = slower. Change these to taste.
RATES = {"yue": "-40%", "cmn": "-15%"}
os.makedirs(AUDIO_DIR, exist_ok=True)


def resource_path(name):
    """Path to a bundled file, both when run from PyCharm and from the PyInstaller .exe."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)

S2T, T2S = OpenCC("s2t"), OpenCC("t2s")

_sys = platform.system()
CJK_FONT = {"Windows": "Microsoft YaHei", "Darwin": "PingFang SC"}.get(_sys, "Noto Sans CJK SC")


# --------------------------------------------------------------------------- dictionary
class Cedict:
    """Minimal CC-CEDICT loader: maps a word (trad or simp) -> list of (pinyin, [definitions])."""

    LINE = re.compile(r"^(\S+) (\S+) \[(.*?)\] /(.*)/\s*$")

    SKIP = re.compile(r"(variant|old variant|surname|see |also written|CL:|abbr\. for|erhua)", re.I)
    STOP = {"to", "a", "an", "the", "of", "be", "is", "are", "in", "on", "for", "and", "or",
            "sb", "sth", "s", "oneself", "with", "at", "by"}

    def __init__(self):
        self.d = {}
        self.entries = []      # (traditional, simplified, [definitions])
        self.tok = {}          # stemmed English token -> [entry ids]
        self.ready = False

    @staticmethod
    def stem(t):
        if len(t) > 4:
            for suf in ("ing", "ed", "es", "s"):
                if t.endswith(suf) and len(t) - len(suf) >= 3 and not (suf == "s" and t.endswith("ss")):
                    t = t[:-len(suf)]
                    break
        if len(t) > 3 and t.endswith("e"):
            t = t[:-1]
        if len(t) > 3 and t[-1] == t[-2] and t[-1] not in "aeiouls":
            t = t[:-1]
        return t

    @classmethod
    def tokens(cls, text):
        text = re.sub(r"\(.*?\)", " ", text.lower())
        text = re.sub(r"'s\b", "", text)
        return [cls.stem(t) for t in re.findall(r"[a-z]+", text) if t not in cls.STOP]

    @staticmethod
    def frequency(simp):
        if not FREQ_OK:
            return 0
        try:
            return jieba.dt.FREQ.get(simp, 0) or 0
        except Exception:
            return 0

    def search_english(self, query, limit=30, exact_only=False):
        """English word/phrase -> [(traditional, simplified, definitions)], most likely first.

        Score = how well a gloss matches (exact > contains all words > some words,
        earlier senses better) + word frequency (common words first) - small length penalty.
        """
        qs = self.tokens(query)
        if not qs:
            return []
        sets = [set(self.tok.get(t, ())) for t in qs]
        cand = set.intersection(*sets) if all(sets) else set()
        if not cand and not exact_only:
            cand = set().union(*sets)
        qset, scored = set(qs), []
        for eid in cand:
            trad, simp, dlist = self.entries[eid]
            best = 0
            for idx, dd in enumerate(dlist):
                if self.SKIP.search(dd):
                    continue
                toks = self.tokens(dd)
                if not toks:
                    continue
                if toks == qs:
                    sc = 150 - 10 * idx
                elif exact_only:
                    continue
                elif qset <= set(toks):
                    sc = 70 - 10 * idx - 3 * (len(toks) - len(qs))
                elif qset & set(toks):
                    sc = 25 - 10 * idx - 3 * len(toks)
                else:
                    continue
                best = max(best, sc, 5)
            if not best:
                continue
            total = best + 8 * math.log10(self.frequency(simp) + 1) - 1.5 * len(simp)
            scored.append((total, trad, simp, dlist))
        scored.sort(key=lambda x: -x[0])
        out, seen = [], set()
        for _, trad, simp, dlist in scored:
            if trad in seen:
                continue
            seen.add(trad)
            out.append((trad, simp, dlist))
            if len(out) >= limit:
                break
        return out

    def load(self):
        if not os.path.exists(CEDICT_PATH):
            r = requests.get(CEDICT_URL, timeout=60)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                name = [n for n in z.namelist() if n.endswith(".u8")][0]
                with open(CEDICT_PATH, "wb") as f:
                    f.write(z.read(name))
        with open(CEDICT_PATH, encoding="utf-8") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                m = self.LINE.match(line)
                if not m:
                    continue
                trad, simp, py, defs = m.groups()
                dlist = defs.split("/")
                entry = (py, dlist)
                eid = len(self.entries)
                self.entries.append((trad, simp, dlist))
                for word in {t for dd in dlist if not self.SKIP.search(dd) for t in self.tokens(dd)}:
                    self.tok.setdefault(word, []).append(eid)
                self.d.setdefault(trad, []).append(entry)
                if simp != trad:
                    self.d.setdefault(simp, []).append(entry)
        if FREQ_OK:
            jieba.dt.initialize()
        self.ready = True

    def meaning(self, word, max_entries=3):
        entries = self.d.get(word)
        if not entries:
            return ""
        # skip "variant of"/"surname" style entries when better ones exist
        good = [e for e in entries if not re.match(r"(variant|old variant|surname|see |CL:)", e[1][0])] or entries
        parts = []
        for py, defs in good[:max_entries]:
            parts.append("; ".join(defs[:3]))
        return " | ".join(parts)

    def gloss_segments(self, text):
        """Greedy longest-match segmentation -> 'word (meaning) word (meaning)'."""
        out, i = [], 0
        while i < len(text):
            for j in range(min(len(text), i + 6), i, -1):
                w = text[i:j]
                if w in self.d:
                    out.append(f"{w} ({self.meaning(w, 1).split(';')[0]})")
                    i = j
                    break
            else:
                out.append(text[i])
                i += 1
        return "  ".join(out)


CEDICT = Cedict()


# --------------------------------------------------------------------------- helpers
def _query_handwriting(strokes, width, height, itc, language):
    t0 = strokes[0][0][2]
    ink = [[[int(p[0]) for p in st], [int(p[1]) for p in st], [int(p[2] - t0) for p in st]]
           for st in strokes]
    payload = {
        "options": "enable_pre_space",
        "requests": [{
            "writing_guide": {"writing_area_width": width, "writing_area_height": height},
            "ink": ink,
            "language": language,
        }],
    }
    r = requests.post(HANDWRITING_URL, params={"itc": itc, "app": "translate"},
                      json=payload, timeout=10)
    r.raise_for_status()
    data = r.json()
    if data[0] != "SUCCESS":
        return []
    return data[1][0][1]


def recognise_ink(strokes, width, height, traditional):
    """strokes: list of strokes, each a list of (x, y, t_ms). Returns candidate strings.

    Traditional mode asks the Traditional recogniser first and then also the Simplified one
    (known to be reliable), converting every result to the chosen script and merging them.
    """
    attempts = []
    if traditional:
        attempts.append(("zh_TW-t-i0-handwrit", "zh_TW"))
    attempts.append(("zh-t-i0-handwrit", "zh"))

    conv = S2T if traditional else T2S
    seen, out, last_err = set(), [], None
    for itc, lang in attempts:
        try:
            cands = _query_handwriting(strokes, width, height, itc, lang)
        except Exception as ex:
            last_err = ex
            continue
        for c in cands:
            c = conv.convert(c)
            if c not in seen:
                seen.add(c)
                out.append(c)
    if not out and last_err:
        raise last_err
    return out


def analyse(text, traditional):
    """Return per-character info and whole-text pinyin / jyutping."""
    trad = S2T.convert(text)
    pys = [p[0] for p in pinyin(text, style=Style.TONE, errors=lambda run: [""] * len(run))]
    jps = {i: (j or "") for i, (_, j) in enumerate(ToJyutping.get_jyutping_list(trad))}
    rows = []
    for i, ch in enumerate(text):
        is_han = "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf"
        rows.append((ch, pys[i] if i < len(pys) else "", jps.get(i, "") if is_han else "",
                     CEDICT.meaning(ch) if CEDICT.ready and is_han else ""))
    return rows


HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
GT_URL = "https://translate.googleapis.com/translate_a/single"


def google_translate(text, sl, tl):
    """Google Translate (unofficial web endpoint, like translate.google.com).

    Returns {"main": most probable translation, "alts": [alternative translations],
             "dict": [(term, part of speech, [back-translations], score)]  (single words only)}.
    """
    text = text[:4500]
    params = [("client", "gtx"), ("sl", sl), ("tl", tl), ("dt", "t"), ("dt", "at"), ("dt", "bd")]
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        if len(text) <= 800:
            r = requests.get(GT_URL, params=params + [("q", text)], headers=headers, timeout=12)
        else:
            r = requests.post(GT_URL, params=params, data={"q": text}, headers=headers, timeout=20)
        r.raise_for_status()
        data = r.json()
        main = "".join(seg[0] for seg in (data[0] or []) if seg and seg[0])
        alts, terms = [], []
        try:                                                   # alternative translations
            at = data[5] or []
            if len(at) == 1:
                for alt in (at[0][2] or [])[1:]:
                    if alt and alt[0] and alt[0] != main and alt[0] not in alts:
                        alts.append(alt[0])
        except Exception:
            pass
        try:                                                   # word dictionary, most common first
            for block in (data[1] or []):
                for t in block[2] or []:
                    terms.append((t[0], block[0], t[1] or [], (t[3] if len(t) > 3 else 0) or 0))
            terms.sort(key=lambda x: -x[3])
        except Exception:
            terms = []
        if main:
            return {"main": main, "alts": alts, "dict": terms}
    except Exception:
        pass
    if TRANSLATE_OK:                                           # fallback: deep-translator
        try:
            main = GoogleTranslator(source=sl, target=tl).translate(text)
            if main:
                return {"main": main, "alts": [], "dict": []}
        except Exception:
            pass
    return None


def safe_translate(text, sl, tl):
    try:
        return google_translate(text, sl, tl)
    except Exception:
        return None


def segment_zh(text):
    """Split Chinese text into words / phrases (jieba if available, else longest dictionary match)."""
    if FREQ_OK:
        try:
            simp = T2S.convert(text)
            if len(simp) == len(text):                    # cut on simplified, map back to the original script
                out, i = [], 0
                for w in jieba.lcut(simp):
                    out.append(text[i:i + len(w)])
                    i += len(w)
                return out
            return jieba.lcut(text)
        except Exception:
            pass
    out, i = [], 0
    while i < len(text):
        for j in range(min(len(text), i + 6), i, -1):
            if j - i == 1 or text[i:j] in CEDICT.d:
                out.append(text[i:j])
                i = j
                break
    return out


def pinyin_of(text):
    return " ".join(p[0] for p in pinyin(text, style=Style.TONE,
                                         errors=lambda run: [""] * len(run)) if p[0])


def jyutping_of(text):
    try:
        return " ".join(j for _, j in ToJyutping.get_jyutping_list(S2T.convert(text)) if j)
    except Exception:
        return ""


def zh_phrase_rows(text, traditional):
    """Chinese -> English, phrase level. Returns (rows, main_translation).

    Row data order is (chinese, pinyin, jyutping, english). First the most probable translation of the
    whole text, then alternatives, then each multi-character word / phrase in it with its own meaning.
    """
    sl = "zh-TW" if traditional else "zh-CN"
    g = safe_translate(text, sl, "en")
    if g and g["main"]:
        main = g["main"]
    elif CEDICT.ready:
        main = "(offline word-by-word) " + CEDICT.gloss_segments(text)
    else:
        main = "(translation unavailable)"
    rows = [(text, pinyin_of(text), jyutping_of(text), "★ " + main)]
    if g:
        for alt in g["alts"][:4]:
            rows.append(("", "", "", "↳ " + alt))

    seen, segs = set(), []
    for w in segment_zh(text):
        if len(w) >= 2 and HAN_RE.search(w) and w != text and w not in seen:
            seen.add(w)
            segs.append(w)
    segs = segs[:15]
    if segs:
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(safe_translate, w, sl, "en") for w in segs]
            trans = [fu.result() for fu in futs]
        for w, gt in zip(segs, trans):
            best = gt["main"] if gt else ""
            dic = CEDICT.meaning(w, 2) if CEDICT.ready else ""
            if best and dic and best.lower() not in dic.lower():
                meaning = f"{best}  |  {dic}"
            else:
                meaning = best or dic
            rows.append((w, pinyin_of(w), jyutping_of(w), meaning))
    return rows, main


async def _tts(text, voice, rate, path):
    await edge_tts.Communicate(text, voice, rate=rate).save(path)


def play_audio(text, kind):
    text = S2T.convert(text) if kind == "yue" else text
    key = hashlib.md5(f"{kind}:{RATES[kind]}:{text}".encode()).hexdigest()
    path = os.path.join(AUDIO_DIR, key + ".mp3")
    if not os.path.exists(path):
        asyncio.run(_tts(text, VOICES[kind], RATES[kind], path))
    play_file(path)


def play_file(path):
    """Play an mp3 with no extra Python packages."""
    system = platform.system()
    if system == "Windows":                       # built-in Windows MCI player
        mci = ctypes.windll.winmm.mciSendStringW
        mci("close hanzi", None, 0, 0)
        mci(f'open "{path}" type mpegvideo alias hanzi', None, 0, 0)
        mci("play hanzi", None, 0, 0)
    elif system == "Darwin":
        subprocess.Popen(["afplay", path])
    else:
        for player in (["mpg123", "-q"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]):
            if shutil.which(player[0]):
                subprocess.Popen(player + [path])
                return
        raise RuntimeError("Install mpg123 or ffmpeg to play audio on Linux")


# --------------------------------------------------------------------------- GUI
# --------------------------------------------------------------------------- image OCR
_rapid = None


def ocr_online(img, traditional):
    """Fallback: free OCR.space API (demo key; set OCR_SPACE_KEY for your own, higher limits)."""
    img = img.convert("RGB")
    data, scale = b"", 1.0
    while True:                                           # free tier accepts files up to ~1 MB
        im = img if scale == 1.0 else img.resize((int(img.width * scale), int(img.height * scale)))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        data = buf.getvalue()
        if len(data) < 900_000 or scale < 0.2:
            break
        scale *= 0.75
    r = requests.post(
        "https://api.ocr.space/parse/image",
        files={"file": ("image.jpg", data, "image/jpeg")},
        data={"language": "cht" if traditional else "chs", "OCREngine": "2",
              "scale": "true", "isOverlayRequired": "false"},
        headers={"apikey": os.environ.get("OCR_SPACE_KEY", "helloworld")},
        timeout=90,
    )
    r.raise_for_status()
    j = r.json()
    if j.get("IsErroredOnProcessing"):
        msg = j.get("ErrorMessage")
        raise RuntimeError(" ".join(msg) if isinstance(msg, list) else str(msg or "OCR service error"))
    return "".join(p.get("ParsedText", "") for p in j.get("ParsedResults", []))


def run_ocr(img, traditional):
    """Prefer the offline RapidOCR engine if installed; otherwise use the online fallback."""
    global _rapid
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        RapidOCR = None
    if RapidOCR is not None:
        if _rapid is None:
            _rapid = RapidOCR()
        path = os.path.join(APP_DIR, "ocr_tmp.png")
        img.convert("RGB").save(path)
        result, _ = _rapid(path)
        return "".join(item[1] for item in result) if result else ""
    return ocr_online(img, traditional)


def clipboard_image():
    if not PIL_OK:
        return None
    try:
        im = ImageGrab.grabclipboard()
    except Exception:
        return None
    if isinstance(im, Image.Image):
        return im
    if isinstance(im, (list, tuple)):                     # files copied in Explorer / Finder
        for path in im:
            try:
                return Image.open(path)
            except Exception:
                continue
    return None


class ScrollFrame(ttk.Frame):
    """A vertically scrollable container; put widgets in .inner"""

    def __init__(self, parent):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0, yscrollincrement=20)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.inner = ttk.Frame(self.canvas)
        self.win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.vsb.grid(row=0, column=1, sticky="ns")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self.win, width=e.width))
        self.bind_all("<MouseWheel>", self._wheel, add="+")
        self.bind_all("<Button-4>", lambda e: self._wheel(e, -1), add="+")
        self.bind_all("<Button-5>", lambda e: self._wheel(e, 1), add="+")

    def _wheel(self, e, direction=None):
        try:
            w = self.winfo_containing(e.x_root, e.y_root)
        except Exception:
            return
        if w is None or not str(w).startswith(str(self)) or getattr(w, "_gridtable", False):
            return                                          # outside this panel, or over a table (scrolls itself)
        if self.inner.winfo_reqheight() <= self.canvas.winfo_height():
            return
        if direction is None:
            direction = (-1 if e.delta > 0 else 1)
        self.canvas.yview_scroll(direction * 3, "units")


class GridTable(ttk.Frame):
    """Scrollable table with grey grid lines between every cell (ttk.Treeview can't draw them).

    columns: [(key, title, width)] in data order; display: keys in the order shown.
    Offers a Treeview-like subset: insert / clear / get_children / selection / selection_set /
    item / identify_row / bind.
    """
    GRID = "#b0b0b0"
    HEAD_BG = "#ececec"
    SEL_BG = "#cfe3ff"
    PAD = 6
    ACTION_W = 36                       # width of the optional red delete-button column
    DEL_RED = "#d93025"

    def __init__(self, parent, columns, display=None, rows_visible=6, multi=False,
                 proportional=False, req_width=None, menu_items=None, row_action=None):
        super().__init__(parent)
        self.cols = {k: (t, w) for k, t, w in columns}
        self.order = list(display or [k for k, _, _ in columns])
        self.multi = multi
        self.menu_items = menu_items or []          # extra right-click entries: [(label, callable)]
        self.proportional = proportional
        self.row_action = row_action                # called with the row id when its red ✕ button is clicked
        self.action_x, self._last_action = None, 0.0
        self.fonts = {k: tkfont.Font(family=CJK_FONT, size=16 if k == "hz" else 12) for k in self.cols}
        self.hfont = tkfont.Font(family=CJK_FONT, size=10, weight="bold")
        self.min_h = 36
        self.rows, self.tops, self.selected = [], [], set()
        self.anchor, self.counter, self.widths, self._job = None, 0, {}, None
        total = req_width or sum(w for _, w in self.cols.values())

        self.head = tk.Canvas(self, height=28, width=total, highlightthickness=0, background=self.HEAD_BG)
        self.cv = tk.Canvas(self, width=total, height=rows_visible * self.min_h, background="white",
                            highlightthickness=0, takefocus=1, yscrollincrement=18)
        self.cv._gridtable = True                      # lets ScrollFrame leave wheel events to us
        self.sb = ttk.Scrollbar(self, orient="vertical", command=self.cv.yview)
        self.cv.configure(yscrollcommand=self.sb.set)
        self.head.grid(row=0, column=0, sticky="ew")
        self.cv.grid(row=1, column=0, sticky="nsew")
        self.sb.grid(row=1, column=1, sticky="ns")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self.cv.bind("<Configure>", lambda e: self._schedule())
        self.cv.bind("<Button-1>", self._click)
        self.cv.bind("<Button-3>", self._popup)
        if row_action:
            self.cv.bind("<Motion>", lambda e: self.cv.configure(
                cursor="hand2" if self.action_x is not None and e.x >= self.action_x else ""))
        if platform.system() == "Darwin":                       # right-click on macOS
            self.cv.bind("<Button-2>", self._popup)
            self.cv.bind("<Control-Button-1>", self._popup)
        for seq in ("<Control-c>", "<Control-C>", "<Command-c>"):
            self.cv.bind(seq, self._ctrl_c)
        self.cv.bind("<MouseWheel>", lambda e: self.cv.yview_scroll(
            int(-e.delta if platform.system() == "Darwin" else -e.delta / 120), "units"))
        self.cv.bind("<Button-4>", lambda e: self.cv.yview_scroll(-3, "units"))
        self.cv.bind("<Button-5>", lambda e: self.cv.yview_scroll(3, "units"))

    # ---- Treeview-like API
    def bind(self, seq, func):
        def wrapped(e):
            if self.row_action and "Button" in seq and self.action_x is not None and e.x >= self.action_x:
                return None                                     # clicks on the red ✕ aren't row clicks
            return func(e)
        return self.cv.bind(seq, wrapped, "+")

    def insert(self, parent="", index="end", values=(), iid=None, copy=None):
        """copy: optional {column key: full text} used when copying (e.g. if the cell shows a shortened value)."""
        self.counter += 1
        iid = iid or f"I{self.counter}"
        self.rows.append({"iid": iid, "values": tuple(values), "cache": None, "copy": copy or {}})
        self._schedule()
        return iid

    def clear(self):
        self.rows, self.tops, self.selected, self.anchor = [], [], set(), None
        self._schedule()

    def get_children(self):
        return tuple(r["iid"] for r in self.rows)

    def selection(self):
        return tuple(self.rows[i]["iid"] for i in sorted(self.selected) if i < len(self.rows))

    def selection_set(self, iid):
        self.selected = {i for i, r in enumerate(self.rows) if r["iid"] == iid}
        self._paint_selection()

    def item(self, iid):
        for r in self.rows:
            if r["iid"] == iid:
                return {"values": r["values"]}
        return {"values": ()}

    def identify_row(self, y):
        i = self._row_at(self.cv.canvasy(y))
        return self.rows[i]["iid"] if i is not None else ""

    # ---- copying (cells are drawn on a canvas, so selection is by row; copy via Ctrl+C or right-click)
    notify = None                                               # set by the app: shows a short status message

    def _note(self, msg):
        if self.notify:
            self.notify(msg)

    @staticmethod
    def _clean(v):
        v = str(v)
        for mark in ("★ ", "↳ "):
            if v.startswith(mark):
                v = v[len(mark):]
        return v.strip()

    def _val(self, row, key):
        if key in row.get("copy", {}):
            return self._clean(row["copy"][key])
        idx = list(self.cols).index(key)
        return self._clean(row["values"][idx]) if idx < len(row["values"]) else ""

    def _clip(self, text, what):
        if not text.strip():
            self._note("Nothing to copy - select a row first")
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.update()                                           # make the clipboard stick
        self._note(f"Copied {what}")

    def copy_chinese(self, all_rows=False):
        idxs = range(len(self.rows)) if all_rows else sorted(self.selected)
        vals = [self._val(self.rows[i], "hz") for i in idxs if i < len(self.rows)]
        vals = [v for v in vals if v]
        self._clip("\n".join(vals), "Chinese text")

    def copy_cell(self, i, key):
        if i < len(self.rows):
            self._clip(self._val(self.rows[i], key), "cell")

    def copy_rows(self):
        lines = []
        for i in sorted(self.selected):
            if i < len(self.rows):
                lines.append("\t".join(self._val(self.rows[i], k) for k in self.order))
        self._clip("\n".join(lines), "row")

    def google_search(self, query):
        webbrowser.open(f"https://www.google.com/search?q={quote(query)}")
        self._note("Opened a Google search")

    def _ctrl_c(self, e):
        if "hz" in self.cols:
            self.copy_chinese()
        else:
            self.copy_rows()
        return "break"

    def _col_at(self, x):
        acc = 0
        for k in self.order:
            acc += self.widths.get(k, self.cols[k][1])
            if x < acc:
                return k
        return self.order[-1]

    def _popup(self, e):
        self.cv.focus_set()
        i = self._row_at(self.cv.canvasy(e.y))
        if i is None:
            return
        if i not in self.selected:
            self.selected, self.anchor = {i}, i
            self._paint_selection()
        key = self._col_at(e.x)
        menu = tk.Menu(self.cv, tearoff=0)
        for label, fn in self.menu_items:
            menu.add_command(label=label, command=fn)
        if self.menu_items:
            menu.add_separator()
        if "hz" in self.cols:
            menu.add_command(label="Copy Chinese text", command=self.copy_chinese)
        menu.add_command(label=f"Copy this cell ({self.cols[key][0]})", command=lambda: self.copy_cell(i, key))
        menu.add_command(label="Copy whole row", command=self.copy_rows)
        if "hz" in self.cols:
            menu.add_command(label="Copy all Chinese in this table", command=lambda: self.copy_chinese(True))
            picked = [self._val(self.rows[j], "hz") for j in sorted(self.selected) if j < len(self.rows)]
            query = " ".join(v for v in picked if v)
            if query:
                short = query if len(query) <= 12 else query[:12] + "…"
                menu.add_separator()
                menu.add_command(label=f"Search Google for “{short}”", command=lambda: self.google_search(query))
        menu.tk_popup(e.x_root, e.y_root)

    # ---- internals
    def _row_at(self, cy):
        if not self.tops:
            return None
        i = bisect_right(self.tops, cy) - 1
        if 0 <= i < len(self.rows) and self.rows[i]["cache"] and cy < self.tops[i] + self.rows[i]["cache"][2]:
            return i
        return None

    def _click(self, e):
        self.cv.focus_set()
        i = self._row_at(self.cv.canvasy(e.y))
        if self.row_action and self.action_x is not None and e.x >= self.action_x:
            now = time.time()
            if i is not None and now - self._last_action > 0.4:   # debounce so a double-click removes one row only
                self._last_action = now
                self.row_action(self.rows[i]["iid"])
            return
        if i is None:
            return
        if self.multi and e.state & 0x4:                       # Ctrl: toggle
            self.selected ^= {i}
            self.anchor = i
        elif self.multi and e.state & 0x1 and self.anchor is not None:   # Shift: range
            lo, hi = sorted((self.anchor, i))
            self.selected = set(range(lo, hi + 1))
        else:
            self.selected, self.anchor = {i}, i
        self._paint_selection()

    def _paint_selection(self):
        self.cv.itemconfigure("bg", fill="white")
        for i in self.selected:
            self.cv.itemconfigure(f"b{i}", fill=self.SEL_BG)

    def _schedule(self):
        if self._job is None:
            self._job = self.after_idle(self._redraw)

    def _wrap(self, text, font, width):
        lines, cur = [], ""
        for tk_ in re.findall(r"[A-Za-z0-9'’.,;:!?()/\-+*&]+|\s+|.", str(text), flags=re.S):
            if tk_.isspace():
                tk_ = " "
                if not cur:
                    continue
            if font.measure((cur + tk_).rstrip()) <= width:
                cur += tk_
                continue
            if cur.strip():
                lines.append(cur.rstrip())
            cur = ""
            if tk_ == " ":
                continue
            if font.measure(tk_) > width:                      # one very long word: break by character
                for ch in tk_:
                    if cur and font.measure(cur + ch) > width:
                        lines.append(cur)
                        cur = ch
                    else:
                        cur += ch
            else:
                cur = tk_
        if cur.strip():
            lines.append(cur.rstrip())
        return lines or [""]

    def _redraw(self):
        self._job = None
        total = max(self.cv.winfo_width(), 1)
        if total <= 1:
            total = sum(w for _, w in self.cols.values())
        last = self.order[-1]
        avail = total - (self.ACTION_W if self.row_action else 0)
        if self.proportional:                       # every column grows / shrinks with the table
            base = sum(self.cols[k][1] for k in self.order)
            self.widths = {k: max(50, int(self.cols[k][1] * avail / base)) for k in self.order}
            self.widths[last] = max(50, avail - sum(self.widths[k] for k in self.order[:-1]))
        else:                                       # fixed columns, the last one stretches
            fixed = sum(self.cols[k][1] for k in self.order[:-1])
            self.widths = {k: self.cols[k][1] for k in self.order}
            self.widths[last] = max(self.cols[last][1], avail - fixed)
        wkey = tuple(self.widths.values())

        self.head.delete("all")
        x = 0
        for k in self.order:
            w = self.widths[k]
            self.head.create_rectangle(x, 0, x + w, 27, outline=self.GRID, fill=self.HEAD_BG)
            self.head.create_text(x + self.PAD, 14, text=self.cols[k][0], anchor="w", font=self.hfont)
            x += w
        if self.row_action:
            self.action_x = x
            self.head.create_rectangle(x, 0, x + self.ACTION_W, 27, outline=self.GRID, fill=self.HEAD_BG)
            x += self.ACTION_W
        self.head.create_line(0, 27, x, 27, fill=self.GRID)

        self.cv.delete("all")
        self.tops, y = [], 0
        for i, r in enumerate(self.rows):
            if not r["cache"] or r["cache"][0] != wkey:
                cells = {}
                h = self.min_h
                for ci, key in enumerate(self.cols):
                    f = self.fonts[key]
                    v = r["values"][ci] if ci < len(r["values"]) else ""
                    lines = self._wrap(v, f, self.widths[key] - 2 * self.PAD)
                    cells[key] = "\n".join(lines)
                    h = max(h, len(lines) * f.metrics("linespace") + 2 * self.PAD)
                r["cache"] = (wkey, cells, h)
            _, cells, h = r["cache"]
            self.tops.append(y)
            x = 0
            for key in self.order:
                w = self.widths[key]
                self.cv.create_rectangle(x, y, x + w, y + h, outline=self.GRID,
                                         fill=self.SEL_BG if i in self.selected else "white", tags=("bg", f"b{i}"))
                self.cv.create_text(x + self.PAD, y + self.PAD, text=cells[key], anchor="nw",
                                    font=self.fonts[key], fill="black")
                x += w
            if self.row_action:                                  # red circle with a white cross
                self.cv.create_rectangle(x, y, x + self.ACTION_W, y + h, outline=self.GRID,
                                         fill=self.SEL_BG if i in self.selected else "white",
                                         tags=("bg", f"b{i}"))
                cx, cy = x + self.ACTION_W / 2, y + h / 2
                self.cv.create_oval(cx - 10, cy - 10, cx + 10, cy + 10, fill=self.DEL_RED, outline=self.DEL_RED)
                self.cv.create_line(cx - 4, cy - 4, cx + 4, cy + 4, fill="white", width=2, capstyle="round")
                self.cv.create_line(cx - 4, cy + 4, cx + 4, cy - 4, fill="white", width=2, capstyle="round")
            y += h
        self.cv.configure(scrollregion=(0, 0, total, max(y, 1)))


class App:
    PAD_W, PAD_H = 560, 220

    def __init__(self, root):
        self.root = root
        root.title("Hanzi Draw 手寫漢字")
        try:                                              # window + taskbar icon (replaces the default feather)
            root.iconbitmap(default=resource_path("app_icon.ico"))
        except Exception:
            pass
        root.minsize(1100, 700)

        self.script = tk.StringVar(value="trad")
        self.text = tk.StringVar()
        self.strokes, self.stroke_ids = [], []
        self.cur = None
        self.rec_job = None
        self.rec_seq = 0
        self.ana_seq = 0
        self.ana_job = None
        self.history = self.load_history()
        self.hist_job = None
        self.last_auto = None
        self.skip_replace = False

        GridTable.notify = self.set_status                   # copy feedback from every table
        self.build_ui()
        self.text.trace_add("write", lambda *_: self.schedule_analysis())
        threading.Thread(target=self.load_dict, daemon=True).start()

    # ---- UI
    HEAD = ("TkDefaultFont", 12, "bold")

    def divider(self, f):
        ttk.Separator(f, orient="horizontal").pack(fill="x", pady=12)

    def build_ui(self):
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)
        sf = ScrollFrame(outer)
        sf.pack(side="left", fill="both", expand=True)
        f = sf.inner
        self.hist_frame = ttk.Frame(outer, width=380)
        self.hist_frame.pack_propagate(False)
        self.hist_frame.pack(side="right", fill="y")
        self.build_splitter(outer)
        self.build_history(self.hist_frame)

        top = ttk.Frame(f)
        top.pack(fill="x")
        ttk.Radiobutton(top, text="繁體 Traditional", variable=self.script, value="trad",
                        command=self.script_changed).pack(side="left")
        ttk.Radiobutton(top, text="简体 Simplified", variable=self.script, value="simp",
                        command=self.script_changed).pack(side="left", padx=12)
        self.status = ttk.Label(top, text="", foreground="gray")
        self.status.pack(side="right")

        # ---- section 1: English -> Chinese
        self.divider(f)
        self.build_english(f)

        # ---- section 2: image -> text
        self.divider(f)
        self.build_image_section(f)

        # ---- section 3: handwriting
        self.divider(f)
        ttk.Label(f, text="Handwrite Chinese Characters", font=self.HEAD).pack(pady=(0, 0))
        self.canvas = tk.Canvas(f, width=self.PAD_W, height=self.PAD_H, bg="white",
                                highlightthickness=2, highlightbackground="#bbb", cursor="pencil")
        self.canvas.pack(pady=8)
        self.draw_guides()
        self.canvas.bind("<ButtonPress-1>", self.pen_down)
        self.canvas.bind("<B1-Motion>", self.pen_move)
        self.canvas.bind("<ButtonRelease-1>", self.pen_up)

        btns = ttk.Frame(f)
        btns.pack()
        ttk.Button(btns, text="Undo stroke", command=self.undo).pack(side="left")
        ttk.Button(btns, text="Clear pad", command=self.clear_pad).pack(side="left", padx=6)
        ttk.Button(btns, text="Next character ⏎ (accept first guess)",
                   command=self.accept_first).pack(side="left")
        self.root.bind("<Return>", lambda e: self.accept_first())

        # ---- section 4: recognition candidates
        self.divider(f)
        ttk.Label(f, text="Recognition candidates (click to add)", font=self.HEAD).pack(anchor="w", pady=(0, 4))
        self.cand_frame = ttk.Frame(f, height=48)
        self.cand_frame.pack(fill="x")

        # ---- section 5: Chinese -> English
        self.divider(f)
        ttk.Label(f, text="Chinese → English", font=self.HEAD).pack(anchor="w")
        ttk.Label(f, text="Text (handwrite, paste, scan an image, or type directly):",
                  foreground="gray").pack(anchor="w", pady=(0, 2))
        row = ttk.Frame(f)
        row.pack(fill="x")
        self.entry = ttk.Entry(row, textvariable=self.text, font=(CJK_FONT, 22))
        self.entry.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="⌫", width=3, command=self.backspace).pack(side="left", padx=4)
        ttk.Button(row, text="Clear text", command=lambda: self.text.set("")).pack(side="left")
        ttk.Button(row, text="📋 Paste", command=self.paste_clipboard).pack(side="left", padx=4)
        self.entry.bind("<<Paste>>", self.on_paste)       # Ctrl+V / right-click paste

        play = ttk.Frame(f)
        play.pack(fill="x", pady=8)
        ttk.Button(play, text="🔊 Cantonese (all)", command=lambda: self.speak(self.text.get(), "yue")).pack(side="left")
        ttk.Button(play, text="🔊 Mandarin (all)", command=lambda: self.speak(self.text.get(), "cmn")).pack(side="left", padx=6)
        ttk.Button(play, text="🔊 Cantonese (selected)", command=lambda: self.speak_sel("yue")).pack(side="left", padx=(18, 0))
        ttk.Button(play, text="🔊 Mandarin (selected)", command=lambda: self.speak_sel("cmn")).pack(side="left", padx=6)

        links = ttk.Frame(f)
        links.pack(fill="x", pady=(0, 6))
        ttk.Label(links, text="Google Translate:", foreground="gray").pack(side="left")
        self.link(links, "Chinese → English ↗", lambda: self.open_google("zh", "en", self.text.get())).pack(side="left", padx=(8, 0))

        self.zh_nb = ttk.Notebook(f)
        self.zh_nb.pack(fill="x")
        t1, t2 = ttk.Frame(self.zh_nb), ttk.Frame(self.zh_nb)
        self.zh_nb.add(t1, text="  Words (each character)  ")
        self.zh_nb.add(t2, text="  Phrases & sentences  ")
        self.tree = GridTable(t1, [("hz", "Character", 90), ("py", "Mandarin pinyin", 120),
                                   ("jp", "Cantonese Jyutping", 150), ("en", "English meaning", 380)],
                              display=("hz", "jp", "py", "en"), rows_visible=5)
        self.tree.pack(fill="x")
        self.tree.bind("<Double-1>", lambda e: self.speak_sel("yue"))
        self.zh_phr = GridTable(t2, [("hz", "Chinese", 150), ("py", "Mandarin pinyin", 130),
                                     ("jp", "Cantonese Jyutping", 150), ("en", "English (most probable meaning)", 330)],
                                display=("hz", "jp", "py", "en"), rows_visible=5)
        self.zh_phr.pack(fill="x")
        self.zh_phr.bind("<Double-1>", lambda e: self.speak_sel("yue"))
        ttk.Label(f, text="★ most probable   ↳ alternative   ·   Select a row, then Ctrl+C or right-click to copy the Chinese",
                  foreground="gray").pack(anchor="w", pady=(4, 12))

    def draw_guides(self):
        w, h = self.PAD_W, self.PAD_H
        self.canvas.create_line(w / 2, 0, w / 2, h, fill="#e5e5e5", dash=(4, 4))
        self.canvas.create_line(0, h / 2, w, h / 2, fill="#e5e5e5", dash=(4, 4))

    # ---- drawing
    def pen_down(self, e):
        if self.rec_job:
            self.root.after_cancel(self.rec_job)
        self.cur = [(e.x, e.y, time.time() * 1000)]
        self.cur_ids = []

    def pen_move(self, e):
        if self.cur is None:
            return
        x0, y0, _ = self.cur[-1]
        self.cur_ids.append(self.canvas.create_line(x0, y0, e.x, e.y, width=7, capstyle="round",
                                                   smooth=True, fill="#111"))
        self.cur.append((e.x, e.y, time.time() * 1000))

    def pen_up(self, e):
        if self.cur is None:
            return
        if len(self.cur) == 1:                      # a dot
            x, y, t = self.cur[0]
            self.cur_ids.append(self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#111"))
            self.cur.append((x + 1, y + 1, t + 10))
        self.strokes.append(self.cur)
        self.stroke_ids.append(self.cur_ids)
        self.cur = None
        self.rec_job = self.root.after(600, self.recognise)

    def undo(self):
        if self.strokes:
            self.strokes.pop()
            for i in self.stroke_ids.pop():
                self.canvas.delete(i)
            self.recognise() if self.strokes else self.show_candidates([])

    def clear_pad(self):
        self.canvas.delete("all")
        self.draw_guides()
        self.strokes, self.stroke_ids = [], []
        self.show_candidates([])

    # ---- recognition
    def recognise(self):
        if not self.strokes:
            return
        self.rec_seq += 1
        seq, strokes, trad = self.rec_seq, list(self.strokes), self.script.get() == "trad"

        def work():
            try:
                cands = recognise_ink(strokes, self.PAD_W, self.PAD_H, trad)
                def done():
                    if seq == self.rec_seq:
                        self.show_candidates(cands)
                        self.set_status("" if cands else "No candidates returned - try writing larger/clearer")
                self.root.after(0, done)
            except Exception as ex:
                msg = f"Recognition error: {ex}"
                self.root.after(0, lambda: self.set_status(msg))
        threading.Thread(target=work, daemon=True).start()

    def show_candidates(self, cands):
        for w in self.cand_frame.winfo_children():
            w.destroy()
        self.cands = cands
        for c in cands[:10]:
            tk.Button(self.cand_frame, text=c, font=(CJK_FONT, 20), width=2,
                      command=lambda c=c: self.commit(c)).pack(side="left", padx=2)

    def commit(self, ch):
        self.text.set(self.text.get() + ch)
        self.clear_pad()

    def accept_first(self):
        if getattr(self, "cands", None):
            self.commit(self.cands[0])

    # ---- pasted / copied text
    MAX_PASTE = 2000

    def clipboard_text(self, quiet=False):
        try:
            raw = self.root.clipboard_get()
        except tk.TclError:
            if not quiet:
                self.set_status("Clipboard is empty or not text")
            return ""
        txt = re.sub(r"\s+", "", raw)                      # drop newlines / spaces from web pages & PDFs
        if len(txt) > self.MAX_PASTE:
            txt = txt[:self.MAX_PASTE]
            self.set_status(f"Pasted text trimmed to {self.MAX_PASTE} characters")
        return txt

    def auto_script(self, txt):
        """Switch the Traditional/Simplified toggle if the pasted text clearly is one of them."""
        if S2T.convert(txt) != txt and T2S.convert(txt) == txt:
            self.script.set("simp")
        elif T2S.convert(txt) != txt and S2T.convert(txt) == txt:
            self.script.set("trad")

    def paste_clipboard(self):
        """Button: replace the text with whatever is on the clipboard."""
        txt = self.clipboard_text(quiet=True)
        if txt:
            self.auto_script(txt)
            self.text.set(txt)
        else:
            self.paste_image()                              # nothing textual: maybe an image

    def on_paste(self, event):
        """Ctrl+V inside the text box: insert cleaned clipboard text at the cursor."""
        txt = self.clipboard_text(quiet=True)
        if txt:
            self.auto_script(txt)
            try:
                self.entry.delete("sel.first", "sel.last")
            except tk.TclError:
                pass
            self.entry.insert("insert", txt)
        else:
            self.paste_image()                              # Ctrl+V with an image on the clipboard
        return "break"

    def backspace(self):
        self.text.set(self.text.get()[:-1])

    def script_changed(self):
        t = self.text.get()
        self.text.set((S2T if self.script.get() == "trad" else T2S).convert(t))
        if self.strokes:
            self.recognise()
        if self.en_var.get().strip() and self.en_tree.get_children():
            self.english_lookup()

    # ---- analysis
    def load_dict(self):
        self.set_status("Loading dictionary (first run downloads CC-CEDICT)…")
        try:
            CEDICT.load()
            self.set_status("Dictionary ready")
            self.root.after(0, self.schedule_analysis)
        except Exception as ex:
            self.set_status(f"Dictionary unavailable: {ex}")

    def schedule_analysis(self):
        text, trad = self.text.get(), self.script.get() == "trad"
        self.ana_seq += 1
        seq = self.ana_seq
        if self.ana_job:
            self.root.after_cancel(self.ana_job)
            self.ana_job = None
        if not text:
            self.show_analysis(text, [], "", "", "", [])
            return

        def work():
            rows = analyse(text, trad)
            py = " ".join(r[1] for r in rows if r[1])
            jp = " ".join(r[2] for r in rows if r[2])
            phr, en = zh_phrase_rows(text, trad)
            if seq == self.ana_seq:
                self.root.after(0, lambda: self.show_analysis(text, rows, py, jp, en, phr))

        def start():
            self.ana_job = None
            threading.Thread(target=work, daemon=True).start()
        self.ana_job = self.root.after(350, start)          # wait for typing / handwriting to settle

    def show_analysis(self, text, rows, py, jp, en, phrase_rows):
        if self.hist_job:
            self.root.after_cancel(self.hist_job)
            self.hist_job = None
        if text and rows:                       # log the query once the text has settled
            trad = self.script.get() == "trad"
            self.hist_job = self.root.after(3000, lambda: self.add_history(text, trad, py, jp, en))
        self.tree.clear()
        for r in rows:
            self.tree.insert("", "end", values=r)
        self.zh_phr.clear()
        for r in phrase_rows:
            self.zh_phr.insert("", "end", values=r)

    # ---- image -> text (OCR)
    def build_image_section(self, f):
        box = ttk.LabelFrame(f, text="Image → text (copy an image, then paste it here)", padding=6)
        box.pack(fill="x", pady=(0, 6))
        ttk.Button(box, text="📋 Paste image", command=self.paste_image).pack(side="left")
        ttk.Button(box, text="📁 Open image…", command=self.open_image).pack(side="left", padx=6)
        self.thumb_lbl = ttk.Label(box, text="No image yet", foreground="gray", anchor="w")
        self.thumb_lbl.pack(side="left", padx=8, fill="x", expand=True)
        self.thumb = None
        for wd in (box, self.thumb_lbl):                    # click the box, then Ctrl+V
            wd.bind("<Button-1>", lambda e: e.widget.focus_set())
            wd.bind("<Control-v>", lambda e: self.paste_image())

    def paste_image(self):
        if not PIL_OK:
            messagebox.showerror("Pillow missing", "Run:  pip install pillow")
            return
        img = clipboard_image()
        if img is None:
            self.set_status("The clipboard has no image (or text). Copy an image first.")
            return
        self.process_image(img)

    def open_image(self):
        if not PIL_OK:
            messagebox.showerror("Pillow missing", "Run:  pip install pillow")
            return
        path = filedialog.askopenfilename(
            title="Choose an image", filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.gif *.webp *.tif *.tiff"),
                                                 ("All files", "*.*")])
        if path:
            try:
                self.process_image(Image.open(path))
            except Exception as ex:
                self.set_status(f"Could not open image: {ex}")

    def process_image(self, img):
        try:
            small = img.convert("RGB")
            small.thumbnail((220, 70))
            self.thumb = ImageTk.PhotoImage(small)
            self.thumb_lbl.configure(image=self.thumb, text="", compound="left")
        except Exception:
            pass
        self.set_status("Reading Chinese text from the image… (the first run can take a few seconds)")
        trad = self.script.get() == "trad"

        def work():
            try:
                txt = run_ocr(img, trad)
            except Exception as ex:
                self.set_status(f"Image recognition failed: {ex}")
                return
            txt = re.sub(r"\s+", "", txt or "")

            def done():
                if not re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", txt):
                    self.set_status("No Chinese characters found in the image")
                    return
                out = txt[:self.MAX_PASTE]
                self.auto_script(out)
                self.text.set(out)
                self.set_status(f"Recognised {len(out)} characters from the image")
            self.root.after(0, done)
        threading.Thread(target=work, daemon=True).start()

    # ---- Google Translate links
    @staticmethod
    def link(parent, text, command):
        lbl = ttk.Label(parent, text=text, foreground="#1a5fb4", cursor="hand2",
                        font=("TkDefaultFont", 10, "underline"))
        lbl.bind("<Button-1>", lambda e: command())
        return lbl

    def open_google(self, source, target, text):
        """Copy the text to the clipboard and open it in Google Translate in the browser.

        source / target: "en", "yue" (Cantonese) or "zh" (Mandarin / Chinese - Traditional or Simplified
        depending on the toggle at the top).
        """
        text = text.strip()
        if not text:
            self.set_status("Nothing to translate - type or paste some text first")
            return
        trad = self.script.get() == "trad"
        zh = "zh-TW" if trad else "zh-CN"
        sl = zh if source == "zh" else source
        tl = zh if target == "zh" else target
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()
        url = f"https://translate.google.com/?sl={sl}&tl={tl}&text={quote(text)}&op=translate"
        note = "Copied the text and opened Google Translate"
        if len(url) > 1900:                                  # too long for a link: open it empty, text is on the clipboard
            url = f"https://translate.google.com/?sl={sl}&tl={tl}&op=translate"
            note = "Text copied - paste it (Ctrl+V) into the Google Translate box"
        webbrowser.open(url)
        self.set_status(note)

    # ---- English -> Chinese
    def build_english(self, f):
        ttk.Label(f, text="English → Chinese", font=self.HEAD).pack(anchor="w")
        ttk.Label(f, text="Type a word, phrase or sentence:", foreground="gray").pack(anchor="w", pady=(0, 2))
        row = ttk.Frame(f)
        row.pack(fill="x")
        self.en_var = tk.StringVar()
        ent = ttk.Entry(row, textvariable=self.en_var, font=("TkDefaultFont", 12))
        ent.pack(side="left", fill="x", expand=True)
        ent.bind("<Return>", lambda e: (self.english_lookup(), "break")[1])
        ttk.Button(row, text="Translate", command=self.english_lookup).pack(side="left", padx=4)
        ttk.Button(row, text="Add to text", command=self.add_en_selected).pack(side="left")
        self.en_seq = 0

        links = ttk.Frame(f)
        links.pack(fill="x", pady=(4, 0))
        ttk.Label(links, text="Google Translate:", foreground="gray").pack(side="left")
        self.link(links, "English → Cantonese ↗", lambda: self.open_google("en", "yue", self.en_var.get())).pack(side="left", padx=(8, 0))
        self.link(links, "English → Mandarin ↗", lambda: self.open_google("en", "zh", self.en_var.get())).pack(side="left", padx=(12, 0))

        self.en_nb = ttk.Notebook(f)
        self.en_nb.pack(fill="x", pady=(6, 0))
        t1, t2 = ttk.Frame(self.en_nb), ttk.Frame(self.en_nb)
        self.en_nb.add(t1, text="  Words (each word)  ")
        self.en_nb.add(t2, text="  Phrases & sentences  ")
        self.en_tree = GridTable(t1, [("w", "English word", 100), ("hz", "Chinese", 110),
                                      ("py", "Mandarin pinyin", 130), ("jp", "Cantonese Jyutping", 150),
                                      ("mn", "Meaning", 230)],
                                 display=("w", "hz", "jp", "py", "mn"), rows_visible=5)
        self.en_tree.pack(fill="x")
        self.en_tree.bind("<Double-1>", lambda e: self.add_en_selected())
        self.en_phr = GridTable(t2, [("en", "English", 200), ("hz", "Chinese (most probable)", 190),
                                     ("py", "Mandarin pinyin", 140), ("jp", "Cantonese Jyutping", 160)],
                                display=("en", "hz", "jp", "py"), rows_visible=5)
        self.en_phr.pack(fill="x")
        self.en_phr.bind("<Double-1>", lambda e: self.add_en_selected())
        ttk.Label(f, text="★ most probable   ↳ alternative   ·   Double-click adds to the Chinese text   ·   Ctrl+C / right-click copies",
                  foreground="gray").pack(anchor="w", pady=(4, 0))

    @staticmethod
    def pinyin_of(text):
        return pinyin_of(text)

    @staticmethod
    def jyutping_of(text):
        return jyutping_of(text)

    def english_lookup(self):
        q = self.en_var.get().strip()
        if not q:
            return
        self.en_seq += 1
        seq, trad = self.en_seq, self.script.get() == "trad"
        self.set_status("Translating…")

        def work():
            tl, conv = ("zh-TW" if trad else "zh-CN"), (S2T if trad else T2S)
            words = []
            for w in re.findall(r"[A-Za-z][A-Za-z'’-]*", q):
                if w.lower() not in words:
                    words.append(w.lower())
            words = words[:8]
            multi = len(words) > 1

            # Google Translate: the whole input + (for several words) each word on its own
            jobs = {"__all__": q}
            if multi:
                jobs.update({w: w for w in words})
            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = {k: ex.submit(safe_translate, v, "en", tl) for k, v in jobs.items()}
                res = {k: fu.result() for k, fu in futs.items()}

            # ---- Words tab: candidates for each word, most probable first
            words_rows = []
            for w in words:
                limit = 6 if multi else 30
                g = res.get(w if multi else "__all__")
                cands, seen = [], set()
                if g:
                    top = conv.convert(g["main"])
                    if top and len(top) <= 8:
                        cands.append((top, CEDICT.meaning(top, 2) if CEDICT.ready else ""))
                        seen.add(top)
                    for term, pos, backs, _score in g["dict"]:
                        hz = conv.convert(term)
                        if hz in seen:
                            continue
                        seen.add(hz)
                        meaning = (", ".join(backs[:4]) or pos)
                        cands.append((hz, meaning))
                if CEDICT.ready:
                    for t_w, s_w, defs in CEDICT.search_english(w, limit):
                        hz = t_w if trad else s_w
                        if hz not in seen:
                            seen.add(hz)
                            cands.append((hz, "; ".join(defs[:3])))
                for i, (hz, meaning) in enumerate(cands[:limit]):
                    words_rows.append((w if i == 0 else "", hz, pinyin_of(hz), jyutping_of(hz), meaning))

            # ---- Phrases & sentences tab
            g = res.get("__all__")
            phrase_rows = []
            main = conv.convert(g["main"]) if g else ""
            if not main and CEDICT.ready:
                hits = CEDICT.search_english(q, 1)
                if hits:
                    main = hits[0][0] if trad else hits[0][1]
            if main:
                phrase_rows.append(("★ " + q, main, pinyin_of(main), jyutping_of(main)))
            if g:
                for alt in g["alts"][:4]:
                    alt = conv.convert(alt)
                    if alt != main:
                        phrase_rows.append(("↳ alternative", alt, pinyin_of(alt), jyutping_of(alt)))
            toks = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'’-]*", q)]
            if len(toks) >= 2 and CEDICT.ready:             # multi-word expressions with their own meaning
                covered, found = set(), []
                for n in range(min(4, len(toks)), 1, -1):
                    for i in range(len(toks) - n + 1):
                        span = set(range(i, i + n))
                        if span & covered:
                            continue
                        window = " ".join(toks[i:i + n])
                        hits = CEDICT.search_english(window, 1, exact_only=True)
                        if hits:
                            covered |= span
                            hz = hits[0][0] if trad else hits[0][1]
                            found.append((i, window, hz))
                for _, window, hz in sorted(found):
                    if hz != main:
                        phrase_rows.append((window, hz, pinyin_of(hz), jyutping_of(hz)))

            def done():
                if seq != self.en_seq:
                    return
                self.show_english(words_rows, phrase_rows)
                self.set_status("" if (g or CEDICT.ready) else "Offline and dictionary not loaded yet")
            self.root.after(0, done)
        threading.Thread(target=work, daemon=True).start()

    def show_english(self, words_rows, phrase_rows):
        self.en_tree.clear()
        self.en_phr.clear()
        if words_rows:
            for r in words_rows:
                self.en_tree.insert("", "end", values=r)
        else:
            self.en_tree.insert("", "end", values=("(no match)", "", "", "", "Try a simpler or different English word"))
        if phrase_rows:
            for r in phrase_rows:
                self.en_phr.insert("", "end", values=r)
        else:
            self.en_phr.insert("", "end", values=("(no translation)", "", "", ""))

    def add_en_selected(self):
        tbl = self.en_phr if self.en_nb.index("current") == 1 else self.en_tree
        sel = tbl.selection()
        if not sel:                                              # nothing selected: use the first real row
            sel = [i for i in tbl.get_children() if str(tbl.item(i)["values"][1]).strip()][:1]
        if sel:
            hz = str(tbl.item(sel[0])["values"][1]).strip()
            if hz:
                self.text.set(self.text.get() + hz)

    # ---- history
    def load_history(self):
        try:
            with open(HISTORY_PATH, encoding="utf-8") as fh:
                data = json.load(fh)
            return [h for h in data if isinstance(h, dict) and h.get("text")]
        except Exception:
            return []

    def save_history(self):
        try:
            with open(HISTORY_PATH, "w", encoding="utf-8") as fh:
                json.dump(self.history, fh, ensure_ascii=False, indent=1)
        except Exception as ex:
            self.set_status(f"Could not save history: {ex}")

    def build_splitter(self, outer):
        """Thin vertical bar to the left of the History panel: drag it to resize the panel."""
        idle, active = "#a8a8a8", "#3b82f6"
        bar = tk.Frame(outer, width=12, cursor="sb_h_double_arrow")
        line = tk.Frame(bar, width=3, background=idle, cursor="sb_h_double_arrow")
        line.place(relx=0.5, rely=0, relheight=1, anchor="n")
        bar.pack(side="right", fill="y")
        st = {}

        def press(e):
            st["x"], st["w"] = e.x_root, self.hist_frame.winfo_width()
            line.configure(background=active)

        def drag(e):
            widest = max(260, outer.winfo_width() - 640)           # keep room for the drawing pad
            w = st["w"] - (e.x_root - st["x"])                     # dragging left widens History
            self.hist_frame.configure(width=int(min(widest, max(220, w))))

        def release(e):
            line.configure(background=idle)

        for wd in (bar, line):
            wd.bind("<ButtonPress-1>", press)
            wd.bind("<B1-Motion>", drag)
            wd.bind("<ButtonRelease-1>", release)
            wd.bind("<Enter>", lambda e: line.configure(background=active))
            wd.bind("<Leave>", lambda e: line.configure(background=idle) if not e.state & 0x100 else None)

    def build_history(self, frame):
        ttk.Label(frame, text="History", font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
        ttk.Label(frame, text="Double-click to look up again", foreground="gray").pack(anchor="w")
        box = ttk.Frame(frame)
        box.pack(fill="both", expand=True, pady=6)
        self.hist = GridTable(box, [("hz", "Text", 90), ("py", "Pinyin", 120), ("jp", "Jyutping", 120)],
                              display=("hz", "jp", "py"), rows_visible=12, multi=True,
                              proportional=True, req_width=120,
                              menu_items=[("Look up again", self.recall), ("Delete", self.delete_selected)],
                              row_action=self.delete_entry)
        self.hist.pack(fill="both", expand=True)
        self.hist.bind("<Double-1>", lambda e: self.recall())
        self.hist.bind("<Delete>", lambda e: self.delete_selected())
        btns = ttk.Frame(frame)
        btns.pack(fill="x")
        ttk.Button(btns, text="Delete selected", command=self.delete_selected).pack(side="left")
        ttk.Button(btns, text="Clear all", command=self.clear_history).pack(side="left", padx=6)
        self.refresh_history()

    def refresh_history(self):
        self.hist.clear()
        for i, h in enumerate(self.history):
            t = h["text"] if len(h["text"]) <= 30 else h["text"][:30] + "…"
            jp = h.get("jp") or self.jyutping_of(h["text"])      # older entries saved without it
            self.hist.insert("", "end", iid=str(i), values=(t, h.get("py", ""), jp),
                             copy={"hz": h["text"], "py": h.get("py", ""), "jp": jp})

    def add_history(self, text, trad, py, jp, en):
        self.hist_job = None
        prev = None if self.skip_replace else self.last_auto
        self.skip_replace = False
        if prev and prev != text and text.startswith(prev):     # the user is still building the same entry
            self.history = [h for h in self.history if h["text"] != prev]
        self.history = [h for h in self.history if h["text"] != text]
        self.history.insert(0, {"text": text, "trad": trad, "py": py, "jp": jp, "en": en})
        del self.history[MAX_HISTORY:]
        self.last_auto = text
        self.save_history()
        self.refresh_history()

    def delete_entry(self, iid):
        """Red ✕ button: remove one history entry."""
        i = int(iid)
        if 0 <= i < len(self.history):
            del self.history[i]
            self.save_history()
            self.refresh_history()

    def delete_selected(self):
        sel = {int(i) for i in self.hist.selection()}
        if not sel:
            self.set_status("Select a history entry first")
            return
        self.history = [h for i, h in enumerate(self.history) if i not in sel]
        self.save_history()
        self.refresh_history()

    def clear_history(self):
        if self.history and messagebox.askyesno("Clear history", "Delete all history entries?"):
            self.history = []
            self.last_auto = None
            self.save_history()
            self.refresh_history()

    def recall(self):
        sel = self.hist.selection()
        if not sel:
            return
        h = self.history[int(sel[0])]
        self.skip_replace = True
        self.script.set("trad" if h.get("trad", True) else "simp")
        self.text.set(h["text"])

    # ---- audio
    def speak_sel(self, kind):
        tbl = self.zh_phr if self.zh_nb.index("current") == 1 else self.tree
        sel = tbl.selection()
        if not sel:
            self.set_status("Select a row first")
            return
        hz = str(tbl.item(sel[0])["values"][0]).strip()
        if not hz:
            self.set_status("Select a row that has Chinese text")
            return
        self.speak(hz, kind)

    def speak(self, text, kind):
        text = str(text).strip()
        if not text:
            return
        if not AUDIO_OK:
            messagebox.showerror("Audio unavailable", f"Install edge-tts (pip install edge-tts).\n{AUDIO_ERR}")
            return

        def work():
            try:
                self.set_status("Fetching audio…")
                play_audio(text, kind)
                self.set_status("")
            except Exception as ex:
                self.set_status(f"Audio error: {ex}")
        threading.Thread(target=work, daemon=True).start()

    def set_status(self, msg):
        self.root.after(0, lambda: self.status.configure(text=msg))


if __name__ == "__main__":
    if platform.system() == "Windows":                    # own taskbar identity so the custom icon is used
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("HanziDraw.App")
        except Exception:
            pass
    root = tk.Tk()
    App(root)
    root.mainloop()