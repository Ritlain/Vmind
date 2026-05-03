import os
import base64
import tempfile
import sys
import streamlit as st
from fpdf import FPDF

# ── core modüllerini path'e ekle ──
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'))

from pdf_processor import process_pdf
from vector_store import add_to_vector_store, get_vector_store, get_all_sources
from llm_chain import get_qa_chain
from system_prompts import PERSONAS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import re, json, uuid, time

# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def sanitize_username(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^\w]", "_", name)
    name = re.sub(r"_+", "_", name)
    return name[:32] or "kullanici"

def get_user_dir(username: str) -> str:
    path = os.path.join(BASE_DIR, "uploads", "users", username)
    os.makedirs(path, exist_ok=True)
    return path

def save_user_upload(username: str, file_name: str, file_bytes: bytes):
    dest = os.path.join(get_user_dir(username), file_name)
    with open(dest, "wb") as f:
        f.write(file_bytes)
    return dest

def sessions_path(username: str) -> str:
    return os.path.join(get_user_dir(username), "sessions.json")

def load_sessions(username: str) -> dict:
    p = sessions_path(username)
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_sessions(username: str, sessions: dict):
    p = sessions_path(username)
    try:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(sessions, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[SESSION] Save error: {e}")

def generate_session_title(first_message: str) -> str:
    fallback = first_message.strip()[:45] + ("…" if len(first_message) > 45 else "")
    try:
        import requests
        payload = {
            "model": "local-model",
            "messages": [
                {"role": "system", "content": "Türkçe olarak, verilen mesajı 3-5 kelimelik çok kısa bir başlığa özetle. Sadece başlık yaz."},
                {"role": "user", "content": first_message[:200]}
            ],
            "max_tokens": 20, "temperature": 0.3, "stream": False
        }
        resp = requests.post("http://localhost:1234/v1/chat/completions", json=payload, timeout=5)
        title = resp.json()["choices"][0]["message"]["content"].strip()
        return title[:60] if title else fallback
    except Exception:
        return fallback

def _active_messages():
    sid = st.session_state.get("active_session_id")
    if sid and sid in st.session_state.get("sessions", {}):
        return st.session_state.sessions[sid]["messages"]
    return []

# ══════════════════════════════════════════════════════════════════════════════
#  PDF EXPORT
# ══════════════════════════════════════════════════════════════════════════════

FONT_PATH = r"C:\Windows\Fonts\arial.ttf"

def generate_pdf_bytes(persona: str, answer_text: str, analyzed_images=None, evidence_pages=None) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.add_font("Arial", "", FONT_PATH, uni=True)
    pdf.add_font("Arial", "B", FONT_PATH, uni=True)

    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 10, f"v-Mind — {persona}", ln=True)
    pdf.set_font("Arial", "", 9)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 6, "Akademik Yapay Zeka Asistanı Çıktısı", ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    def clean_latex(text):
        text = re.sub(r'\$\$(.*?)\$\$', r'\1', text)
        text = re.sub(r'\$(.*?)\$', r'\1', text)
        return text.replace(r'\times', 'x').replace(r'\cdot', '.')

    in_code = False
    pdf.set_font("Arial", "", 11)
    for line in answer_text.split("\n"):
        line = clean_latex(line.strip()).replace('\x00', '').replace('\ufeff', '')
        if not line:
            pdf.ln(3); continue
        if line.startswith("```"):
            in_code = not in_code
            pdf.set_font("Courier" if in_code else "Arial", "", 10 if in_code else 11)
            pdf.ln(2); continue
        if in_code:
            pdf.multi_cell(180, 6, line); continue
        if line.startswith("### "):
            pdf.set_font("Arial", "B", 14); pdf.multi_cell(180, 8, line[4:]); pdf.set_font("Arial", "", 11)
        elif line.startswith("## "):
            pdf.set_font("Arial", "B", 13); pdf.multi_cell(180, 8, line[3:]); pdf.set_font("Arial", "", 11)
        elif line.startswith("**") and line.endswith("**"):
            pdf.set_font("Arial", "B", 11); pdf.multi_cell(180, 7, line.strip("*")); pdf.set_font("Arial", "", 11)
        elif line.startswith("---"):
            pdf.ln(2); pdf.line(10, pdf.get_y(), 200, pdf.get_y()); pdf.ln(4)
        else:
            pdf.multi_cell(180, 7, line)

    if evidence_pages:
        from PIL import Image
        pdf.add_page()
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, "Kaynak Doküman Görselleri", ln=True)
        pdf.ln(5)
        for item in sorted(evidence_pages, key=lambda x: int(x[1]) if str(x[1]).isdigit() else 999):
            fh, page = item[0], item[1]
            page_int = int(page) if str(page).isdigit() else page
            img_path = os.path.join(BASE_DIR, "data", "static", "snapshots", f"{fh}_page_{page_int}.jpg")
            if os.path.exists(img_path):
                pdf.set_font("Arial", "B", 11)
                pdf.cell(0, 8, f"Sayfa: {page}", ln=True)
                tmp = f"_tmp_ev_{page}.jpg"
                try:
                    with Image.open(img_path) as im:
                        im.convert('RGB').save(tmp)
                    pdf.image(tmp, x=10, w=180)
                    pdf.ln(10)
                finally:
                    if os.path.exists(tmp): os.remove(tmp)

    if analyzed_images:
        from PIL import Image
        pdf.add_page()
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, "Görsel Analiz", ln=True)
        pdf.ln(5)
        for i, b64 in enumerate(analyzed_images):
            try:
                img_data = base64.b64decode(b64)
                tmp1, tmp2 = f"_tmp_vis_{i}.png", f"_tmp_vis_{i}.jpg"
                with open(tmp1, "wb") as f: f.write(img_data)
                with Image.open(tmp1) as im: im.convert('RGB').save(tmp2)
                pdf.image(tmp2, x=10, w=150)
                pdf.ln(10)
            finally:
                for t in [tmp1, tmp2]:
                    if os.path.exists(t): os.remove(t)

    result = pdf.output(dest="S")
    return bytes(result) if isinstance(result, bytearray) else result.encode("latin-1")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="v-Mind · Akademik Asistan",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════════════════════════════
#  CSS
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --c-bg:      #06080f;
  --c-surf:    #0b0f1a;
  --c-card:    #0f1623;
  --c-card2:   #131b2a;
  --c-b1:      #1a2540;
  --c-b2:      #243355;
  --c-blue:    #3b82f6;
  --c-purp:    #7c3aed;
  --c-pink:    #ec4899;
  --c-cyan:    #06b6d4;
  --c-t1:      #eef2ff;
  --c-t2:      #94a3c8;
  --c-t3:      #475569;
  --c-t4:      #1e2d45;
  --c-glow:    rgba(59,130,246,0.09);
  --c-glow2:   rgba(124,58,237,0.07);
  --r1:6px; --r2:12px; --r3:16px;
}

/* Reset */
*, *::before, *::after { box-sizing: border-box; }

html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > section,
[data-testid="stMain"],
[class*="css"] {
  font-family: 'DM Sans', sans-serif !important;
  background-color: var(--c-bg) !important;
  color: var(--c-t2) !important;
  -webkit-font-smoothing: antialiased;
}

/* Animated top line */
body::before {
  content: '';
  position: fixed; top: 0; left: 0; right: 0; height: 2px; z-index: 9999;
  background: linear-gradient(90deg, var(--c-blue), var(--c-purp), var(--c-pink), var(--c-cyan));
  background-size: 300% 100%;
  animation: topbar 5s linear infinite;
}
@keyframes topbar { 0%{background-position:0%} 100%{background-position:300%} }

/* Grid */
.stApp {
  background-image:
    linear-gradient(rgba(26,37,64,0.3) 1px, transparent 1px),
    linear-gradient(90deg, rgba(26,37,64,0.3) 1px, transparent 1px) !important;
  background-size: 48px 48px !important;
}

header[data-testid="stHeader"] {
  background: rgba(6,8,15,0.85) !important;
  backdrop-filter: blur(16px) !important;
  border-bottom: 1px solid var(--c-b1) !important;
}

.block-container {
  padding-top: 2.5rem !important;
  padding-bottom: 9rem !important;
  max-width: 860px !important;
}
/* ── Sidebar (Görünürlük ve Okunabilirlik Güncellemesi) ── */
section[data-testid="stSidebar"] {
  background: var(--c-surf) !important;
  border-right: 1px solid var(--c-b1) !important;
  box-shadow: 6px 0 30px rgba(0,0,0,0.5) !important;
}

section[data-testid="stSidebar"] > div {
  padding: 1.2rem 0.9rem 1rem !important;
}

section[data-testid="stSidebar"],
section[data-testid="stSidebar"] * {
  color: var(--c-t2) !important;
  font-family: 'DM Sans', sans-serif !important;
}

/* Sidebar Logo/Başlık */
section[data-testid="stSidebar"] h2 {
  font-family: 'Syne', sans-serif !important;
  font-size: 1.3rem !important; 
  font-weight: 800 !important;
  background: linear-gradient(120deg, var(--c-blue), var(--c-purp));
  -webkit-background-clip: text !important;
  -webkit-text-fill-color: transparent !important;
  background-clip: text !important;
  letter-spacing: -0.03em !important;
  margin: 0 0 4px !important;
}

/* "Geçmiş" gibi küçük başlıklar - Daha belirgin yapıldı */
section[data-testid="stSidebar"] h4 {
  font-size: 0.68rem !important; 
  font-weight: 700 !important;
  letter-spacing: 0.12em !important; 
  text-transform: uppercase !important;
  color: var(--c-blue) !important; /* Gri yerine mavi tonu ile canlandırıldı */
  margin: 20px 0 8px !important;
  opacity: 0.9;
}

section[data-testid="stSidebar"] hr {
  border: none !important;
  border-top: 1px solid var(--c-b1) !important;
  margin: 12px 0 !important;
}

/* Yeni Sohbet Butonu (Primary) */
section[data-testid="stSidebar"] button[kind="primary"] {
  background: linear-gradient(135deg, var(--c-blue), var(--c-purp)) !important;
  color: #ffffff !important; 
  border: none !important;
  border-radius: var(--r2) !important; 
  font-weight: 700 !important;
  font-size: 0.85rem !important; 
  padding: 12px 14px !important; 
  width: 100% !important;
  box-shadow: 0 4px 16px rgba(59,130,246,0.3) !important;
  transition: all 0.2s ease !important;
}

section[data-testid="stSidebar"] button[kind="primary"]:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 24px rgba(59,130,246,0.45) !important;
  filter: brightness(1.1);
}

/* Sohbet Geçmişi Butonları (Secondary) - Solukluk Giderildi */
section[data-testid="stSidebar"] button[kind="secondary"] {
  background: rgba(255, 255, 255, 0.03) !important; /* Çok hafif bir belirginlik */
  border: 1px solid transparent !important;
  border-radius: var(--r1) !important; 
  color: var(--c-t1) !important; /* Yazı rengi en parlak hale getirildi */
  font-size: 0.82rem !important; 
  text-align: left !important;
  padding: 10px 12px !important; 
  width: 100% !important;
  margin-bottom: 4px !important;
  box-shadow: none !important; 
  transition: all 0.2s ease !important;
}

section[data-testid="stSidebar"] button[kind="secondary"]:hover {
  background: var(--c-card) !important; 
  border-color: var(--c-b2) !important;
  color: var(--c-blue) !important; /* Hover yapınca mavi parlasın */
  transform: translateX(4px) !important;
}

/* Expander / Ayarlar Kısmı Düzeltmesi */
section[data-testid="stSidebar"] [data-testid="stExpander"] {
  border: 1px solid var(--c-b1) !important;
  background: transparent !important;
  margin-top: 10px !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] summary {
  color: var(--c-t1) !important; /* Başlık rengi soluktu, parlatıldı */
  font-size: 0.85rem !important;
  padding: 8px 0 !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
  color: var(--c-blue) !important;
}


/* ── Typography ── */
h1, h2, h3 {
  font-family: 'Syne', sans-serif !important;
  letter-spacing: -0.03em !important; color: var(--c-t1) !important;
}
h1 { font-size: 1.7rem !important; font-weight: 800 !important; }
h2 { font-size: 1.2rem !important;  font-weight: 700 !important; }
h3 { font-size: 1rem !important;    font-weight: 600 !important; }

.v-title {
  font-family: 'Syne', sans-serif;
  font-size: 3.8rem; font-weight: 800;
  letter-spacing: -0.05em; line-height: 1.0;
  text-align: center; margin-bottom: 10px;
  background: linear-gradient(135deg, var(--c-blue) 0%, var(--c-purp) 50%, var(--c-pink) 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.v-subtitle {
  text-align: center; font-size: 0.9rem;
  color: var(--c-t3); letter-spacing: 0.04em; margin-bottom: 40px;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
  border-radius: var(--r3) !important;
  padding: 16px 20px !important; margin-bottom: 12px !important; border: none !important;
}
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
  background: var(--c-card) !important;
  border: 1px solid var(--c-b1) !important;
  border-left: 3px solid var(--c-blue) !important;
  margin-left: 3rem !important;
}
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
  background: var(--c-surf) !important;
  border: 1px solid var(--c-b1) !important;
  border-left: 3px solid var(--c-purp) !important;
  margin-right: 3rem !important;
  box-shadow: 0 0 30px var(--c-glow2) !important;
}

/* ── Chat input ── */
[data-testid="stBottomBlockContainer"] {
  background: var(--c-bg) !important;
  padding: 16px 0 24px !important;
  /* backdrop-filter kaldırıldı — layout reflow'a ve cursor kaymasına yol açıyordu */
}
[data-testid="stChatInput"] {
  background: var(--c-card) !important;
  border: 1px solid var(--c-b2) !important;
  border-radius: var(--r3) !important;
  box-shadow: 0 8px 26px rgba(0,0,0,0.35) !important;
  /* transition kaldırıldı — focus değişiminde textarea reflow tetikliyordu */
}
[data-testid="stChatInput"]:focus-within {
  border-color: rgba(59,130,246,0.55) !important;
  box-shadow: 0 0 0 3px rgba(59,130,246,0.10), 0 8px 26px rgba(0,0,0,0.4) !important;
}
[data-testid="stChatInput"] textarea {
  color: var(--c-t1) !important;
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.9rem !important;
  line-height: 1.5 !important;
  /* resize: none — Streamlit zaten kontrol ediyor, bırakıyoruz */
}
[data-testid="stChatInput"] textarea::placeholder { color: var(--c-t3) !important; }

/* ── Buttons ── */
.stButton > button {
  background: var(--c-card2) !important; color: var(--c-t2) !important;
  border: 1px solid var(--c-b1) !important; border-radius: var(--r2) !important;
  font-family: 'DM Sans', sans-serif !important; font-weight: 500 !important;
  font-size: 0.82rem !important; padding: 8px 14px !important;
  transition: all 0.17s ease !important;
}
.stButton > button:hover {
  background: var(--c-card) !important; border-color: var(--c-b2) !important;
  color: var(--c-t1) !important; transform: translateY(-1px) !important;
  box-shadow: 0 4px 14px rgba(0,0,0,0.3) !important;
}
.stButton > button:active { transform: translateY(0) !important; }
.stButton > button:disabled {
  opacity: 0.35 !important; pointer-events: none !important; transform: none !important;
}
button[kind="primary"] {
  background: linear-gradient(135deg, var(--c-blue), var(--c-purp)) !important;
  color: #fff !important; border: none !important;
  box-shadow: 0 4px 16px rgba(59,130,246,0.24) !important; font-weight: 600 !important;
}
button[kind="primary"]:hover {
  box-shadow: 0 6px 22px rgba(59,130,246,0.38) !important;
  transform: translateY(-2px) !important; filter: brightness(1.07) !important;
}
button[kind="primary"]:disabled {
  opacity: 0.4 !important; pointer-events: none !important;
  transform: none !important; filter: none !important;
}
[data-testid="stDownloadButton"] button {
  background: rgba(59,130,246,0.07) !important;
  border: 1px solid rgba(59,130,246,0.22) !important; color: var(--c-blue) !important;
  border-radius: var(--r1) !important; font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.75rem !important; padding: 5px 12px !important;
  transition: all 0.17s !important;
}
[data-testid="stDownloadButton"] button:hover {
  background: rgba(59,130,246,0.14) !important; border-color: var(--c-blue) !important;
  transform: translateY(-1px) !important;
}

/* ── Badges ── */
.badge-wrap { margin-top: 12px; display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
.badge {
  display: inline-flex; align-items: center;
  background: rgba(59,130,246,0.07); color: #60a5fa;
  font-size: 0.69rem; font-family: 'JetBrains Mono', monospace;
  font-weight: 500; padding: 3px 9px; border-radius: 5px;
  border: 1px solid rgba(59,130,246,0.15); letter-spacing: 0.02em;
  white-space: nowrap; transition: all 0.14s;
}
.badge:hover { background: rgba(59,130,246,0.13); border-color: rgba(59,130,246,0.32); }

/* ── Alerts ── */
[data-testid="stAlert"] {
  background: var(--c-card) !important; border: 1px solid var(--c-b1) !important;
  border-radius: var(--r2) !important; font-size: 0.86rem !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
  background: var(--c-card) !important; border: 1px solid var(--c-b1) !important;
  border-radius: var(--r2) !important; overflow: hidden !important; margin-bottom: 5px !important;
}
[data-testid="stExpander"]:hover { border-color: var(--c-b2) !important; }
[data-testid="stExpander"] summary {
  color: var(--c-t2) !important; font-size: 0.83rem !important;
  font-weight: 500 !important; padding: 11px 14px !important;
}
[data-testid="stExpander"] summary:hover {
  color: var(--c-t1) !important; background: var(--c-card2) !important;
}
[data-testid="stExpander"] > div > div { padding: 4px 14px 13px !important; }

/* ── Tabs ── */
[data-testid="stTabs"] [role="tablist"] {
  background: var(--c-card) !important; border-radius: var(--r2) !important;
  border: 1px solid var(--c-b1) !important; padding: 3px !important; gap: 2px !important;
}
[data-testid="stTabs"] [role="tab"] {
  color: var(--c-t3) !important; border-radius: var(--r1) !important;
  font-size: 0.78rem !important; font-weight: 500 !important;
  padding: 6px 13px !important; transition: all 0.14s !important;
}
[data-testid="stTabs"] [role="tab"]:hover {
  color: var(--c-t2) !important; background: var(--c-card2) !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  background: linear-gradient(135deg, rgba(59,130,246,0.17), rgba(124,58,237,0.17)) !important;
  color: var(--c-t1) !important; border: 1px solid rgba(59,130,246,0.27) !important;
  font-weight: 600 !important;
}

/* ── Radio ── */
[data-testid="stRadio"] label {
  border-radius: var(--r1) !important; padding: 5px 9px !important;
  font-size: 0.83rem !important; transition: background 0.13s !important; cursor: pointer !important;
}
[data-testid="stRadio"] label:hover { background: var(--c-card2) !important; }

/* ── Selectbox ── */
[data-testid="stSelectbox"] [data-baseweb="select"] {
  background: var(--c-card) !important; border-color: var(--c-b1) !important;
  border-radius: var(--r2) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
  background: var(--c-card) !important; color: var(--c-t1) !important; font-size: 0.83rem !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
}
[data-testid="stFileUploader"] > div {
  background: var(--c-card) !important;
  border: 2px dashed var(--c-b2) !important;
  border-radius: var(--r3) !important;
  padding: 28px 20px !important;
  transition: all 0.25s ease !important;
  text-align: center !important;
}
[data-testid="stFileUploader"] > div:hover {
  border-color: var(--c-blue) !important;
  background: rgba(59,130,246,0.04) !important;
  box-shadow: 0 0 30px var(--c-glow), inset 0 0 20px rgba(59,130,246,0.03) !important;
  transform: translateY(-2px) !important;
}
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
  font-size: 0.78rem !important;
  color: var(--c-t3) !important;
}

/* Upload page kart stilleri */
.upload-card {
  background: var(--c-card);
  border: 1px solid var(--c-b1);
  border-radius: 20px;
  padding: 32px 28px;
  margin-bottom: 16px;
  position: relative;
  overflow: hidden;
}
.upload-card::before {
  content: '';
  position: absolute; top: 0; left: 0; right: 0; height: 1px;
  background: linear-gradient(90deg, transparent, var(--c-blue), var(--c-purp), transparent);
  opacity: 0.5;
}
.upload-card-skip {
  background: rgba(59,130,246,0.04);
  border: 1px solid rgba(59,130,246,0.18);
  border-radius: 16px;
  padding: 20px 24px;
  margin-top: 10px;
  cursor: pointer;
  transition: all 0.2s;
}
.upload-card-skip:hover {
  background: rgba(59,130,246,0.08);
  border-color: rgba(59,130,246,0.35);
  transform: translateY(-1px);
}
.lib-badge {
  display: inline-flex; align-items: center; gap: 6px;
  background: rgba(16,185,129,0.08); color: #34d399;
  border: 1px solid rgba(16,185,129,0.22);
  border-radius: 8px; padding: 4px 12px;
  font-size: 0.72rem; font-family: 'JetBrains Mono', monospace;
  font-weight: 600; letter-spacing: 0.04em;
  margin-bottom: 14px;
}
.lib-badge .dot {
  width: 6px; height: 6px; border-radius: 50%;
  background: #34d399;
  animation: pulse-dot 1.8s ease-in-out infinite;
}
@keyframes pulse-dot {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.4; transform: scale(0.7); }
}
.feat-row {
  display: flex; gap: 8px; flex-wrap: wrap; margin: 14px 0 0;
}
.feat-chip {
  background: var(--c-card2); border: 1px solid var(--c-b1);
  border-radius: 8px; padding: 4px 10px;
  font-size: 0.70rem; color: var(--c-t3);
  font-family: 'JetBrains Mono', monospace; letter-spacing: 0.02em;
}

/* ── Text input ── */
[data-testid="stTextInput"] input {
  background: var(--c-card) !important; border: 1px solid var(--c-b1) !important;
  border-radius: var(--r2) !important; color: var(--c-t1) !important;
  font-family: 'DM Sans', sans-serif !important; font-size: 0.86rem !important;
  padding: 10px 13px !important; transition: all 0.2s !important;
}
[data-testid="stTextInput"] input:focus {
  border-color: var(--c-blue) !important;
  box-shadow: 0 0 0 3px rgba(59,130,246,0.11) !important;
}
[data-testid="stTextInput"] input::placeholder { color: var(--c-t3) !important; }

/* ── Progress ── */
.stProgress > div > div {
  background: linear-gradient(90deg, var(--c-blue), var(--c-purp), var(--c-pink)) !important;
  background-size: 200% !important; animation: pbar 2s linear infinite !important;
  border-radius: 4px !important;
}
@keyframes pbar { 0%{background-position:100%} 100%{background-position:-100%} }

/* ── Misc ── */
[data-testid="stCheckbox"] label { font-size: 0.83rem !important; color: var(--c-t2) !important; }
[data-testid="stSpinner"] > div {
  border-top-color: var(--c-blue) !important;
  border-right-color: rgba(59,130,246,0.13) !important;
  border-bottom-color: rgba(59,130,246,0.13) !important;
  border-left-color: rgba(59,130,246,0.13) !important;
}
code {
  font-family: 'JetBrains Mono', monospace !important; background: var(--c-card2) !important;
  border: 1px solid var(--c-b1) !important; border-radius: 5px !important;
  font-size: 0.80rem !important; color: #93c5fd !important; padding: 1px 6px !important;
}
pre {
  font-family: 'JetBrains Mono', monospace !important; background: var(--c-card2) !important;
  border: 1px solid var(--c-b1) !important; border-radius: var(--r2) !important;
  font-size: 0.80rem !important; padding: 14px !important; overflow-x: auto !important;
}
.stCaption, [data-testid="stCaptionContainer"] {
  color: var(--c-t3) !important; font-size: 0.73rem !important;
}
hr { border: none !important; border-top: 1px solid var(--c-b1) !important; margin: 10px 0 !important; }
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--c-b2); border-radius: 8px; }
::-webkit-scrollbar-thumb:hover { background: var(--c-blue); }
* { scrollbar-width: thin; scrollbar-color: var(--c-b2) transparent; }
*:focus { outline: none !important; }
*:focus-visible {
  outline: 2px solid rgba(59,130,246,0.45) !important;
  outline-offset: 2px !important; border-radius: 4px !important;
}
@media (prefers-reduced-motion: reduce) {
  body::before, .stProgress > div > div { animation: none !important; }
  * { transition-duration: 0.01ms !important; }
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════

if "stage" not in st.session_state:
    st.session_state.stage = "LOGIN_STAGE"
if "username" not in st.session_state:
    st.session_state.username = ""
if "sessions" not in st.session_state:
    st.session_state.sessions = {}
if "active_session_id" not in st.session_state:
    st.session_state.active_session_id = None
if "pdf_panel_open" not in st.session_state:
    st.session_state.pdf_panel_open = False


# ══════════════════════════════════════════════════════════════════════════════
#  LOGIN STAGE
# ══════════════════════════════════════════════════════════════════════════════

if st.session_state.stage == "LOGIN_STAGE":

    st.markdown("<div class='v-title'>🧠 v-Mind</div>", unsafe_allow_html=True)
    st.markdown("<div class='v-subtitle'>Akademik Yapay Zeka Asistanı</div>", unsafe_allow_html=True)

    _, col, _ = st.columns([1, 1.1, 1])
    with col:
        st.markdown(
            "<p style='text-align:center;font-size:0.68rem;color:#1e2d45;"
            "letter-spacing:0.14em;text-transform:uppercase;"
            "font-family:JetBrains Mono,monospace;margin-bottom:16px;'>"
            "── Kullanıcı Girişi ──</p>",
            unsafe_allow_html=True
        )
        username_input = st.text_input(
            "user", placeholder="Kullanıcı adınızı girin…",
            key="login_user", label_visibility="collapsed"
        )
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        if st.button("Giriş Yap →", use_container_width=True, type="primary"):
            if username_input.strip():
                uname = sanitize_username(username_input.strip())
                st.session_state.username = uname
                loaded = load_sessions(uname)
                if loaded:
                    st.session_state.sessions = loaded
                    st.session_state.active_session_id = list(loaded.keys())[-1]
                else:
                    sid = str(uuid.uuid4())[:8]
                    st.session_state.sessions = {sid: {"title": "Yeni Sohbet", "messages": []}}
                    st.session_state.active_session_id = sid
                st.session_state.stage = "UPLOAD_STAGE"
                st.rerun()
            else:
                st.warning("Lütfen bir kullanıcı adı girin.")


# ══════════════════════════════════════════════════════════════════════════════
#  UPLOAD STAGE
# ══════════════════════════════════════════════════════════════════════════════

if st.session_state.stage == "UPLOAD_STAGE":

    st.markdown("<div class='v-title'>🧠 v-Mind</div>", unsafe_allow_html=True)
    st.markdown("<div class='v-subtitle'>Akademik Yapay Zeka Asistanı</div>", unsafe_allow_html=True)

    _, col, _ = st.columns([1, 1.8, 1])
    with col:

        existing_sources = get_all_sources()
        has_library = bool(existing_sources)

        # ── Mevcut Kütüphane Kartı ──
        if has_library:
            src_list_html = "".join(
                f"<span class='feat-chip'>📄 {s}</span>" for s in existing_sources
            )
            st.markdown(
                f"""
                <div class='upload-card'>
                  <div class='lib-badge'><span class='dot'></span> HAFİZA AKTİF</div>
                  <div style='font-size:1.05rem;font-weight:700;color:#eef2ff;
                    font-family:Syne,sans-serif;margin-bottom:6px;'>
                    📚 Mevcut Kütüphane
                  </div>
                  <div style='font-size:0.80rem;color:#475569;margin-bottom:12px;'>
                    {len(existing_sources)} doküman hafızada kayıtlı.
                    Yeni PDF yüklemeden doğrudan soru sorabilirsin.
                  </div>
                  <div class='feat-row'>{src_list_html}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            if st.button(
                "⚡  Konuşmaya Direkt Geç",
                use_container_width=True, type="primary", key="btn_skip_upload"
            ):
                st.session_state.stage = "CHAT_STAGE"
                st.rerun()

            st.markdown(
                "<div style='text-align:center;margin:18px 0 14px;'>"
                "<span style='font-size:0.72rem;color:#1e2d45;font-family:JetBrains Mono,monospace;"
                "letter-spacing:0.1em;'>────  veya yeni PDF ekle  ────</span></div>",
                unsafe_allow_html=True
            )

        # ── Yükleme Kartı ──
        st.markdown(
            """
            <div style='background:var(--c-card);border:1px solid var(--c-b1);
              border-radius:20px;padding:28px 24px 8px;margin-bottom:4px;position:relative;overflow:hidden;'>
              <div style='position:absolute;top:0;left:0;right:0;height:1px;
                background:linear-gradient(90deg,transparent,#3b82f6,#7c3aed,transparent);opacity:0.4;'></div>
              <div style='font-size:0.60rem;font-family:JetBrains Mono,monospace;
                color:#3b82f6;letter-spacing:0.13em;text-transform:uppercase;
                font-weight:700;margin-bottom:8px;'>PDF YÜKLE</div>
              <div style='font-size:1rem;font-weight:700;color:#eef2ff;
                font-family:Syne,sans-serif;margin-bottom:4px;'>
                🔬 Yeni Doküman Analiz Et
              </div>
              <div style='font-size:0.78rem;color:#475569;margin-bottom:16px;'>
                Makale, tez, kitap — yüklenen dosyalar kalıcı olarak hafızaya eklenir.
              </div>
            """,
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "pdf_drop_zone",
            type="pdf",
            label_visibility="collapsed",
            help="PDF, maks. 200 MB"
        )

        st.markdown("</div>", unsafe_allow_html=True)

        if uploaded_file:
            f_size = len(uploaded_file.getvalue()) / 1024
            size_str = f"{f_size/1024:.1f} MB" if f_size > 1024 else f"{f_size:.0f} KB"
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:10px;padding:10px 16px;"
                f"background:rgba(59,130,246,0.06);border:1px solid rgba(59,130,246,0.20);"
                f"border-radius:12px;margin:10px 0;'>"
                f"<span style='font-size:1.4rem;'>📄</span>"
                f"<div><div style='font-size:0.85rem;font-weight:600;color:#eef2ff;'>{uploaded_file.name}</div>"
                f"<div style='font-size:0.72rem;color:#475569;font-family:JetBrains Mono,monospace;'>"
                f"{size_str} • PDF</div></div>"
                f"</div>",
                unsafe_allow_html=True
            )
            if st.button(
                "🔬  Analiz Et & Hafızaya Ekle",
                use_container_width=True, type="primary", key="btn_analyze"
            ):
                progress = st.progress(0, text="📂 Dosya okunuyor…")
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    file_bytes = uploaded_file.getvalue()
                    tmp.write(file_bytes)
                    tmp_path = tmp.name
                try:
                    progress.progress(20, text="✂️ Metin parçalanıyor…")
                    chunks, file_hash = process_pdf(tmp_path, source_name=uploaded_file.name)
                    progress.progress(50, text="🧠 Embedding oluşturuluyor…")
                    added, _ = add_to_vector_store(chunks, file_hash)
                    progress.progress(85, text="💾 Kaydediliyor…")
                    uname = st.session_state.get("username", "anonim")
                    save_user_upload(uname, uploaded_file.name, file_bytes)
                    progress.progress(100, text="✅ Tamamlandı!")
                    if added:
                        st.success(f"✨ **{uploaded_file.name}** hafızaya eklendi!")
                    else:
                        st.info(f"ℹ️ **{uploaded_file.name}** zaten hafızada.")
                    time.sleep(0.8)
                    st.session_state.stage = "CHAT_STAGE"
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Hata: {e}")
                    progress.empty()
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)

        elif not has_library:
            st.markdown(
                "<div style='text-align:center;padding:12px 0 6px;'>"
                "<span style='font-size:0.75rem;color:#1e2d45;font-family:JetBrains Mono,monospace;'>"
                "⚠️ Hafızada doküman yok. Soru sormak için en az 1 PDF yükle.</span></div>",
                unsafe_allow_html=True
            )


# ══════════════════════════════════════════════════════════════════════════════
#  CHAT STAGE
# ══════════════════════════════════════════════════════════════════════════════

if st.session_state.stage == "CHAT_STAGE":

    is_generating = st.session_state.get("is_generating", False)
    selected_persona = list(PERSONAS.keys())[0]  # default, overridden in sidebar

    # ════════════════════ SIDEBAR ════════════════════
    with st.sidebar:

        st.markdown("## 🧠 v-Mind")
        uname_display = st.session_state.get("username", "?")
        st.markdown(
            f"<span style='font-size:0.66rem;color:#1e2d45;letter-spacing:0.1em;"
            f"text-transform:uppercase;font-family:JetBrains Mono,monospace;font-weight:600;'>"
            f"◉ {uname_display}</span>",
            unsafe_allow_html=True
        )
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

        def new_session_cb():
            sid = str(uuid.uuid4())[:8]
            st.session_state.sessions[sid] = {"title": "Yeni Sohbet", "messages": []}
            st.session_state.active_session_id = sid
            save_sessions(st.session_state.username, st.session_state.sessions)

        st.button("＋  Yeni Sohbet", key="btn_new",
                  on_click=new_session_cb, use_container_width=True,
                  type="primary", disabled=is_generating)

        st.divider()
        st.markdown("#### 💬 Geçmiş")

        active_sid = st.session_state.active_session_id
        for sid, sess in reversed(list(st.session_state.sessions.items())):
            raw = sess.get("title", "Sohbet")
            display = (raw[:25] + "…") if len(raw) > 25 else raw
            is_active = (sid == active_sid)

            def _switch(s=sid):
                st.session_state.active_session_id = s

            st.button(
                f"{'▸ ' if is_active else '  '}{display}",
                key=f"s_{sid}", on_click=_switch,
                use_container_width=True,
                type="primary" if is_active else "secondary",
                disabled=is_generating
            )

        st.divider()

        with st.expander("⚙️  Ayarlar", expanded=False):
            st.markdown("#### 🎭 Persona")
            selected_persona = st.radio(
                "persona_r", options=list(PERSONAS.keys()),
                index=0, label_visibility="collapsed", disabled=is_generating
            )
            st.caption(f"*{PERSONAS[selected_persona]['description']}*")

            st.markdown("#### ⚡ Mod")
            vision_mode = st.radio(
                "mod_r", options=["⚡ Hızlı (Turbo)", "👁️ Görsel (Deep Vision)"],
                index=0, label_visibility="collapsed", disabled=is_generating
            )
            st.session_state.vision_enabled = "Deep Vision" in vision_mode

            st.markdown("#### 📥 PDF")
            st.checkbox("Her yanıtta PDF oluştur", value=False,
                        key="pdf_download_enabled", disabled=is_generating)
            
            st.markdown("#### 📖 Önizleme")
            if st.button("📄 PDF Panelini " + ("Kapat" if st.session_state.pdf_panel_open else "Aç"), use_container_width=True):
                st.session_state.pdf_panel_open = not st.session_state.pdf_panel_open
                st.rerun()
            
            if st.session_state.pdf_panel_open:
                all_sources = get_all_sources()
                st.selectbox("Önizlenecek PDF:", ["— Seçiniz —"] + all_sources, key="pdf_panel_select")

        all_sources = get_all_sources()
        if all_sources:
            with st.expander("📚  Yüklü Dokümanlar", expanded=False):
                sel_pdf = st.selectbox(
                    "pdf_sel", options=["— Seçiniz —"] + all_sources,
                    key="pdf_preview_select", label_visibility="collapsed",
                    disabled=is_generating
                )
                if sel_pdf and sel_pdf != "— Seçiniz —":
                    pdf_prev_path = os.path.join(os.getcwd(), sel_pdf)
                    if os.path.exists(pdf_prev_path):
                        try:
                            from streamlit_pdf_viewer import pdf_viewer
                            pdf_viewer(pdf_prev_path, width=240)
                        except Exception:
                            st.caption("PDF önizleme mevcut değil.")

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            def _clear():
                sid = st.session_state.active_session_id
                if sid and sid in st.session_state.sessions:
                    st.session_state.sessions[sid]["messages"] = []
                    save_sessions(st.session_state.username, st.session_state.sessions)
            st.button("🗑️ Temizle", on_click=_clear,
                      use_container_width=True, disabled=is_generating)
        with c2:
            if st.button("📂 PDF Ekle", use_container_width=True, disabled=is_generating):
                st.session_state.stage = "UPLOAD_STAGE"
                st.rerun()

        st.markdown(
            "<div style='margin-top:14px;padding-top:10px;border-top:1px solid #1a2540;'>"
            "<span style='font-size:0.62rem;color:#1a2540;font-family:JetBrains Mono,monospace;"
            "letter-spacing:0.07em;line-height:2;display:block;'>"
            "v-MIND · FAZ 4.0<br>LM Studio · ChromaDB · FlashRank</span></div>",
            unsafe_allow_html=True
        )

    # ════════════════════ MAIN PANEL ════════════════════

    active_title = st.session_state.sessions.get(
        st.session_state.active_session_id, {}
    ).get("title", "Sohbet")

    st.markdown(
        f"<div style='display:flex;align-items:center;gap:10px;"
        f"margin-bottom:18px;padding-bottom:12px;border-bottom:1px solid #1a2540;'>"
        f"<span style='font-size:0.60rem;font-family:JetBrains Mono,monospace;"
        f"color:#3b82f6;letter-spacing:0.13em;text-transform:uppercase;font-weight:600;"
        f"background:rgba(59,130,246,0.08);border:1px solid rgba(59,130,246,0.18);"
        f"border-radius:4px;padding:2px 7px;'>● AKTİF</span>"
        f"<span style='font-size:0.96rem;font-weight:700;color:#eef2ff;"
        f"font-family:Syne,sans-serif;letter-spacing:-0.02em;'>{active_title}</span>"
        f"</div>",
        unsafe_allow_html=True
    )

    if st.session_state.get("pdf_panel_open"):
        col_main, col_pdf_preview = st.columns([1.1, 1], gap="medium")
    else:
        col_main = st.container()
        col_pdf_preview = None

    with col_main:
        active_messages = _active_messages()
        # ── Render history ──
        for msg in active_messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "user":
                    st.markdown(msg["content"])
                else:
                    content = msg["content"]
                    sources = msg.get("sources", [])

                    if isinstance(content, dict) and content:
                        images = msg.get("images", [])
                        if images:
                            with st.expander("📸 Analiz Edilen Görsel", expanded=False):
                                st.image(f"data:image/png;base64,{images[0]}", width=240)

                        if len(content) > 1:
                            tabs = st.tabs(list(content.keys()))
                            for i, (persona, text) in enumerate(content.items()):
                                with tabs[i]:
                                    st.markdown(text)
                                    if st.session_state.get("pdf_download_enabled"):
                                        try:
                                            pdf_b = generate_pdf_bytes(persona, text)
                                            safe = re.sub(r'[^\w]', '_', persona)
                                            st.download_button("⬇️ PDF İndir", pdf_b,
                                                file_name=f"vMind_{safe}.pdf", mime="application/pdf",
                                                key=f"dl_h_{i}_{id(msg)}")
                                        except Exception as e:
                                            st.caption(f"PDF hatası: {e}")
                        else:
                            persona, text = list(content.items())[0]
                            st.markdown(text)
                            if st.session_state.get("pdf_download_enabled"):
                                try:
                                    pdf_b = generate_pdf_bytes(persona, text,
                                        analyzed_images=msg.get("images", []),
                                        evidence_pages=msg.get("evidence", []))
                                    safe = re.sub(r'[^\w]', '_', persona)
                                    st.download_button("⬇️ PDF İndir", pdf_b,
                                        file_name=f"vMind_{safe}.pdf", mime="application/pdf",
                                        key=f"dl_h_{id(msg)}")
                                except Exception as e:
                                    st.caption(f"PDF hatası: {e}")
                    else:
                        st.markdown(content or "")

                    evidence = msg.get("evidence", [])
                    if evidence and st.session_state.get("vision_enabled"):
                        with st.expander("📄 Görsel Kanıtlar", expanded=True):
                            for item in sorted(evidence, key=lambda x: int(x[1]) if str(x[1]).isdigit() else 999):
                                fh, page = item[0], item[1]
                                src = item[2] if len(item) > 2 else ""
                                pi = int(page) if str(page).isdigit() else page
                                snap = os.path.join(BASE_DIR, "data", "static", "snapshots", f"{fh}_page_{pi}.jpg")
                                if os.path.exists(snap):
                                    st.image(snap, caption=f"Sayfa {pi}", use_column_width=True); st.divider()

                    if sources:
                        bh = "".join(f"<span class='badge'>📄 {s}</span>" for s in sources)
                        st.markdown(
                            f"<div class='badge-wrap'><small style='color:#1e2d45;font-size:0.66rem;"
                            f"font-family:JetBrains Mono,monospace;margin-right:4px;'>KAYNAKLAR</small>"
                            f"{bh}</div>", unsafe_allow_html=True
                        )

        # ── Chat input ──
        prompt = st.chat_input("Bir soru sorun…", disabled=is_generating)

    # ── PDF Preview Column ──
    if col_pdf_preview:
        with col_pdf_preview:
            st.markdown(
                "<div style='margin-bottom:10px; padding:10px; background:rgba(59,130,246,0.05); "
                "border:1px solid rgba(59,130,246,0.2); border-radius:8px;'>"
                "<span style='font-size:0.85rem; font-weight:700; color:#3b82f6;'>📖 PDF ÖNİZLEME</span>"
                "</div>", unsafe_allow_html=True
            )
            
            ps = st.session_state.get("pdf_preview_select", "— Seçiniz —")
            if ps and ps != "— Seçiniz —":
                pdf_p = os.path.join(os.getcwd(), ps)
                if os.path.exists(pdf_p):
                    try:
                        from streamlit_pdf_viewer import pdf_viewer
                        pdf_viewer(pdf_p, width=400)
                    except Exception as e:
                        st.error(f"Viewer hatası: {e}")
                else:
                    st.info("PDF dosyası bulunamadı.")
            else:
                st.info("Lütfen yan menüden bir PDF seçin.")

    if prompt:
        st.session_state.is_generating = True
        sid = st.session_state.active_session_id
        curr_msgs = st.session_state.sessions[sid]["messages"]

        # Note: We are now in a columns layout, so we handle user message differently if needed, 
        # but st.chat_message("user") should still work relative to where it's called.
        # However, to be safe, we re-run to make sure the message appears in col_main.

        st.chat_message("user").markdown(prompt)
        curr_msgs.append({"role": "user", "content": prompt})

        if len(curr_msgs) == 1:
            st.session_state.sessions[sid]["title"] = generate_session_title(prompt)

        chat_history = []
        for m in curr_msgs[:-1][-10:]:
            if m["role"] == "user":
                chat_history.append(("user", m["content"]))
            elif m["role"] == "assistant" and isinstance(m["content"], dict) and m["content"]:
                chat_history.append(("assistant", list(m["content"].values())[0]))

        responses_dict: dict = {}
        aggregated_sources: set = set()
        evidence_pages: set = set()

        assistant_msg = {"role": "assistant", "content": {}, "sources": [], "images": [], "evidence": []}
        curr_msgs.append(assistant_msg)
        save_sessions(st.session_state.username, st.session_state.sessions)

        with st.chat_message("assistant"):
            import contextlib
            try:
                vision_active = st.session_state.get("vision_enabled", False)

                # ── YOL 1: SOHBET DEVAMI (History Bypass) — ChromaDB'ye gitme ──
                HISTORY_KEYWORDS = [
                    "bunu", "onu", "bunu aç", "daha detaylı", "önceki", "az önce",
                    "yukarıdaki", "söylediğin", "bahsettiğin", "kısalt", "tekrar anlat",
                    "ingilizceye çevir", "türkçeye çevir", "maddelere ayır", "daha kısa",
                    "devam et", "ne demek istiyorsun", "açıkla", "yeniden yaz",
                    # Sohbet ve konuşma tabanlı ifadeler
                    "bu konuşma", "bu sohbet", "şuana kadar", "konuştuk", "söyledin",
                    "neler yapmalı", "ne yapmalı", "ne önerirsin", "söyle bana",
                    "hakkında ne", "bunun hakkında", "bu konuda", "peki",
                    "önerir misin", "tavsiye", "ne düşünüyorsun", "fikrin ne"
                ]
                # En az 1 onceki asistan cevabı var mı?
                has_prev_answer = any(m.get("role") == "assistant" and m.get("content") for m in curr_msgs[:-1])
                # Soru bir PDF adına (kaynak adına) açıkça atıfta bulunuyor mu?
                all_sources_lower = [s.lower().replace(".pdf", "") for s in get_all_sources()]
                has_pdf_reference = any(src in prompt.lower() for src in all_sources_lower if len(src) > 3)
                is_history_followup = (
                    has_prev_answer and
                    not has_pdf_reference and  # PDF adı geçmiyorsa sohbet devamı say
                    len(prompt.split()) <= 15 and
                    any(kw in prompt.lower() for kw in HISTORY_KEYWORDS)
                )

                # ── YOL 2: ÖZET TESPİTİ — Map-Reduce yönlendirmesi ──
                # Not: "genel", "anlat" gibi geniş kelimeler kaldırıldı — yanlış tetiklemeye yol açıyordu
                SUMMARY_KEYWORDS = [
                    "özet", "özetle", "özetler misin", "ne anlatıyor",
                    "tamamını özetle", "tümünü özetle", "tüm kitabı", "tüm belgeyi",
                    "summary", "summarize", "tüm pdf", "her bölümü", "bölüm bölüm",
                    "detaylı özetle", "kapsamlı özet"
                ]
                is_summary_request = any(kw in prompt.lower() for kw in SUMMARY_KEYWORDS)


                if is_history_followup:
                    # ── YOL 1: SOHBET HAFIZASINDAN YANITLA — ChromaDB'ye gitme ──
                    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
                    from langchain_core.output_parsers import StrOutputParser
                    from llm_chain import get_llm

                    history_llm = get_llm()
                    history_prompt = ChatPromptTemplate.from_messages([
                        ("system", """Sen yardımcı bir akademik asistansın. Kullanıcı sana daha önce verdiğin yanıt hakkında bir takip sorusu soruyor.
                        Sohbet geçmişine dayanarak cevap ver. PDF veya veritabanına gitme, sadece mevcut bilgini kullan.
                        Türkçe yanıt ver."""),
                        MessagesPlaceholder("chat_history"),
                        ("human", "{input}"),
                    ])
                    history_chain = history_prompt | history_llm | StrOutputParser()

                    streamed_text = ""
                    placeholder = st.empty()
                    for chunk in history_chain.stream({"input": prompt, "chat_history": chat_history}):
                        streamed_text += chunk
                        placeholder.markdown(streamed_text + "▌")
                    placeholder.markdown(streamed_text)

                    st.caption("🧠 Sohbet hafızasından yanıtlandı · Vektör arama kullanılmadı")
                    responses_dict[selected_persona] = streamed_text
                    assistant_msg["content"] = responses_dict

                elif is_summary_request:
                    # ── YOL 2: MAP-REDUCE ÖZET MOD ──
                    from llm_chain import run_map_reduce_summary
                    all_sources = get_all_sources()

                    # 1. Önce sidebar'da seçili PDF var mı?
                    source_filter = None
                    pdf_sel = st.session_state.get("pdf_preview_select")
                    if pdf_sel and pdf_sel != "— Seçiniz —":
                        source_filter = pdf_sel

                    # 2. Yoksa mesaj metninden PDF adını otomatik çıkar
                    if source_filter is None and all_sources:
                        prompt_lower = prompt.lower()
                        for src in all_sources:
                            src_stem = src.replace(".pdf", "").replace(".PDF", "").lower()
                            src_words = [w for w in re.split(r'[_\-\s]+', src_stem) if len(w) > 2]
                            if src_stem in prompt_lower or any(w in prompt_lower for w in src_words if len(w) > 3):
                                source_filter = src
                                break

                    final_summary = run_map_reduce_summary(source_filter=source_filter)
                    
                    st.markdown(final_summary)

                    # Rozet: Cache'den mi geldi yoksa yeni mi üretildi?
                    from llm_chain import get_summary_cache_path
                    cache_key = source_filter if source_filter else "__all__"
                    cache_path = get_summary_cache_path(cache_key)
                    import time as _time
                    just_written = (os.path.exists(cache_path) and
                                   (_time.time() - os.path.getmtime(cache_path)) < 5)
                    if just_written:
                        st.caption("⚡ Bu özet az önce üretildi ve önbelleğe kaydedildi. Bir sonraki soruda anında gelecek!")
                    else:
                        st.caption("⚡ Önbellekten okundu · LLM çağrılmadı")

                    responses_dict[selected_persona] = final_summary
                    assistant_msg["content"] = responses_dict

                    if st.session_state.get("pdf_download_enabled"):
                        try:
                            pdf_b = generate_pdf_bytes(selected_persona, final_summary)
                            safe = re.sub(r'[^\w]', '_', selected_persona)
                            st.download_button("⬇️ PDF İndir", pdf_b,
                                file_name=f"vMind_ozet_{safe}.pdf", mime="application/pdf",
                                key=f"dl_sum_{selected_persona}")
                        except Exception as e:
                            st.caption(f"PDF hatası: {e}")

                else:
                    # ── YOL 3: NORMAL QA / STREAMING (Derin Vektör Arama) ──
                    chain = get_qa_chain(persona_name=selected_persona, vision_enabled=vision_active)


                    stop_box = st.empty()
                    with stop_box:
                        if st.button("⏹️ Durdur", key=f"stop_{len(curr_msgs)}"):
                            st.session_state.is_generating = False
                            st.rerun()

                    streamed_text = ""
                    placeholder = st.empty()
                    all_analyzed_images = []
                    thumbnails_shown = False

                    ctx = st.spinner("👁️ Görsel analiz yapılıyor…") if vision_active else contextlib.nullcontext()

                    with ctx:
                        for chunk in chain.stream({"input": prompt, "chat_history": chat_history}):
                            imgs = chunk.get("analyzed_images", [])
                            if imgs and not thumbnails_shown:
                                thumbnails_shown = True
                                all_analyzed_images = imgs
                                st.caption("📸 Analiz edilen görsel:")
                                st.image(f"data:image/png;base64,{imgs[0]}", width=240)

                            streamed_text += chunk.get("answer", "")
                            placeholder.markdown(streamed_text + "▌")

                            for doc in chunk.get("context", []):
                                src  = doc.metadata.get("source", "?")
                                page = doc.metadata.get("page", "?")
                                fh   = doc.metadata.get("file_hash", "")
                                aggregated_sources.add(f"{src} · S{page}")
                                if fh and page != "?":
                                    evidence_pages.add((fh, page, src))

                            responses_dict[selected_persona] = streamed_text
                            assistant_msg["content"] = responses_dict
                            if all_analyzed_images: assistant_msg["images"] = all_analyzed_images
                            if evidence_pages:       assistant_msg["evidence"] = list(evidence_pages)
                            if aggregated_sources:   assistant_msg["sources"] = sorted(aggregated_sources)

                    placeholder.markdown(streamed_text)
                    stop_box.empty()
                    st.caption("🔍 PDF veritabanında derin arama yapıldı · Vektör + Rerank")
                    responses_dict[selected_persona] = streamed_text
                    assistant_msg["content"] = responses_dict

                    if st.session_state.get("pdf_download_enabled"):
                        try:
                            pdf_b = generate_pdf_bytes(selected_persona, streamed_text,
                                analyzed_images=all_analyzed_images,
                                evidence_pages=list(evidence_pages))
                            safe = re.sub(r'[^\w]', '_', selected_persona)
                            st.download_button("⬇️ PDF İndir", pdf_b,
                                file_name=f"vMind_{safe}.pdf", mime="application/pdf",
                                key=f"dl_new_{selected_persona}")
                        except Exception as e:
                            st.caption(f"PDF hatası: {e}")

            except ValueError as ve:
                err = str(ve); st.markdown(err); responses_dict[selected_persona] = err
            except Exception as e:
                err = f"❌ Hata: {e}"; st.markdown(err); responses_dict[selected_persona] = err

            if evidence_pages and st.session_state.get("vision_enabled"):
                with st.expander("📄 Görsel Kanıtlar", expanded=True):
                    for item in sorted(evidence_pages, key=lambda x: int(x[1]) if str(x[1]).isdigit() else 999):
                        fh, page = item[0], item[1]
                        src = item[2] if len(item) > 2 else ""
                        pi = int(page) if str(page).isdigit() else page
                        snap = os.path.join(BASE_DIR, "data", "static", "snapshots", f"{fh}_page_{pi}.jpg")
                        if os.path.exists(snap):
                            st.image(snap, caption=f"Sayfa {pi}", use_column_width=True); st.divider()
                        elif src:
                            try:
                                import fitz
                                pp = os.path.abspath(src)
                                if os.path.exists(pp):
                                    doc = fitz.open(pp)
                                    if 0 <= pi - 1 < len(doc):
                                        pix = doc[pi-1].get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
                                        os.makedirs(os.path.dirname(snap), exist_ok=True)
                                        pix.save(snap)
                                        st.image(snap, caption=f"Sayfa {pi}", use_column_width=True); st.divider()
                                    doc.close(); continue
                            except Exception as ex:
                                print("snap gen err:", ex)
                            st.warning(f"Sayfa {pi} görseli bulunamadı.")
                        else:
                            st.warning(f"Sayfa {pi} görseli bulunamadı.")

            sources_list = sorted(aggregated_sources)
            if sources_list:
                bh = "".join(f"<span class='badge'>📄 {s}</span>" for s in sources_list)
                st.markdown(
                    f"<div class='badge-wrap'><small style='color:#1e2d45;font-size:0.66rem;"
                    f"font-family:JetBrains Mono,monospace;margin-right:4px;'>KAYNAKLAR</small>"
                    f"{bh}</div>", unsafe_allow_html=True
                )

        st.session_state.is_generating = False

        if len(curr_msgs) > 50:
            curr_msgs.pop(0); curr_msgs.pop(0)

        save_sessions(st.session_state.username, st.session_state.sessions)