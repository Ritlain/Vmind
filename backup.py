import os
import base64
import io
import tempfile
import sys
import streamlit as st
from fpdf import FPDF
#SADECE BAZI PY DOSYLARAINI SAVE TUTMAK İÇİN YAPTIGIM BİR DOSYA
# core modüllerini path'e ekle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'))

from pdf_processor import process_pdf
from vector_store import add_to_vector_store, get_vector_store, get_all_sources
from llm_chain import get_qa_chain
from system_prompts import PERSONAS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # AILEARN/

import re, json, uuid, shutil, time

# ─────────────────────────────── USER HELPERS ────────────────────────────── #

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
                {"role": "system", "content": "Türkçe olarak, verilen mesajı 3-5 kelimelik çok kısa bir başlığa özetle. Sadece başlık yaz, başka hiçbir şey ekleme."},
                {"role": "user", "content": first_message[:200]}
            ],
            "max_tokens": 20,
            "temperature": 0.3,
            "stream": False
        }
        resp = requests.post("http://localhost:1234/v1/chat/completions", json=payload, timeout=5)
        title = resp.json()["choices"][0]["message"]["content"].strip()
        return title[:60] if title else fallback
    except Exception:
        return fallback

# ─────────────────── PDF EXPORT HELPER ──────────────────────────── #
FONT_PATH = r"C:\Windows\Fonts\arial.ttf"

def generate_pdf_bytes(persona: str, answer_text: str, analyzed_images: list = None, evidence_pages: list = None) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.add_font("Arial", "",  FONT_PATH, uni=True)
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

    import re
    def clean_latex(text: str) -> str:
        text = re.sub(r'\$\$(.*?)\$\$', r'\1', text)
        text = re.sub(r'\$(.*?)\$', r'\1', text)
        text = text.replace(r'\times', 'x')
        text = text.replace(r'\cdot', '.')
        return text

    in_code_block = False
    pdf.set_font("Arial", "", 11)
    for line in answer_text.split("\n"):
        line = line.strip()
        line = clean_latex(line)
        line = str(line).replace('\x00', '').replace('\ufeff', '')
        if not line:
            pdf.ln(3)
            continue
        if line.startswith("```"):
            in_code_block = not in_code_block
            if in_code_block:
                pdf.set_font("Courier", "", 10)
                pdf.ln(2)
            else:
                pdf.set_font("Arial", "", 11)
                pdf.ln(2)
            continue
        if in_code_block:
            pdf.multi_cell(w=180, h=6, text=line)
            continue
        if line.startswith("### "):
            pdf.set_font("Arial", "B", 14)
            pdf.multi_cell(w=180, h=8, text=line[4:])
            pdf.set_font("Arial", "", 11)
        elif line.startswith("## "):
            pdf.set_font("Arial", "B", 13)
            pdf.multi_cell(w=180, h=8, text=line[3:])
            pdf.set_font("Arial", "", 11)
        elif line.startswith("**") and line.endswith("**"):
            pdf.set_font("Arial", "B", 11)
            pdf.multi_cell(w=180, h=7, text=line.strip("*"))
            pdf.set_font("Arial", "", 11)
        elif line.startswith("---"):
            pdf.ln(2)
            pdf.line(10, pdf.get_y(), 200, pdf.get_y())
            pdf.ln(4)
        else:
            pdf.multi_cell(w=180, h=7, text=line)

    if evidence_pages:
        pdf.add_page()
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, "Kaynak Doküman Görselleri (Kanitlar)", ln=True)
        pdf.ln(5)
        import os
        from PIL import Image
        for item in sorted(evidence_pages, key=lambda x: int(x[1]) if str(x[1]).isdigit() else 999):
            fh = item[0]
            page = item[1]
            page_int = int(page) if str(page).isdigit() else page
            img_path = os.path.join(BASE_DIR, "static", "snapshots", f"{fh}_page_{page_int}.jpg")
            if os.path.exists(img_path):
                pdf.set_font("Arial", "B", 11)
                pdf.cell(0, 8, f"Sayfa: {page}", ln=True)
                temp_pdf_img = f"temp_pdf_img_{page}.jpg"
                try:
                    with Image.open(img_path) as im:
                        rgb_im = im.convert('RGB')
                        rgb_im.save(temp_pdf_img)
                    pdf.image(temp_pdf_img, x=10, y=None, w=180)
                    if os.path.exists(temp_pdf_img):
                        os.remove(temp_pdf_img)
                except Exception as e:
                    print(f"Error converting and embedding evidence image: {e}")
                pdf.ln(10)

    if analyzed_images:
        import os, base64
        from PIL import Image
        pdf.add_page()
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, "Bağlamsal Görsel Analiz Şeması", ln=True)
        pdf.ln(5)
        for i, b64 in enumerate(analyzed_images):
            try:
                img_data = base64.b64decode(b64)
                tmp_path = f"temp_image_{i}.jpg"
                with open(tmp_path, "wb") as f:
                    f.write(img_data)
                temp_pdf_img = f"temp_pdf_vision_{i}.jpg"
                with Image.open(tmp_path) as im:
                    rgb_im = im.convert('RGB')
                    rgb_im.save(temp_pdf_img)
                pdf.image(temp_pdf_img, x=10, y=None, w=150)
                pdf.ln(10)
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                if os.path.exists(temp_pdf_img):
                    os.remove(temp_pdf_img)
            except Exception as e:
                print(f"Vision resmi PDF'e eklenirken hata: {e}")

    result = pdf.output(dest="S")
    if isinstance(result, bytearray):
        return bytes(result)
    return result.encode("latin-1")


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
#  MODERN DARK THEME CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;1,400&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* ── Design Tokens ── */
:root {
  --bg-void:        #05080F;
  --bg-base:        #080C14;
  --bg-surface:     #0C1018;
  --bg-card:        #10151F;
  --bg-card-hover:  #141A26;
  --bg-elevated:    #181F2E;
  --border-dim:     #141C28;
  --border-soft:    #1A2438;
  --border-active:  #243349;
  --border-glow:    rgba(56, 139, 253, 0.4);
  --accent-1:       #388BFD;
  --accent-2:       #7C3AED;
  --accent-3:       #F472B6;
  --accent-4:       #06B6D4;
  --accent-green:   #10B981;
  --text-bright:    #EEF2FF;
  --text-primary:   #C9D5E8;
  --text-secondary: #6B7FA3;
  --text-muted:     #3A4A63;
  --text-dim:       #1E2D42;
  --glow-blue:      rgba(56, 139, 253, 0.12);
  --glow-purple:    rgba(124, 58, 237, 0.10);
  --glow-pink:      rgba(244, 114, 182, 0.08);
  --radius-sm:      8px;
  --radius-md:      12px;
  --radius-lg:      16px;
  --radius-xl:      20px;
}

/* ── Global ── */
html, body, [class*="css"] {
  font-family: 'DM Sans', sans-serif !important;
  background-color: var(--bg-void) !important;
  color: var(--text-primary) !important;
  -webkit-font-smoothing: antialiased;
}

/* Animated top gradient line */
.stApp::after {
  content: '';
  position: fixed;
  top: 0; left: 0; right: 0;
  height: 1px;
  background: linear-gradient(
    90deg,
    transparent 0%,
    var(--accent-1) 20%,
    var(--accent-2) 50%,
    var(--accent-3) 80%,
    transparent 100%
  );
  background-size: 200% 100%;
  animation: topline 6s ease-in-out infinite alternate;
  z-index: 9999;
}
@keyframes topline {
  0%   { background-position: 0% 0%; opacity: 0.6; }
  100% { background-position: 200% 0%; opacity: 1; }
}

/* Subtle grid background */
.stApp {
  background-image:
    linear-gradient(var(--border-dim) 1px, transparent 1px),
    linear-gradient(90deg, var(--border-dim) 1px, transparent 1px);
  background-size: 40px 40px;
  background-position: center center;
}

/* ── Header ── */
header[data-testid="stHeader"] {
  background: rgba(5, 8, 15, 0.8) !important;
  backdrop-filter: blur(20px) !important;
  border-bottom: 1px solid var(--border-soft) !important;
}

/* ── Block container ── */
.block-container {
  padding-top: 2rem !important;
  padding-bottom: 8rem !important;
  max-width: 880px !important;
}

/* ══════════════════════════════════════════════
   SIDEBAR
══════════════════════════════════════════════ */
section[data-testid="stSidebar"] {
  background: var(--bg-surface) !important;
  border-right: 1px solid var(--border-soft) !important;
  box-shadow: 8px 0 40px rgba(0, 0, 0, 0.6) !important;
}
section[data-testid="stSidebar"] > div {
  padding-top: 1rem !important;
}
section[data-testid="stSidebar"] * {
  color: var(--text-secondary) !important;
  font-family: 'DM Sans', sans-serif !important;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4 {
  color: var(--text-primary) !important;
  font-family: 'Syne', sans-serif !important;
  letter-spacing: -0.02em !important;
}

/* Sidebar brand h2 — gradient text */
section[data-testid="stSidebar"] h2 {
  font-size: 1.4rem !important;
  font-weight: 800 !important;
  background: linear-gradient(135deg, var(--accent-1) 0%, var(--accent-2) 60%, var(--accent-3) 100%);
  -webkit-background-clip: text !important;
  -webkit-text-fill-color: transparent !important;
  background-clip: text !important;
  margin-bottom: 2px !important;
}

/* Sidebar divider */
section[data-testid="stSidebar"] hr {
  border: none !important;
  border-top: 1px solid var(--border-soft) !important;
  margin: 12px 0 !important;
}

/* Sidebar section headers */
section[data-testid="stSidebar"] h4 {
  font-size: 0.68rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.12em !important;
  text-transform: uppercase !important;
  color: var(--text-muted) !important;
  margin: 16px 0 8px 0 !important;
}

/* ── New Chat button (primary) ── */
section[data-testid="stSidebar"] button[kind="primary"] {
  background: linear-gradient(135deg, var(--accent-1), var(--accent-2)) !important;
  color: #fff !important;
  border: none !important;
  border-radius: var(--radius-md) !important;
  font-family: 'DM Sans', sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.85rem !important;
  letter-spacing: 0.01em !important;
  padding: 10px 16px !important;
  box-shadow: 0 4px 20px rgba(56, 139, 253, 0.3) !important;
  transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
  position: relative !important;
  overflow: hidden !important;
}
section[data-testid="stSidebar"] button[kind="primary"]::before {
  content: '';
  position: absolute;
  top: 0; left: -100%; width: 100%; height: 100%;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent);
  transition: left 0.4s ease;
}
section[data-testid="stSidebar"] button[kind="primary"]:hover::before {
  left: 100%;
}
section[data-testid="stSidebar"] button[kind="primary"]:hover {
  box-shadow: 0 6px 28px rgba(56, 139, 253, 0.45) !important;
  transform: translateY(-1px) !important;
}

/* ── Session history buttons (secondary) ── */
section[data-testid="stSidebar"] button[kind="secondary"] {
  background: transparent !important;
  border: 1px solid transparent !important;
  border-radius: var(--radius-sm) !important;
  color: var(--text-secondary) !important;
  font-size: 0.82rem !important;
  font-weight: 400 !important;
  text-align: left !important;
  padding: 9px 12px !important;
  box-shadow: none !important;
  transition: all 0.18s ease !important;
  width: 100% !important;
}
section[data-testid="stSidebar"] button[kind="secondary"]:hover {
  background: var(--bg-card) !important;
  border-color: var(--border-active) !important;
  color: var(--text-primary) !important;
  transform: translateX(3px) !important;
}

/* ══════════════════════════════════════════════
   TYPOGRAPHY
══════════════════════════════════════════════ */
h1 {
  font-family: 'Syne', sans-serif !important;
  color: var(--text-bright) !important;
  font-size: 1.7rem !important;
  font-weight: 800 !important;
  letter-spacing: -0.03em !important;
}
h2 {
  font-family: 'Syne', sans-serif !important;
  color: var(--text-primary) !important;
  font-size: 1.25rem !important;
  font-weight: 700 !important;
  letter-spacing: -0.02em !important;
}
h3 {
  font-family: 'Syne', sans-serif !important;
  color: var(--text-primary) !important;
  font-size: 1rem !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em !important;
}
p, li, span {
  font-family: 'DM Sans', sans-serif !important;
  line-height: 1.65 !important;
}

/* ── Landing title ── */
.v-title {
  font-family: 'Syne', sans-serif;
  font-size: 4rem;
  font-weight: 800;
  letter-spacing: -0.05em;
  background: linear-gradient(
    135deg,
    var(--accent-1) 0%,
    var(--accent-2) 45%,
    var(--accent-3) 100%
  );
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  text-align: center;
  line-height: 1.0;
  margin-bottom: 8px;
}
.v-subtitle {
  text-align: center;
  color: var(--text-muted);
  font-size: 0.95rem;
  font-weight: 400;
  letter-spacing: 0.03em;
  margin-bottom: 44px;
  font-family: 'DM Sans', sans-serif;
}

/* ══════════════════════════════════════════════
   CHAT MESSAGES
══════════════════════════════════════════════ */
[data-testid="stChatMessage"] {
  border-radius: var(--radius-lg) !important;
  padding: 18px 22px !important;
  margin-bottom: 14px !important;
  transition: all 0.2s ease !important;
}
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
  background: var(--bg-card) !important;
  border: 1px solid var(--border-soft) !important;
  border-left: 2px solid var(--accent-1) !important;
  margin-left: 2.5rem !important;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.3) !important;
}
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
  background: var(--bg-surface) !important;
  border: 1px solid var(--border-soft) !important;
  border-left: 2px solid var(--accent-2) !important;
  margin-right: 2.5rem !important;
  box-shadow:
    0 2px 12px rgba(0, 0, 0, 0.3),
    0 0 40px var(--glow-purple) !important;
}

/* ── Avatar icons ── */
[data-testid="chatAvatarIcon-user"],
[data-testid="chatAvatarIcon-assistant"] {
  border-radius: 8px !important;
}

/* ══════════════════════════════════════════════
   CHAT INPUT
══════════════════════════════════════════════ */
[data-testid="stBottomBlockContainer"] {
  background: linear-gradient(
    to top,
    var(--bg-void) 60%,
    rgba(5, 8, 15, 0.95) 80%,
    transparent 100%
  ) !important;
  padding-bottom: 28px !important;
  padding-top: 20px !important;
  backdrop-filter: blur(16px) !important;
}
[data-testid="stChatInput"] {
  background: var(--bg-card) !important;
  border: 1px solid var(--border-active) !important;
  border-radius: var(--radius-lg) !important;
  box-shadow:
    0 0 0 1px rgba(56, 139, 253, 0.08),
    0 8px 32px rgba(0, 0, 0, 0.4),
    inset 0 1px 0 rgba(255, 255, 255, 0.03) !important;
  transition: all 0.25s ease !important;
}
[data-testid="stChatInput"]:focus-within {
  border-color: rgba(56, 139, 253, 0.6) !important;
  box-shadow:
    0 0 0 3px rgba(56, 139, 253, 0.12),
    0 8px 40px rgba(0, 0, 0, 0.5) !important;
}
[data-testid="stChatInput"] textarea {
  color: var(--text-primary) !important;
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.9rem !important;
  line-height: 1.5 !important;
}
[data-testid="stChatInput"] textarea::placeholder {
  color: var(--text-muted) !important;
}

/* ══════════════════════════════════════════════
   BUTTONS
══════════════════════════════════════════════ */
.stButton > button {
  background: var(--bg-elevated) !important;
  color: var(--text-secondary) !important;
  border: 1px solid var(--border-soft) !important;
  border-radius: var(--radius-md) !important;
  font-family: 'DM Sans', sans-serif !important;
  font-weight: 500 !important;
  font-size: 0.83rem !important;
  padding: 8px 16px !important;
  transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
  letter-spacing: 0.01em !important;
}
.stButton > button:hover {
  background: var(--bg-card-hover) !important;
  border-color: var(--border-active) !important;
  color: var(--text-primary) !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3) !important;
}
.stButton > button:active {
  transform: translateY(0px) !important;
}
button[kind="primary"] {
  background: linear-gradient(135deg, var(--accent-1), var(--accent-2)) !important;
  color: #fff !important;
  border: none !important;
  box-shadow: 0 4px 20px rgba(56, 139, 253, 0.25) !important;
}
button[kind="primary"]:hover {
  box-shadow: 0 6px 28px rgba(56, 139, 253, 0.4) !important;
}

/* ── Download button ── */
[data-testid="stDownloadButton"] button {
  background: rgba(56, 139, 253, 0.07) !important;
  border: 1px solid rgba(56, 139, 253, 0.2) !important;
  color: #60A5FA !important;
  border-radius: var(--radius-sm) !important;
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.77rem !important;
  font-weight: 500 !important;
  padding: 6px 14px !important;
  letter-spacing: 0.02em !important;
  transition: all 0.2s ease !important;
}
[data-testid="stDownloadButton"] button:hover {
  background: rgba(56, 139, 253, 0.15) !important;
  border-color: var(--accent-1) !important;
  box-shadow: 0 0 16px rgba(56, 139, 253, 0.2) !important;
  transform: translateY(-1px) !important;
}

/* ══════════════════════════════════════════════
   SOURCE BADGES
══════════════════════════════════════════════ */
.badge-wrap { margin-top: 14px; }
.badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  background: rgba(56, 139, 253, 0.06);
  color: #60A5FA;
  font-size: 0.71rem;
  font-weight: 500;
  font-family: 'JetBrains Mono', monospace;
  padding: 3px 10px;
  border-radius: 6px;
  margin: 3px 4px 3px 0;
  border: 1px solid rgba(56, 139, 253, 0.15);
  letter-spacing: 0.02em;
  transition: all 0.15s ease;
}
.badge:hover {
  background: rgba(56, 139, 253, 0.12);
  border-color: rgba(56, 139, 253, 0.3);
}

/* ══════════════════════════════════════════════
   ALERTS / INFO BOXES
══════════════════════════════════════════════ */
[data-testid="stAlert"] {
  background: var(--bg-card) !important;
  border: 1px solid var(--border-soft) !important;
  border-radius: var(--radius-md) !important;
  color: var(--text-secondary) !important;
  font-size: 0.87rem !important;
}

/* ══════════════════════════════════════════════
   EXPANDER
══════════════════════════════════════════════ */
[data-testid="stExpander"] {
  background: var(--bg-card) !important;
  border: 1px solid var(--border-soft) !important;
  border-radius: var(--radius-md) !important;
  overflow: hidden !important;
  transition: border-color 0.2s ease !important;
}
[data-testid="stExpander"]:hover {
  border-color: var(--border-active) !important;
}
[data-testid="stExpander"] summary {
  color: var(--text-secondary) !important;
  font-weight: 500 !important;
  font-size: 0.85rem !important;
  padding: 12px 16px !important;
  transition: all 0.15s ease !important;
}
[data-testid="stExpander"] summary:hover {
  color: var(--text-primary) !important;
  background: var(--bg-card-hover) !important;
}
[data-testid="stExpander"] > div > div {
  padding: 4px 16px 16px !important;
}

/* ══════════════════════════════════════════════
   TABS
══════════════════════════════════════════════ */
[data-testid="stTabs"] [role="tablist"] {
  background: var(--bg-card) !important;
  border-radius: var(--radius-md) !important;
  padding: 4px !important;
  gap: 3px !important;
  border: 1px solid var(--border-soft) !important;
}
[data-testid="stTabs"] [role="tab"] {
  color: var(--text-muted) !important;
  border-radius: var(--radius-sm) !important;
  font-size: 0.8rem !important;
  font-weight: 500 !important;
  padding: 6px 14px !important;
  transition: all 0.15s ease !important;
  font-family: 'DM Sans', sans-serif !important;
}
[data-testid="stTabs"] [role="tab"]:hover {
  color: var(--text-secondary) !important;
  background: var(--bg-elevated) !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  background: linear-gradient(135deg, rgba(56,139,253,0.15), rgba(124,58,237,0.15)) !important;
  color: #93C5FD !important;
  border: 1px solid rgba(56, 139, 253, 0.25) !important;
  box-shadow: 0 2px 8px rgba(56, 139, 253, 0.1) !important;
}

/* ══════════════════════════════════════════════
   RADIO
══════════════════════════════════════════════ */
[data-testid="stRadio"] {
  gap: 4px !important;
}
[data-testid="stRadio"] label {
  border-radius: var(--radius-sm) !important;
  padding: 6px 10px !important;
  transition: all 0.15s ease !important;
  font-size: 0.85rem !important;
  font-family: 'DM Sans', sans-serif !important;
  cursor: pointer !important;
}
[data-testid="stRadio"] label:hover {
  background: var(--bg-elevated) !important;
}

/* ══════════════════════════════════════════════
   SELECTBOX
══════════════════════════════════════════════ */
[data-testid="stSelectbox"] [data-baseweb="select"] {
  background: var(--bg-card) !important;
  border-color: var(--border-soft) !important;
  border-radius: var(--radius-md) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
  background: var(--bg-card) !important;
  color: var(--text-primary) !important;
  font-size: 0.85rem !important;
}

/* ══════════════════════════════════════════════
   FILE UPLOADER
══════════════════════════════════════════════ */
[data-testid="stFileUploader"] {
  background: var(--bg-card) !important;
  border: 2px dashed var(--border-active) !important;
  border-radius: var(--radius-lg) !important;
  transition: all 0.2s ease !important;
}
[data-testid="stFileUploader"]:hover {
  border-color: rgba(56, 139, 253, 0.5) !important;
  background: var(--bg-card-hover) !important;
  box-shadow: 0 0 24px var(--glow-blue) !important;
}

/* ══════════════════════════════════════════════
   TEXT INPUT
══════════════════════════════════════════════ */
[data-testid="stTextInput"] input {
  background: var(--bg-card) !important;
  border: 1px solid var(--border-soft) !important;
  border-radius: var(--radius-md) !important;
  color: var(--text-primary) !important;
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.88rem !important;
  transition: all 0.2s ease !important;
}
[data-testid="stTextInput"] input:focus {
  border-color: var(--accent-1) !important;
  box-shadow: 0 0 0 3px rgba(56, 139, 253, 0.1) !important;
}

/* ══════════════════════════════════════════════
   PROGRESS BAR
══════════════════════════════════════════════ */
.stProgress > div > div {
  background: linear-gradient(90deg, var(--accent-1), var(--accent-2), var(--accent-3)) !important;
  background-size: 200% 100% !important;
  animation: progressShimmer 2s linear infinite !important;
  border-radius: 4px !important;
}
@keyframes progressShimmer {
  0%   { background-position: 100% 0%; }
  100% { background-position: -100% 0%; }
}

/* ══════════════════════════════════════════════
   CHECKBOX
══════════════════════════════════════════════ */
[data-testid="stCheckbox"] label {
  font-size: 0.85rem !important;
  color: var(--text-secondary) !important;
  font-family: 'DM Sans', sans-serif !important;
}

/* ══════════════════════════════════════════════
   SPINNER
══════════════════════════════════════════════ */
[data-testid="stSpinner"] > div {
  border-top-color: var(--accent-1) !important;
  border-right-color: rgba(56, 139, 253, 0.2) !important;
  border-bottom-color: rgba(56, 139, 253, 0.2) !important;
  border-left-color: rgba(56, 139, 253, 0.2) !important;
}

/* ══════════════════════════════════════════════
   CODE BLOCKS
══════════════════════════════════════════════ */
code {
  font-family: 'JetBrains Mono', monospace !important;
  background: var(--bg-elevated) !important;
  border: 1px solid var(--border-soft) !important;
  border-radius: 5px !important;
  font-size: 0.82rem !important;
  color: #93C5FD !important;
  padding: 1px 6px !important;
}
pre {
  font-family: 'JetBrains Mono', monospace !important;
  background: var(--bg-elevated) !important;
  border: 1px solid var(--border-soft) !important;
  border-radius: var(--radius-md) !important;
  font-size: 0.82rem !important;
  color: var(--text-primary) !important;
  padding: 16px !important;
}

/* ══════════════════════════════════════════════
   CAPTIONS & SMALL TEXT
══════════════════════════════════════════════ */
.stCaption, [data-testid="stCaptionContainer"] {
  color: var(--text-muted) !important;
  font-size: 0.75rem !important;
  font-family: 'DM Sans', sans-serif !important;
}

/* ══════════════════════════════════════════════
   DIVIDER
══════════════════════════════════════════════ */
hr {
  border: none !important;
  border-top: 1px solid var(--border-dim) !important;
  margin: 12px 0 !important;
}

/* ══════════════════════════════════════════════
   SCROLLBAR
══════════════════════════════════════════════ */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
  background: var(--border-active);
  border-radius: 10px;
}
::-webkit-scrollbar-thumb:hover {
  background: rgba(56, 139, 253, 0.5);
}

/* ══════════════════════════════════════════════
   FOCUS
══════════════════════════════════════════════ */
*:focus { outline: none !important; }
*:focus-visible {
  outline: 2px solid rgba(56, 139, 253, 0.4) !important;
  outline-offset: 2px !important;
  border-radius: 4px !important;
}

/* ══════════════════════════════════════════════
   MULTISELECT
══════════════════════════════════════════════ */
[data-testid="stMultiSelect"] [data-baseweb="select"] {
  background: var(--bg-card) !important;
  border-color: var(--border-soft) !important;
  border-radius: var(--radius-md) !important;
}

/* ══════════════════════════════════════════════
   SUCCESS / WARNING / ERROR STATES
══════════════════════════════════════════════ */
[data-testid="stAlert"][data-baseweb="notification"] {
  border-radius: var(--radius-md) !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────── SESSION STATE ─────────────────────────────── #
if "stage" not in st.session_state:
    st.session_state.stage = "LOGIN_STAGE"
if "username" not in st.session_state:
    st.session_state.username = ""
if "sessions" not in st.session_state:
    st.session_state.sessions = {}
if "active_session_id" not in st.session_state:
    st.session_state.active_session_id = None

def _active_messages():
    sid = st.session_state.active_session_id
    if sid and sid in st.session_state.sessions:
        return st.session_state.sessions[sid]["messages"]
    return []


# ══════════════════════════════════════════════════════════════════════════════
#  LOGIN STAGE
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.stage == "LOGIN_STAGE":
    st.markdown("<div class='v-title'>🧠 v-Mind</div>", unsafe_allow_html=True)
    st.markdown("<div class='v-subtitle'>Akademik Yapay Zeka Asistanı</div>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    _, col, _ = st.columns([1, 1.2, 1])
    with col:
        try:
            from streamlit_google_auth import Authenticate

            authenticator = Authenticate(
                secret_credentials_path='google_credentials.json',
                cookie_name='vmind_auth_cookie',
                cookie_key='this_is_secret_key_vmind',
                redirect_uri='http://localhost:8501',
            )
            authenticator.check_authentification()

            if st.session_state.get('connected'):
                raw_name = st.session_state.get('user_info', {}).get('name', 'Kullanici')
                uname = sanitize_username(raw_name) if raw_name else "Kullanici"
                st.session_state.username = uname
                loaded = load_sessions(uname)
                if loaded:
                    st.session_state.sessions = loaded
                    last_sid = list(loaded.keys())[-1]
                    st.session_state.active_session_id = last_sid
                else:
                    sid = str(uuid.uuid4())[:8]
                    st.session_state.sessions = {sid: {"title": "Yeni Sohbet", "messages": []}}
                    st.session_state.active_session_id = sid
                st.success(f"Hoş geldiniz, {uname}!")
                st.session_state.stage = "UPLOAD_STAGE"
                time.sleep(1)
                st.rerun()
            else:
                st.markdown("<div style='text-align:center;color:#6B7FA3;font-size:0.9rem;'>Sisteme giriş yapmak için Google hesabınızı kullanın.</div>", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                authenticator.login()
                st.caption("Not: Yönlendirildikten sonra tekrar bu sayfaya döneceksiniz.")

        except Exception as e:
            st.warning("⚠️ Google Login yapılandırması eksik.")
            st.error(f"Detay: {e}")
            st.info("Kök dizinde `google_credentials.json` dosyasını yapılandırmanız gerekmektedir.")
            with st.expander("Geliştirici Girişi (Fallback)", expanded=False):
                username_input = st.text_input("Kullanıcı Adı", key="fallback_user")
                if st.button("Test Girişi Yap", use_container_width=True):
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


# ══════════════════════════════════════════════════════════════════════════════
#  UPLOAD STAGE
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.stage == "UPLOAD_STAGE":

    st.markdown("<div class='v-title'>🧠 v-Mind</div>", unsafe_allow_html=True)
    st.markdown("<div class='v-subtitle'>Kalıcı Hafızalı Akademik Yapay Zeka Asistanı</div>", unsafe_allow_html=True)

    _, col, _ = st.columns([1, 2, 1])
    with col:
        if os.path.exists("chroma_db"):
            st.success("✅ Hafızada önceden işlenmiş dokümanlar mevcut.")
            if st.button("📚 Mevcut Kütüphaneyle Sohbete Başla", use_container_width=True):
                st.session_state.stage = "CHAT_STAGE"
                st.rerun()
            st.markdown("<br>", unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "**PDF dosyanızı yükleyin** — makale, tez, kitap, rapor…",
            type="pdf",
            help="Yüklenen dosyalar kalıcı olarak hafızaya eklenir."
        )

        if uploaded_file:
            if st.button("🔬 Analiz Et & Hafızaya Ekle", use_container_width=True, type="primary"):
                progress = st.progress(0, text="Dosya okunuyor…")
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    file_bytes = uploaded_file.getvalue()
                    tmp_file.write(file_bytes)
                    tmp_path = tmp_file.name
                try:
                    progress.progress(25, text="Metin parçalanıyor…")
                    chunks, file_hash = process_pdf(tmp_path, source_name=uploaded_file.name)
                    progress.progress(55, text="Zihin haritası çıkarılıyor… (embedding)")
                    added, _ = add_to_vector_store(chunks, file_hash)
                    progress.progress(90, text="Dosya kaydediliyor…")
                    uname = st.session_state.get("username", "anonim")
                    save_user_upload(uname, uploaded_file.name, file_bytes)
                    progress.progress(100, text="Tamamlandı!")
                    if added:
                        st.success(f"✨ **{uploaded_file.name}** başarıyla hafızaya eklendi!")
                    else:
                        st.info(f"ℹ️ **{uploaded_file.name}** zaten hafızada. Yeniden işlenmedi.")
                    time.sleep(0.8)
                    st.session_state.stage = "CHAT_STAGE"
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Hata: {e}")
                    progress.empty()
                finally:
                    os.unlink(tmp_path)


# ══════════════════════════════════════════════════════════════════════════════
#  CHAT STAGE
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.stage == "CHAT_STAGE":
    is_generating = st.session_state.get("is_generating", False)

    # ── Sidebar ── #
    with st.sidebar:
        # Brand
        st.markdown("## 🧠 v-Mind")
        uname = st.session_state.get("username", "?")
        st.markdown(
            f"<span style='font-size:0.72rem;color:#3A4A63;letter-spacing:0.08em;"
            f"text-transform:uppercase;font-weight:600;font-family:JetBrains Mono,monospace;'>"
            f"● {uname}</span>",
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        def new_session_cb():
            sid = str(uuid.uuid4())[:8]
            st.session_state.sessions[sid] = {"title": "Yeni Sohbet", "messages": []}
            st.session_state.active_session_id = sid
            save_sessions(st.session_state.username, st.session_state.sessions)

        st.button(
            "＋  Yeni Sohbet",
            key="btn_new_chat",
            on_click=new_session_cb,
            use_container_width=True,
            type="primary",
            disabled=is_generating
        )

        st.divider()

        # Session history
        st.markdown("#### 💬 Geçmiş")
        active_sid = st.session_state.active_session_id
        for sid, sess in reversed(list(st.session_state.sessions.items())):
            title = sess.get("title", "Sohbet")
            if len(title) > 28:
                title = title[:25] + "…"
            is_active = (sid == active_sid)
            prefix = "▸ " if is_active else "  "

            def switch_cb(s=sid):
                st.session_state.active_session_id = s

            st.button(
                f"{prefix}{title}",
                key=f"sess_{sid}",
                on_click=switch_cb,
                use_container_width=True,
                type="primary" if is_active else "secondary",
                disabled=is_generating
            )

        st.divider()

        # Settings
        with st.expander("⚙️  Ayarlar", expanded=False):
            st.markdown("#### 🎭 Persona")
            selected_persona = st.radio(
                "Persona",
                options=list(PERSONAS.keys()),
                index=0,
                label_visibility="collapsed",
                disabled=is_generating
            )
            st.caption(f"*{PERSONAS[selected_persona]['description']}*")

            st.markdown("#### ⚡ Analiz Modu")
            vision_mode = st.radio(
                "Mod",
                options=["⚡ Hızlı Yanıt (Turbo)", "👁️ Görsel Destekli (Deep Vision)"],
                index=0,
                label_visibility="collapsed",
                disabled=is_generating
            )
            st.session_state.vision_enabled = "Deep Vision" in vision_mode

            st.markdown("#### 📥 PDF")
            st.checkbox(
                "Her yanıtta PDF indir",
                value=False,
                key="pdf_download_enabled",
                disabled=is_generating
            )

        # Documents
        all_sources = get_all_sources()
        if all_sources:
            with st.expander("📚  Yüklü Dokümanlar", expanded=False):
                selected_pdf_name = st.selectbox(
                    "PDF",
                    options=["— Seçiniz —"] + all_sources,
                    key="pdf_preview_select",
                    label_visibility="collapsed",
                    disabled=is_generating
                )
                if selected_pdf_name and selected_pdf_name != "— Seçiniz —":
                    pdf_path = os.path.join(os.getcwd(), selected_pdf_name)
                    if os.path.exists(pdf_path):
                        try:
                            from streamlit_pdf_viewer import pdf_viewer
                            pdf_viewer(pdf_path, width=250)
                        except Exception:
                            st.caption("PDF görüntülenemiyor.")

        st.divider()

        col1, col2 = st.columns(2)
        with col1:
            def clear_session_cb():
                sid = st.session_state.active_session_id
                if sid and sid in st.session_state.sessions:
                    st.session_state.sessions[sid]["messages"] = []
                    save_sessions(st.session_state.username, st.session_state.sessions)
            st.button("🗑️  Temizle", on_click=clear_session_cb, use_container_width=True, disabled=is_generating)
        with col2:
            if st.button("📂  PDF Ekle", use_container_width=True, disabled=is_generating):
                st.session_state.stage = "UPLOAD_STAGE"
                st.rerun()

        # Footer
        st.markdown("""
        <div style='margin-top:16px;padding:12px 0 4px;border-top:1px solid #141C28;'>
          <div style='font-size:0.68rem;color:#1E2D42;font-family:JetBrains Mono,monospace;
                      letter-spacing:0.06em;line-height:1.8;'>
            v-MIND · FAZ 4.0<br>
            <span style='color:#141C28;'>LM Studio · ChromaDB · FlashRank</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Main Chat Panel ── #
    active_title = st.session_state.sessions.get(
        st.session_state.active_session_id, {}
    ).get("title", "Sohbet")

    st.markdown(f"""
    <div style='display:flex;align-items:center;gap:12px;margin-bottom:16px;
                padding-bottom:14px;border-bottom:1px solid #141C28;'>
      <span style='font-size:0.65rem;font-family:JetBrains Mono,monospace;
                   color:#388BFD;letter-spacing:0.12em;text-transform:uppercase;
                   font-weight:600;background:rgba(56,139,253,0.08);
                   border:1px solid rgba(56,139,253,0.15);border-radius:5px;
                   padding:2px 8px;'>● AKTİF</span>
      <span style='font-size:1rem;font-weight:600;color:#EEF2FF;
                   font-family:Syne,sans-serif;letter-spacing:-0.02em;'>
        {active_title}
      </span>
    </div>
    """, unsafe_allow_html=True)

    if not selected_persona:
        st.warning("⚠️ Sol menüden persona seçin.")

    active_messages = _active_messages()

    # ── Render message history ── #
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
                            st.image(f"data:image/png;base64,{images[0]}", width=250)

                    if len(content) > 1:
                        tabs = st.tabs(list(content.keys()))
                        for i, (persona, text) in enumerate(content.items()):
                            with tabs[i]:
                                st.markdown(text)
                                if st.session_state.get("pdf_download_enabled", False):
                                    try:
                                        pdf_bytes = generate_pdf_bytes(persona, text)
                                        safe_name = persona.replace(" ", "_").replace("🕵️","").replace("☕","").replace("🚀","").replace("⚡","").strip()
                                        active_pdf = st.session_state.get("pdf_preview_select", "")
                                        dl_name = f"Analiz_{active_pdf.replace('.pdf', '')}_{safe_name}.pdf" if active_pdf and active_pdf != "— Seçiniz —" else f"vMind_{safe_name}.pdf"
                                        st.download_button(label="⬇️ PDF İndir", data=pdf_bytes, file_name=dl_name, mime="application/pdf", key=f"dl_hist_{i}_{id(msg)}")
                                    except Exception as e:
                                        st.caption(f"⚠️ PDF oluşturulamadı: {e}")
                    elif len(content) == 1:
                        persona, text = list(content.items())[0]
                        st.markdown(text)
                        if st.session_state.get("pdf_download_enabled", False):
                            try:
                                pdf_bytes = generate_pdf_bytes(persona, text, analyzed_images=msg.get("images", []), evidence_pages=msg.get("evidence", []))
                                safe_name = persona.replace(" ", "_").replace("🕵️","").replace("☕","").replace("🚀","").replace("⚡","").strip()
                                active_pdf = st.session_state.get("pdf_preview_select", "")
                                dl_name = f"Analiz_{active_pdf.replace('.pdf', '')}_{safe_name}.pdf" if active_pdf and active_pdf != "— Seçiniz —" else f"vMind_{safe_name}.pdf"
                                st.download_button(label="⬇️ PDF İndir", data=pdf_bytes, file_name=dl_name, mime="application/pdf", key=f"dl_hist_{id(msg)}")
                            except Exception as e:
                                st.caption(f"⚠️ PDF oluşturulamadı: {e}")
                else:
                    st.markdown(content)

                # Visual evidence
                evidence = msg.get("evidence", [])
                vision_enabled = st.session_state.get("vision_enabled", False)
                if evidence and vision_enabled:
                    with st.expander("📄 Görsel Kanıtlar", expanded=True):
                        for item in sorted(evidence, key=lambda x: int(x[1]) if str(x[1]).isdigit() else 999):
                            fh = item[0]
                            page = item[1]
                            src = item[2] if len(item) > 2 else ""
                            page_int = int(page) if str(page).isdigit() else page
                            p = os.path.join(BASE_DIR, "static", "snapshots", f"{fh}_page_{page_int}.jpg")
                            if os.path.exists(p):
                                st.image(p, caption=f"Sayfa {page_int}", use_column_width=True)
                                st.divider()
                            else:
                                success = False
                                if src:
                                    try:
                                        import fitz
                                        pdf_path = os.path.abspath(src)
                                        if os.path.exists(pdf_path):
                                            doc = fitz.open(pdf_path)
                                            page_index = int(page_int) - 1
                                            if 0 <= page_index < len(doc):
                                                pix = doc[page_index].get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
                                                os.makedirs(os.path.dirname(p), exist_ok=True)
                                                pix.save(p, "jpg")
                                                st.image(p, caption=f"Sayfa {page_int}", use_column_width=True)
                                                st.divider()
                                                success = True
                                            doc.close()
                                    except Exception as e:
                                        print("Snapshot error:", e)
                                if not success:
                                    st.warning(f"Sayfa {page_int} görseli bulunamadı.")

                # Source badges
                if sources:
                    badges = "".join(f"<span class='badge'>📄 {s}</span>" for s in sources)
                    st.markdown(
                        f"<div class='badge-wrap'>"
                        f"<small style='color:#3A4A63;font-size:0.72rem;font-family:JetBrains Mono,monospace;'>KAYNAKLAR </small>"
                        f"{badges}</div>",
                        unsafe_allow_html=True
                    )

    # ── Chat input ── #
    prompt = st.chat_input("Bir soru sorun…", disabled=is_generating)

    if prompt:
        if not selected_persona:
            st.warning("Lütfen önce sol menüden persona seçin.")
        else:
            st.session_state.is_generating = True
            sid = st.session_state.active_session_id
            curr_msgs = st.session_state.sessions[sid]["messages"]

            st.chat_message("user").markdown(prompt)
            curr_msgs.append({"role": "user", "content": prompt})

            if len(curr_msgs) == 1:
                title = generate_session_title(prompt)
                st.session_state.sessions[sid]["title"] = title

            MAX_HISTORY = 10
            recent_messages = curr_msgs[:-1][-MAX_HISTORY:]
            chat_history = []
            for m in recent_messages:
                if m["role"] == "user":
                    chat_history.append(("user", m["content"]))
                elif m["role"] == "assistant" and isinstance(m["content"], dict):
                    first = list(m["content"].values())[0] if m["content"] else ""
                    if first:
                        chat_history.append(("assistant", first))

            responses_dict: dict = {}
            aggregated_sources: set = set()
            evidence_pages: set = set()

            assistant_msg = {
                "role": "assistant",
                "content": {},
                "sources": [],
                "images": [],
                "evidence": []
            }
            curr_msgs.append(assistant_msg)
            save_sessions(st.session_state.username, st.session_state.sessions)

            with st.chat_message("assistant"):
                import contextlib
                try:
                    vision_active = st.session_state.get("vision_enabled", False)
                    chain = get_qa_chain(persona_name=selected_persona, vision_enabled=vision_active)
                    invoke_input = {"input": prompt, "chat_history": chat_history}

                    stop_container = st.empty()
                    with stop_container:
                        if st.button("⏹️ Durdur", key=f"stop_{len(curr_msgs)}"):
                            st.session_state.is_generating = False
                            st.rerun()

                    streamed_text = ""
                    placeholder = st.empty()
                    thumbnails_rendered = False
                    all_analyzed_images = []

                    spinner_ctx = (
                        st.spinner("👁️ Görsel analiz yapılıyor…")
                        if vision_active
                        else contextlib.nullcontext()
                    )

                    with spinner_ctx:
                        for chunk in chain.stream(invoke_input):
                            imgs = chunk.get("analyzed_images", [])
                            if imgs and not thumbnails_rendered:
                                thumbnails_rendered = True
                                all_analyzed_images = imgs
                                st.caption("📸 Analiz edilen görsel:")
                                st.image(f"data:image/png;base64,{imgs[0]}", width=250)

                            token = chunk.get("answer", "")
                            streamed_text += token
                            placeholder.markdown(streamed_text + "▌")

                            for doc in chunk.get("context", []):
                                src  = doc.metadata.get("source", "Bilinmeyen")
                                page = doc.metadata.get("page", "?")
                                fh   = doc.metadata.get("file_hash", "")
                                aggregated_sources.add(f"{src} · S{page}")
                                if fh and page != "?":
                                    evidence_pages.add((fh, page, src))

                            responses_dict[selected_persona] = streamed_text
                            assistant_msg["content"] = responses_dict
                            if all_analyzed_images: assistant_msg["images"] = all_analyzed_images
                            if evidence_pages: assistant_msg["evidence"] = list(evidence_pages)
                            if aggregated_sources: assistant_msg["sources"] = sorted(aggregated_sources)

                    placeholder.markdown(streamed_text)
                    responses_dict[selected_persona] = streamed_text
                    assistant_msg["content"] = responses_dict
                    stop_container.empty()

                    if st.session_state.get("pdf_download_enabled", False):
                        try:
                            pdf_bytes = generate_pdf_bytes(
                                selected_persona, streamed_text,
                                analyzed_images=all_analyzed_images if 'all_analyzed_images' in locals() else [],
                                evidence_pages=list(evidence_pages) if 'evidence_pages' in locals() else []
                            )
                            safe_name = selected_persona.replace(" ", "_").replace("🕵️","").replace("☕","").replace("🚀","").replace("⚡","").strip()
                            active_pdf = st.session_state.get("pdf_preview_select", "")
                            dl_name = f"Analiz_{active_pdf.replace('.pdf', '')}_{safe_name}.pdf" if active_pdf and active_pdf != "— Seçiniz —" else f"vMind_{safe_name}.pdf"
                            st.download_button(label="⬇️ PDF İndir", data=pdf_bytes, file_name=dl_name, mime="application/pdf", key=f"dl_new_{selected_persona}")
                        except Exception as e:
                            st.caption(f"⚠️ PDF oluşturulamadı: {e}")

                except ValueError as ve:
                    err = str(ve)
                    st.markdown(err)
                    responses_dict[selected_persona] = err
                except Exception as e:
                    err = f"❌ Hata: {e}"
                    st.markdown(err)
                    responses_dict[selected_persona] = err

                # Evidence after generation
                vision_active = st.session_state.get("vision_enabled", False)
                if evidence_pages and vision_active:
                    with st.expander("📄 Görsel Kanıtlar", expanded=True):
                        for item in sorted(evidence_pages, key=lambda x: int(x[1]) if str(x[1]).isdigit() else 999):
                            fh = item[0]
                            page = item[1]
                            src = item[2] if len(item) > 2 else ""
                            page_int = int(page) if str(page).isdigit() else page
                            p = os.path.join(BASE_DIR, "static", "snapshots", f"{fh}_page_{page_int}.jpg")
                            if os.path.exists(p):
                                st.image(p, caption=f"Sayfa {page_int}", use_column_width=True)
                                st.divider()
                            else:
                                success = False
                                if src:
                                    try:
                                        import fitz
                                        pdf_path = os.path.abspath(src)
                                        if os.path.exists(pdf_path):
                                            doc = fitz.open(pdf_path)
                                            if 0 <= (int(page_int) - 1) < len(doc):
                                                pix = doc[int(page_int) - 1].get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
                                                os.makedirs(os.path.dirname(p), exist_ok=True)
                                                pix.save(p, "jpg")
                                                st.image(p, caption=f"Sayfa {page_int}", use_column_width=True)
                                                st.divider()
                                                success = True
                                            doc.close()
                                    except Exception as e:
                                        print("Snapshot gen error:", e)
                                if not success:
                                    st.warning(f"Sayfa {page_int} görseli bulunamadı.")

                # Source badges
                sources_list = sorted(aggregated_sources)
                if sources_list:
                    badges = "".join(f"<span class='badge'>📄 {s}</span>" for s in sources_list)
                    st.markdown(
                        f"<div class='badge-wrap'>"
                        f"<small style='color:#3A4A63;font-size:0.72rem;font-family:JetBrains Mono,monospace;'>KAYNAKLAR </small>"
                        f"{badges}</div>",
                        unsafe_allow_html=True
                    )

            st.session_state.is_generating = False

            if len(curr_msgs) > 50:
                curr_msgs.pop(0)
                curr_msgs.pop(0)

            save_sessions(st.session_state.username, st.session_state.sessions)