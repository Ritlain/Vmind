import re
import os

with open('app.py', 'r', encoding='utf-8') as f:
    text = f.read()

# Pattern isolates everything from `# ── Sidebar ── #` to `active_messages = _active_messages()`
sidebar_pattern = re.compile(r'    # ── Sidebar ── #\n    with st\.sidebar:.*?# ── Aktif oturum mesajları ──\n    active_messages = _active_messages\(\)\n', re.DOTALL)

new_structure = """    col_left, col_mid, col_right = st.columns([1, 3, 1], gap="small")

    # ── Left Panel: Session History ── #
    with col_left:
        with st.container(height=800):
            st.markdown("#### 💬 Sohbet Geçmişi")
            def new_session_cb():
                import uuid
                sid = str(uuid.uuid4())[:8]
                st.session_state.sessions[sid] = {"title": "Yeni Sohbet", "messages": []}
                st.session_state.active_session_id = sid
                save_sessions(st.session_state.username, st.session_state.sessions)

            st.button("➕ Yeni Sohbet", key="btn_new_chat", on_click=new_session_cb, use_container_width=True)
            st.markdown("<script>parent.document.querySelector('[data-testid=\\"column\\"]:nth-of-type(1) .stButton > button').classList.add('new-chat-btn');</script>", unsafe_allow_html=True)
            
            active_sid = st.session_state.active_session_id
            for sid, sess in reversed(list(st.session_state.sessions.items())):
                title = sess.get("title", "Sohbet")
                if len(title) > 30: title = title[:27] + "..."
                is_active = (sid == active_sid)
                btn_label = f"▶️ {title}" if is_active else f"💬 {title}"
                def switch_cb(s=sid):
                    st.session_state.active_session_id = s
                st.button(btn_label, key=f"sess_{sid}", on_click=switch_cb, use_container_width=True, type="primary" if is_active else "secondary")

    # ── Right Panel: Settings ── #
    with col_right:
        with st.container(height=800):
            uname = st.session_state.get("username", "?")
            st.markdown("## 🧠 v-Mind")
            st.caption(f"👤 {uname}")
            st.divider()

            st.markdown("#### 🎭 Aktif Persona")
            selected_persona = st.radio("Persona", options=list(PERSONAS.keys()), index=0, label_visibility="collapsed")
            st.caption(f"*{PERSONAS[selected_persona]['description']}*")
            st.divider()

            st.markdown("#### ⚙️ Analiz Modu")
            vision_mode = st.radio("Ynt:", options=["⚡ Hızlı Yanıt (Turbo)", "👁️ Görsel Destekli (Deep Vision)"], index=0, label_visibility="collapsed")
            st.session_state.vision_enabled = "Deep Vision" in vision_mode
            st.divider()

            def clear_session_cb():
                sid = st.session_state.active_session_id
                if sid and sid in st.session_state.sessions:
                    st.session_state.sessions[sid]["messages"] = []
                    save_sessions(st.session_state.username, st.session_state.sessions)
            st.button("🗑️ Sohbeti Temizle", on_click=clear_session_cb, use_container_width=True)
            if st.button("📂 Yeni PDF", use_container_width=True):
                st.session_state.stage = "UPLOAD_STAGE"
                st.rerun()
            st.divider()

            all_sources = get_all_sources()
            if all_sources:
                st.markdown("#### 📚 Yüklü Dokümanlar")
                selected_pdf_name = st.selectbox("PDF", options=["— Seçiniz —"] + all_sources, key="pdf_preview_select", label_visibility="collapsed")
                if selected_pdf_name and selected_pdf_name != "— Seçiniz —":
                    pdf_path = os.path.join(os.getcwd(), selected_pdf_name)
                    if os.path.exists(pdf_path):
                        try:
                            from streamlit_pdf_viewer import pdf_viewer
                            with st.expander("📄 PDF Önizleme", expanded=True):
                                pdf_viewer(pdf_path, width=280)
                        except Exception:
                            st.caption("PDF Görüntülenemiyor")
            st.divider()
            st.caption("v-Mind Faz 4.0")

    # ── Middle Panel: Chat Area ── #
    with col_mid:
        active_title = st.session_state.sessions.get(st.session_state.active_session_id, {}).get("title", "Sohbet")
        st.markdown(f"### 💬 {active_title}")
        if not selected_persona: st.warning("⚠️ Sağ menüden persona seçin.")
        
        active_messages = _active_messages()
"""

text = sidebar_pattern.sub(new_structure, text)

lines = text.split("\n")
start_idx = -1
for i, line in enumerate(lines):
    if "    # ── Render history ── #" in line:
        start_idx = i
        break

if start_idx != -1:
    for i in range(start_idx, len(lines)):
        if lines[i].startswith("    "):
            lines[i] = "    " + lines[i]

text = "\n".join(lines)


input_pattern = re.compile(r'        # ── Chat input ── #\n        if prompt := st\.chat_input\("Bir soru sorun…"\):')
new_input = '''        # ── Chat input ── #
        c_input, c_model = st.columns([6,1])
        with c_model:
            st.selectbox("Model", ["Sonnet 4.6", "Opus 4.6", "Haiku 4.5"], key="selected_model", label_visibility="collapsed")
        
        with c_input:
            prompt = st.chat_input("Bir soru sorun…")
            
        if prompt:'''
text = input_pattern.sub(new_input, text)

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(text)
print("Structural refactoring applied successfully.")
