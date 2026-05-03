from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from flashrank import Ranker, RerankRequest
import streamlit as st
import os, fitz, base64, hashlib
from vector_store import get_vector_store
from system_prompts import get_persona_prompt, get_map_prompt, get_reduce_prompt

# ══════════════════════════════════════════════════════════════════════════════
#  ÖZET ÖNBELLEK (SUMMARY CACHE) YARDIMCI FONKSİYONU
# ══════════════════════════════════════════════════════════════════════════════

BASE_PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SUMMARIES_DIR = os.path.join(BASE_PROJECT_DIR, "data", "summaries")

def get_summary_cache_path(source_filter: str) -> str:
    """PDF adına göre tekil bir önbellek dosyası yolu döndürür."""
    safe_name = hashlib.md5(source_filter.encode()).hexdigest()[:12]
    os.makedirs(SUMMARIES_DIR, exist_ok=True)
    return os.path.join(SUMMARIES_DIR, f"{safe_name}_ozet.md")

def read_summary_cache(source_filter: str):
    """Özet önbelleği varsa içeriğini döndürür, yoksa None döner."""
    path = get_summary_cache_path(source_filter)
    if os.path.exists(path):
        print(f"[CACHE] ⚡ Önbellekten okunuyor: {path}")
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return None

def write_summary_cache(source_filter: str, summary: str):
    """Üretilen özeti önbelleğe yazar."""
    path = get_summary_cache_path(source_filter)
    with open(path, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"[CACHE] 💾 Özet önbelleğe yazıldı: {path}")

# FlashRank reranker — Modeli bir kez yükle
_reranker = Ranker()

def get_llm():
    """LM Studio üzerinden Llama-3 tabanlı modeli çağırır."""
    return ChatOpenAI(
        base_url="http://localhost:1234/v1",
        api_key="lm-studio",
        model=os.environ.get("LM_STUDIO_MODEL", "llama-3-8b-lexi-uncensored"),
        temperature=0.2, # Özet kalitesi için temperature biraz düşürüldü
        streaming=os.environ.get("LM_STUDIO_STREAMING", "True") == "True",
    )

def format_docs(docs) -> str:
    """Belgeleri numaralandırılmış bir metin bloğuna dönüştürür."""
    parts = []
    for i, doc in enumerate(docs, 1):
        src  = doc.metadata.get("source", "?")
        page = doc.metadata.get("page", "?")
        dtype = doc.metadata.get("type", "text")
        parts.append(f"[{i}] (Kaynak: {src}, Sayfa {page}, Tür: {dtype})\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
#  MAP-REDUCE ÖZET ZİNCİRİ
# ══════════════════════════════════════════════════════════════════════════════

def run_map_reduce_summary(source_filter: str = None, pages_per_group: int = 10) -> str:
    """
    ChromaDB'deki tüm summary_block chunk'larını çeker,
    5'erli gruplara böler, her grubu ayrı LLM çağrısıyla özetler (Map),
    ardından tüm mini özetleri birleştirerek final özet üretir (Reduce).
    """
    from langchain_chroma import Chroma
    from vector_store import get_embeddings_direct, CHROMA_PATH
    from system_prompts import get_map_messages, get_reduce_messages

    # ── 0. ÖNCE ÖNBELLEĞE BAK — varsa anında döndür ──
    cache_key = source_filter if source_filter else "__all__"
    cached = read_summary_cache(cache_key)
    if cached:
        return cached  # LLM çağrılmaz, anında döner!

    # ── 1. Fresh Chroma store — cached get_vector_store() bypass ──
    try:
        embeddings = get_embeddings_direct()
        fresh_store = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings
        )
        result = fresh_store.get(include=["documents", "metadatas"])
        all_docs   = result.get("documents", [])
        all_metas  = result.get("metadatas", [])
    except Exception as e:
        return f" Vektör deposuna erişim hatası: {e}"

    if not all_docs:
        return " Belgede işlenmiş doküman bulunamadı. Lütfen önce PDF yükleyin."

    # ── 2. Python'da filtrele (where filtresi bypass) ──
    combined = [
        (doc, meta) for doc, meta in zip(all_docs, all_metas)
        if meta.get("type") == "summary_block"
        and (source_filter is None or meta.get("source") == source_filter)
    ]

    if not combined:
        # summary_block yoksa tüm text chunk'ları kullan
        combined = [
            (doc, meta) for doc, meta in zip(all_docs, all_metas)
            if meta.get("type") in ("text", "summary_block")
            and (source_filter is None or meta.get("source") == source_filter)
        ]

    if not combined:
        # Debug: hangi type'lar var göster
        found_types = list({m.get("type", "YOK") for m in all_metas if m})
        found_sources = list({m.get("source", "?") for m in all_metas if m})
        return (
            f"❌ Filtrelenmiş belge bulunamadı.\n\n"
            f"**Debug bilgisi:**\n"
            f"- Toplam chunk sayısı: `{len(all_docs)}`\n"
            f"- Bulunan tipler: `{found_types}`\n"
            f"- Bulunan kaynaklar: `{found_sources}`\n"
            f"- source_filter: `{source_filter}`\n\n"
            f"Eğer `found_types` boşsa PDF yüklenmemiş. "
            f"Eğer tip listesi varsa ama `summary_block`/`text` yoksa yeni PDF yüklenmeli."
        )

    # ── 3. Sayfa numarasına göre sırala ──
    combined.sort(key=lambda x: int(x[1].get("page", 0)) if str(x[1].get("page", 0)).isdigit() else 0)
    total_pages = len(combined)

    # ── 4. Adaptif grup boyutu ──
    # PDF az sayfalıysa tek grupta isle; fazlaysa küçük gruplara böl
    if total_pages <= 5:
        adaptive_group = total_pages  # hepsini 1 grupta isle
    elif total_pages <= 20:
        adaptive_group = 5
    elif total_pages <= 50:
        adaptive_group = 8
    else:
        adaptive_group = pages_per_group  # varsayılan 10

    groups = []
    for i in range(0, total_pages, adaptive_group):
        group = combined[i:i + adaptive_group]
        page_nums  = [str(m.get("page", "?")) for _, m in group]
        page_range = f"{page_nums[0]}-{page_nums[-1]}" if len(page_nums) > 1 else page_nums[0]
        group_text = "\n\n".join([doc for doc, _ in group])
        # Boş grup atla
        if not group_text.strip():
            continue
        groups.append((page_range, group_text))

    total_groups = len(groups)

    # ── LLM ──
    map_llm = ChatOpenAI(
        base_url="http://localhost:1234/v1",
        api_key="lm-studio",
        model=os.environ.get("LM_STUDIO_MODEL", "llama-3-8b-lexi-uncensored"),
        temperature=0.1,
        streaming=False,
        max_tokens=1200,
    )
    reduce_llm = ChatOpenAI(
        base_url="http://localhost:1234/v1",
        api_key="lm-studio",
        model=os.environ.get("LM_STUDIO_MODEL", "llama-3-8b-lexi-uncensored"),
        temperature=0.15,
        streaming=False,
        max_tokens=3000,
    )

    # ── 5. MAP ──
    mini_summaries = []
    with st.status(f"📖 PDF özetleniyor... ({total_pages} sayfa, {total_groups} bölüm)", expanded=True) as status:
        for idx, (page_range, group_text) in enumerate(groups, 1):
            status.update(label=f"📝 Bölüm {idx}/{total_groups} özetleniyor... (Sayfa {page_range})")
            print(f"[MAP] Bölüm {idx}/{total_groups} — Sayfa: {page_range}")
            try:
                messages = get_map_messages(page_range=page_range, text=group_text)
                response = map_llm.invoke(messages)
                mini_summaries.append(response.content)
            except Exception as e:
                mini_summaries.append(f"### 📌 Bölüm Özeti (Sayfa {page_range})\n❌ Bu bölüm işlenirken hata oluştu: {e}")

        # ── 6. REDUCE ──
        status.update(label=f"🔗 {total_groups} bölüm birleştiriliyor, final özet hazırlanıyor...")
        print(f"[REDUCE] {total_groups} mini özet birleştiriliyor...")

        all_summaries_text = "\n\n".join(mini_summaries)
        try:
            messages = get_reduce_messages(summaries=all_summaries_text)
            final_response = reduce_llm.invoke(messages)
            final_summary = final_response.content
        except Exception as e:
            final_summary = "## 🧠 Belge Özeti\n\n" + all_summaries_text
            print(f"[REDUCE ERROR] {e}")
        
        status.update(label=f"✅ Özet tamamlandı! ({total_pages} sayfa işlendi)", state="complete")

    # ── ÖNBELLEĞE YAZ — bir daha sorulursa anında gelecek ──
    write_summary_cache(cache_key, final_summary)

    return final_summary

def get_qa_chain(persona_name: str = "🕵️ Akademik Dedektif", vision_enabled: bool = False):
    llm = get_llm()
    vector_store = get_vector_store()

    if not vector_store:
        raise ValueError("Vektör deposu bulunamadı. Lütfen önce PDF yükleyin.")

    # ── Soru Sadeleştirme (Condense Question) ──
    condense_prompt = ChatPromptTemplate.from_messages([
        ("system", "Geçmiş sohbeti ve son soruyu kullanarak, soruyu bağımsız ve net bir soruya dönüştür. Sadece soruyu yaz."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    _condenser_llm = ChatOpenAI(
        base_url="http://localhost:1234/v1",
        api_key="lm-studio",
        model=os.environ.get("LM_STUDIO_MODEL", "llama-3-8b-lexi-uncensored"),
        temperature=0.0,
        max_tokens=100,
    )

    def get_standalone_question(x: dict) -> str:
        if x.get("chat_history"):
            return (condense_prompt | _condenser_llm | StrOutputParser()).invoke(x)
        return x["input"]

    # ── Step 4: Geri Getirme ve Yeniden Sıralama (Retrieve & Rerank) ──
    def retrieve_and_rerank(x: dict) -> dict:
        question = get_standalone_question(x)
        
        # 1. Strateji Belirleme (Summary Detection)
        summary_keywords = ["özet", "analiz", "tamamı", "tümü", "genel", "özetle", "ne anlatıyor", "summary", "analyze", "kitap"]
        is_summary_request = any(kw in question.lower() for kw in summary_keywords)
        
        candidate_docs = []
        if is_summary_request:
            print(f"[RETRIEVER] 🌐 GLOBAL SCAN: Dökümanın geneli taranıyor...")
            # Hem soruyla ilgili hem de yapısal (giriş/sonuç) parçaları topla
            sim_docs = vector_store.similarity_search(question, k=15)
            structural_docs = vector_store.similarity_search("giriş, özet, sonuç, temel bulgular ve metodoloji", k=25)
            
            combined = sim_docs + structural_docs
            seen = set()
            for d in combined:
                if d.page_content not in seen:
                    candidate_docs.append(d)
                    seen.add(d.page_content)
            top_n_count = 12 # Özetleme için daha fazla bağlam
        else:
            candidate_docs = vector_store.similarity_search(question, k=10)
            top_n_count = 5

        # FlashRank Hazırlığı
        passages = [{"id": str(i), "text": d.page_content, "meta": d.metadata} for i, d in enumerate(candidate_docs)]
        
        if not passages:
            return {**x, "context": [], "standalone_question": question, "vision_context": "", "analyzed_images": []}

        # Rerank
        req = RerankRequest(query=question, passages=passages)
        reranked_results = _reranker.rerank(req)[:top_n_count]
        reranked_docs = [Document(page_content=res["text"], metadata=res["meta"]) for res in reranked_results]

        # ── Vision Aşaması ──
        vision_context = ""
        analyzed_images = []
        vision_trigger = ["şekil", "görsel", "diyagram", "grafik", "tablo", "figure", "resim", "çizim"]
        
        if vision_enabled and any(kw in question.lower() for kw in vision_trigger):
            print(f"[VISION] Görsel analiz başlatılıyor...")
            vision_llm = ChatOpenAI(
                base_url="http://localhost:1234/v1",
                api_key="lm-studio",
                model="vision-model", 
                max_tokens=800
            )

            if reranked_docs:
                top_doc = reranked_docs[0] # En alakalı sayfa
                src = top_doc.metadata.get("source")
                page_num = top_doc.metadata.get("page")
                
                pdf_path = os.path.join(os.getcwd(), src) if src else None
                if pdf_path and os.path.exists(pdf_path):
                    try:
                        doc = fitz.open(pdf_path)
                        page = doc[int(page_num) - 1]
                        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2)) # Çözünürlük artırıldı
                        img_bytes = pix.tobytes("png")
                        b64_img = base64.b64encode(img_bytes).decode('utf-8')
                        
                        msg = HumanMessage(content=[
                            {"type": "text", "text": f"Bu görseldeki teknik detayları, tabloları ve diyagramları analiz et: {question}"},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}}
                        ])
                        
                        v_res = vision_llm.invoke([msg])
                        vision_context = f"\n\n[GÖRSEL ANALİZ - Sayfa {page_num}]\n{v_res.content}\n"
                        analyzed_images.append(b64_img)
                        doc.close()
                    except Exception as e:
                        print(f"[VISION ERROR] {e}")

        return {
            **x, 
            "context": reranked_docs, 
            "standalone_question": question, 
            "vision_context": vision_context, 
            "analyzed_images": analyzed_images
        }

    # ── Final Yanıt Oluşturma ──
    system_template = get_persona_prompt(persona_name)

    def build_final_prompt(x: dict):
        context_str = format_docs(x["context"])
        if x.get("vision_context"):
            context_str += x["vision_context"]
            
        filled_system = system_template.replace("{context}", context_str)
        
        return ChatPromptTemplate.from_messages([
            ("system", filled_system),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]).invoke({
            "input": x["input"],
            "chat_history": x.get("chat_history", []),
        })

    # ── Zincir (Chain) ──
    chain = (
        RunnableLambda(retrieve_and_rerank)
        | RunnablePassthrough.assign(
            answer=RunnableLambda(build_final_prompt) | llm | StrOutputParser()
        )
    )

    return chain