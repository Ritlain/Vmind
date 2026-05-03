import re
import hashlib
import os
from typing import List, Tuple
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

def clean_text(text: str) -> str:
    """Metni temizler, gereksiz boşlukları ve sayfa numaralarını ayıklar."""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
    return text.strip()

def get_file_hash(file_path: str) -> str:
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        hasher.update(f.read())
    return hasher.hexdigest()

def table_to_markdown(table: list) -> str:
    if not table or not table[0]:
        return ""
    cleaned = [[str(cell).strip() if cell and str(cell).strip() else "N/A" for cell in row] for row in table]
    header = cleaned[0]
    separator = ["---"] * len(header)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(separator) + " |"]
    for row in cleaned[1:]:
        while len(row) < len(header): row.append("N/A")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)

def extract_tables_from_pdf(file_path: str, source_name: str, file_hash: str) -> List[Document]:
    table_docs = []
    if not PDFPLUMBER_AVAILABLE: return table_docs
    with pdfplumber.open(file_path) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            tables = page.extract_tables()
            for t_idx, table in enumerate(tables):
                md_table = table_to_markdown(table)
                if md_table:
                    doc = Document(
                        page_content=f"### [TABLO VERİSİ] (Sayfa {page_num})\n{md_table}",
                        metadata={"source": source_name, "page": page_num, "file_hash": file_hash, "type": "table"}
                    )
                    table_docs.append(doc)
    return table_docs

def extract_snapshots(file_path: str, file_hash: str):
    try:
        import fitz
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        SNAPSHOT_DIR = os.path.join(BASE_DIR, "..", "data", "static", "snapshots")
        os.makedirs(SNAPSHOT_DIR, exist_ok=True)
        
        doc = fitz.open(file_path)
        for i, page in enumerate(doc):
            out_file = os.path.join(SNAPSHOT_DIR, f"{file_hash}_page_{i+1}.jpg")
            if not os.path.exists(out_file):
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2)) # Daha net görsel kanıt
                pix.save(out_file)
        doc.close()
    except Exception as e: print(f"[SNAPSHOT ERROR] {e}")

def process_pdf(file_path: str, source_name: str = "Unknown") -> Tuple[List[Document], str]:
    file_hash = get_file_hash(file_path)
    extract_snapshots(file_path, file_hash)

    loader = PyPDFLoader(file_path)
    pages = loader.load()

    # ── STRATEJİK DEĞİŞİKLİK: Özetleme Chunkları ──
    # Büyük chunklar (2000 karakter) özetleme için, küçükler (800) detaylar için.
    
    # 1. Detaylı Arama Chunkları (Spesifik sorular için)
    detail_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "]
    )
    
    # 2. Bağlamsal Özet Chunkları (Global Scan için)
    # Her sayfanın tamamını tek bir "Summary" parçası olarak işaretliyoruz.
    summary_chunks = []
    for i, page in enumerate(pages):
        clean_p = clean_text(page.page_content)
        if len(clean_p) > 30:  # Slayt sayfaları için eşik düşürüldü (100→30)
            summary_chunks.append(Document(
                page_content=f"[SAYFA ÖZETİ - {i+1}]: {clean_p}",
                metadata={"source": source_name, "page": i+1, "file_hash": file_hash, "type": "summary_block"}
            ))

    text_chunks = detail_splitter.split_documents(pages)
    for chunk in text_chunks:
        chunk.page_content = clean_text(chunk.page_content)
        chunk.metadata.update({"source": source_name, "file_hash": file_hash, "type": "text"})

    table_chunks = extract_tables_from_pdf(file_path, source_name, file_hash)

    all_chunks = text_chunks + table_chunks + summary_chunks
    
    print(f"[PROCESSOR] İşlem Tamam: {len(text_chunks)} Metin, {len(table_chunks)} Tablo, {len(summary_chunks)} Özet Bloğu.")
    return all_chunks, file_hash