import time
import requests
import sys
import os
import warnings

# Streamlit uyarılarını gizlemek için
warnings.filterwarnings("ignore")

# core modüllerini yola ekle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'core'))
from llm_chain import get_qa_chain

def run_test():
    print("=" * 60)
    print("PDF Bağlamlı Yapay Zeka Model Karşılaştırma Testi")
    print("=" * 60)
    print("Bu araç, RAG sisteminizi (PDF Vektör Arama) kullanarak")
    print("modellerin belgeye dayalı yanıtlarını test eder.\n")

    question = input("Tüm modellere sorulacak soruyu girin (PDF içeriği ile cevaplanacak):\n> ")
    if not question.strip():
        print("Soru boş bırakıldı. Test iptal ediliyor.")
        return

    # LM Studio'nun tam olarak beklediği ID'ler hata mesajından alındı
    models = {
        "Dolphin 2.9 Llama3 8B": "dolphin-2.9-llama3-8b",
        "Lexi Llama3 8B": "llama-3-8b-lexi-uncensored",
        "DeepSeek R1 Distill Qwen 14B": "deepseek-r1-distill-qwen-14b"
    }
    
    results = []

    print("\nTest başlıyor. Vektör veritabanı hazırlanıyor...")

    for friendly_name, model_id in models.items():
        print("-" * 60)
        input(f"LÜTFEN ŞU MODELİ YÜKLEYİN: ** {friendly_name} **\nModel yüklendikten sonra devam etmek için ENTER tuşuna basın...")
        
        # O anki modeli çevre değişkenine ayarlayarak llm_chain.py'nin bu modeli kullanmasını sağlıyoruz
        os.environ["LM_STUDIO_MODEL"] = model_id
        # DeepSeek'in <think> etiketlerinin API'de hata vermesini engellemek için streaming'i kapatıyoruz
        os.environ["LM_STUDIO_STREAMING"] = "False"
        
        try:
            # Zinciri her model için o anki model ID'si ile baştan oluşturuyoruz
            chain = get_qa_chain()
        except Exception as e:
            print(f"Zincir yüklenirken hata oluştu: {e}")
            return
            
        print(f"\n[{friendly_name}] ({model_id}) ile veritabanından bağlam çekilip soru iletiliyor, bekleyiniz...")
        
        start_time = time.time()
        try:
            # Kendi AI zincirini (RAG) çalıştır!
            response = chain.invoke({
                "input": question,
                "chat_history": []
            })
            
            # Cevap 'answer' keyi altında döner
            answer = response.get("answer", "").strip()
            
            elapsed = time.time() - start_time
            print(f"✔ Başarılı! Cevap {elapsed:.2f} saniyede üretildi.\n")
            
            results.append({
                "Model": friendly_name,
                "Süre": f"{elapsed:.2f} sn",
                "Cevap": answer
            })
            
        except Exception as e:
            print(f"❌ Beklenmeyen bir hata oluştu: {e}\n")
            results.append({
                "Model": friendly_name,
                "Süre": "-",
                "Cevap": f"HATA: {e}"
            })

    # Sonuçları Markdown formatına dönüştür
    md_output = []
    md_output.append(f"# PDF Model Karşılaştırma Raporu\n")
    md_output.append(f"**Sorulan Soru:** {question}\n\n")
    md_output.append("| Model | Yanıt Süresi | Verilen Cevap |")
    md_output.append("|---|---|---|")
    
    for r in results:
        clean_answer = r["Cevap"].replace("\n", " <br> ")
        md_output.append(f"| **{r['Model']}** | {r['Süre']} | {clean_answer} |")
        
    md_text = "\n".join(md_output)
    
    print("=" * 60)
    print("TEST TAMAMLANDI. İŞTE SONUÇ TABLOSU:")
    print("=" * 60 + "\n")
    print(md_text)
    
    try:
        with open("test_sonuclari.md", "w", encoding="utf-8") as f:
            f.write(md_text)
        print("\nTablo proje klasöründeki 'test_sonuclari.md' dosyasına da kaydedildi.")
    except Exception as e:
        print(f"\nSonuçlar dosyaya kaydedilirken hata: {e}")

if __name__ == "__main__":
    run_test()
