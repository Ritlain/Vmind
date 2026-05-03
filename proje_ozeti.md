# AILEARN Proje Dosya Özetleri

Bu dosya, projedeki her bir dosyanın ve dizinin ne işe yaradığını özetlemektedir.

## 📂 `core/` (Arka Plan Mantığı ve İşleme)
Projenin temel zekasını ve veri işleme süreçlerini barındıran dizindir.

*   **`llm_chain.py`**: LangChain kütüphanesini kullanarak RAG (Retrieval-Augmented Generation) akışını yönetir. Soruları netleştirir, belgeleri getirir, **FlashRank** ile yeniden sıralar ve gerekirse **Vision (Görsel Analiz)** adımını çalıştırır.
*   **`pdf_processor.py`**: PDF dökümanlarını sisteme dahil eder. Metni temizler, tabloları Markdown formatına dönüştürür, dökümanı parçalara (chunk) ayırır ve referans için sayfa görüntülerini (snapshot) oluşturur.
*   **`system_prompts.py`**: Yapay zekanın takınacağı kimlikleri (**Persona**) tanımlar. Ayrıca dil kuralları, yanıt formatı ve sistem talimatlarını (örneğin: %100 Türkçe yanıt zorunluluğu) içerir.
*   **`vector_store.py`**: **ChromaDB** vektör veritabanı yönetimini yapar. Belgelerin vektör gömmelerini (embeddings) oluşturur, veritabanına ekler ve döküman bazlı arama (retrieval) işlemlerini koordine eder.

## 📂 `web/` (Kullanıcı Arayüzü)
Kullanıcının etkileşime girdiği görsel katmanı barındırır.

*   **`app.py`**: **Streamlit** ile geliştirilmiş ana uygulama dosyasıdır. Kullanıcı girişi, PDF yükleme ekranı, sohbet arayüzü ve ayarlar panelini yönetir. İçerisinde uygulamaya özel modern karanlık tema CSS kodlarını barındırır.

## 📑 Ana Dizin Dosyaları
*   **`google_credentials.json`**: Google hesabı ile giriş (Authentication) yapabilmek için gerekli istemci kimlik bilgilerini içerir.
*   **`requirements.txt`**: Projenin çalışması için kurulması gereken tüm Python kütüphanelerini (LangChain, Streamlit, ChromaDB vb.) listeler.
*   **`run_app.bat`**: Uygulamayı tek tıklamayla başlatmak için kullanılan Windows komut dosyasıdır.
*   **`chroma_db/`**: Vektör veritabanının fiziksel olarak saklandığı ve dökümanların indekslendiği klasördür.
*   **`data/` & `static/`**: Kullanıcı tarafından yüklenen PDF'lerin orijinal hallerini ve işleme sırasında oluşturulan görsel kanıtları (snapshots) barındırır.
*   **`scripts/`**: Veritabanı temizleme veya bakım gibi özel görevler için hazırlanmış yardımcı Python betiklerini içerir.
*   **`venv/`**: Projenin bağımlılıklarının izole edildiği Python sanal ortamıdır.
