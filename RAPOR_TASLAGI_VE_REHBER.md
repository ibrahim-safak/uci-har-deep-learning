# Derin Öğrenme Dönem Projesi — Proje 4 Hazırlama Rehberi ve Rapor Taslağı

**Proje Konusu:** Sensör Verilerinden İnsan Aktivitesi Tanıma (Human Activity Recognition — HAR)  
**Veri Seti:** UCI Human Activity Recognition Using Smartphones  
**Son Teslim Tarihi:** 23.12.2026 *(Değerlendirme yalnızca rapor üzerinden yapılacaktır; sunum yoktur.)*

---

## 1. Değerlendirme Rubriğine Göre Puan Stratejisi (100 Puan)

Ders yönergesindeki rubrik puanlarının nasıl tam alınacağı aşağıda özetlenmiştir:

| Değerlendirme Kriteri | Puan | Tam Puan İçin Raporda Mutlaka Olması Gerekenler |
|---|---:|---|
| **Problem tanımı ve literatür araştırması** | 10 | HAR'ın önemi (sağlık izleme, düşme tespiti, spor analitiği), zaman serisi sınıflandırmasının zorlukları ve en az 5-6 hakemli akademik makaleye atıf (Anguita 2013, Ordóñez & Roggen 2016, Ronao & Cho 2016 vb.). |
| **Veri setinin incelenmesi ve ön işleme** | 15 | 10.299 pencere, 30 denek, 50 Hz, 2.56 sn (128 örnek), 9 kanal + 561 öznitelik istatistikleri; **denek bazlı (subject-wise) eğitim/doğrulama bölmesiyle veri sızıntısının (data leakage) önlenmesi**; eğitim kümesi üzerinden kanal bazlı Z-score standardizasyon ve zaman serisi veri artırma gerekçesi. |
| **Model geliştirme ve uygulama** | 25 | 4 özgün ve gerekçelendirilmiş mimari: **1D-CNN**, **BiLSTM**, **Hibrit CNN-BiLSTM-Attention** (ham zaman serisi) ve **Derin MLP** (561 el yapımı öznitelik). Katman yapıları, parametre sayıları, AdamW, Label Smoothing, Gradient Clipping, ReduceLROnPlateau, Early Stopping açıklamaları. |
| **Deneysel karşılaştırmalar** | 15 | Aynı veri bölünmesi ve tohum (`seed=42`) üzerinde 4 modelin adil karşılaştırması + ek **ablation deneyi** (`--no-augment` vs veri artırmalı). |
| **Performans analizi ve yorumlama** | 15 | Accuracy, Macro/Weighted Precision, Recall, F1-score, sınıf bazlı F1, Multi-class ROC-AUC, Confusion Matrix, çıkarım süresi (ms/örnek), **hata analizi** (`SITTING` vs `STANDING` yerçekimi belirsizliği, denek bazlı doğruluk farkları, en yüksek güvenli hatalı sinyaller) ve **Temporal Attention** yorumlanabilirlik haritası. |
| **Rapor kalitesi ve bilimsel yazım** | 15 | Tüm zorunlu bölümlerin eksiksiz olması, tüm şekil/tabloların numaralandırılıp metin içinde atıf yapılması (`Şekil 1`, `Tablo 2` vb.), gerçekçi sınırlılık tartışması ve akademik üslup. |
| **Grup katkıları / Akademik şeffaflık** | 5 | Grup projesiyse somut görev tablosu; bireysel projeyse bilimsel derinlik + Bölüm 8 gereği **Yapay Zekâ Araçları Kullanım Beyanı**. |

---

## 2. Adım Adım Çalıştırma ve Hazırlama Planı

### Adım 1: Ortam Kurulumu (Yerel RTX 4050 GPU veya Google Colab)

**Seçenek A — Kendi Bilgisayarınızda (NVIDIA RTX 4050 GPU ile çok hızlı):**
PowerShell'i proje klasöründe açıp sanal ortam kurun ve paketleri yükleyin:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```
*(Sadece CPU ile çalıştırmak isterseniz `cu124` satırı yerine `python -m pip install torch` yazabilirsiniz.)*

**Seçenek B — Google Colab (Kurulumsuz, Ücretsiz T4 GPU):**
1. `proje4_har_derin_ogrenme.ipynb` dosyasını [Google Colab](https://colab.research.google.com/) üzerine yükleyin.
2. Menüden **Çalışma Zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçin.
3. Tüm hücreleri sırayla çalıştırın (`Çalışma Zamanı → Tümünü çalıştır`). Notebook veri setini otomatik indirip tüm grafikleri ve tabloları `outputs/` klasörüne kaydedecektir.

### Adım 2: Deneyleri Çalıştırma (Yerel)
```powershell
# Tüm EDA + 4 model eğitimi + test değerlendirme + hata analizi + attention haritası:
python main.py

# Opsiyonel Ablation Deneyi (Veri artırmasız karşılaştırma):
python main.py --models 1d_cnn cnn_bilstm_attn --no-augment --skip-eda
```

### Adım 3: Üretilen Çıktıları Rapora Yerleştirme
Çalıştırma tamamlandığında iki klasör oluşur:
- **`outputs/figures/`** (300 DPI, Türkçe etiketli, doğrudan Word/LaTeX'e koyulabilir 13 grafik):
  - `01_sinif_dagilimi.png` → Bölüm 4 (Veri Seti)
  - `02_ornek_sensor_sinyalleri.png` → Bölüm 4 (Veri Seti)
  - `03_frekans_spektrumu_fft.png` → Bölüm 4 (Veri Seti - Frekans Analizi)
  - `04_statik_aktiviteler_yercekimi.png` → Bölüm 4 & 10 (Sitting/Standing fiziksel açıklaması)
  - `05_kanal_standardizasyon_karsilastirma.png` → Bölüm 6 (Veri Ön İşleme)
  - `06_egitim_egrileri.png` → Bölüm 8 (Deneysel Çalışmalar)
  - `07_confusion_matrix_karsilastirma.png` → Bölüm 9 (Sonuçlar)
  - `08_model_karsilastirma_metrikler.png` → Bölüm 9 (Sonuçlar)
  - `09_sinif_bazli_f1_karsilastirma.png` → Bölüm 9 (Sonuçlar)
  - `10_roc_egrileri_en_iyi_model.png` → Bölüm 9 (Sonuçlar)
  - `11_hata_analizi_denek_ve_ciftler.png` → Bölüm 10 (Tartışma / Hata Analizi)
  - `12_hata_analizi_yanlis_ornekler.png` → Bölüm 10 (Tartışma / Hata Analizi)
  - `13_temporal_attention_haritasi.png` → Bölüm 10 (Tartışma / Model Yorumlanabilirliği)
- **`outputs/results/`** (Doğrudan rapora aktarılacak CSV ve Markdown tabloları):
  - `dataset_sinif_dagilimi.csv`
  - `kanal_istatistikleri.csv`
  - `model_karsilastirma.csv` ve `model_karsilastirma.md`
  - `sinif_bazli_metrikler_*.csv`
  - `denek_bazli_hatalar_*.csv`, `karisan_sinif_ciftleri_*.csv`, `en_yuksek_guvenli_hatalar_*.csv`

---

## 3. Bilimsel Rapor Taslağı (Word / LaTeX İçin Birebir Yapı)

Aşağıdaki başlıklar ders yönergesindeki **Bölüm 5 (Proje Raporu ve Teslim İçeriği)** gereksinimlerine birebir uygundur. Köşeli parantez `[...]` içindeki yerleri kendi deney çıktılarınızla (`outputs/results/`) doldurun.

---

### KAPAK SAYFASI
- **Üniversite / Fakülte / Bölüm:** Çankırı Karatekin Üniversitesi — [Fakülte / Bölüm Adı]
- **Ders Adı:** Derin Öğrenme
- **Proje Başlığı:** Akıllı Telefon Sensör Verilerinden Derin Öğrenme Yaklaşımlarıyla İnsan Aktivitesi Tanıma (UCI HAR)
- **Öğrenci Adı Soyadı & Numarası:** [Ad Soyad - Öğrenci No]
- **Öğretim Üyesi:** [Öğretim Üyesi Adı]
- **Tarih:** Aralık 2026

---

### ÖZET (150–250 kelime)
> **Yazım ipucu:** 4 cümlelik akademik akış kullanın: (1) Problem ve önemi, (2) Kullanılan veri seti ve veri sızıntısız yöntem, (3) Karşılaştırılan 4 derin öğrenme mimarisi, (4) Sayısal ana sonuçlar ve en önemli hata analizi bulgusu.

*Örnek iskelet:*
Bu çalışmada, akıllı telefonlarda yerleşik ivmeölçer ve jiroskop sensörlerinden elde edilen çok kanallı zaman serisi verileri kullanılarak altı farklı insan aktivitesinin (yürüme, merdiven çıkma, merdiven inme, oturma, ayakta durma ve uzanma) derin öğrenme yöntemleriyle sınıflandırılması amaçlanmıştır. Çalışmada 30 gönüllüden 50 Hz örnekleme frekansıyla toplanan toplam 10.299 pencereden oluşan UCI HAR veri seti kullanılmıştır. Kayan pencerelerdeki %50 örtüşmeden kaynaklanan veri sızıntısını önlemek amacıyla eğitim (17 denek, 5.996 örnek), doğrulama (4 denek, 1.356 örnek) ve test (9 denek, 2.947 örnek) kümeleri tamamen denek bazlı ayrılmıştır. Ham 9 kanallı zaman serileri `(128 × 9)` üzerinde 1D-CNN, BiLSTM ve zamansal dikkat mekanizmalı hibrit CNN-BiLSTM-Attention mimarileri geliştirilmiş; ayrıca uçtan uca derin öğrenmenin başarımını değerlendirmek amacıyla 561 el yapımı zaman/frekans özniteliği üzerinde eğitilen bir Derin MLP modeliyle karşılaştırılmıştır. Test kümesinde en yüksek başarım `[MODEL ADI]` ile `%[XX.XX]` doğruluk ve `%[XX.XX]` Macro-F1 skoru olarak elde edilmiştir. Hata analizi, yanlış sınıflandırmaların büyük bölümünün yerçekimi bileşeni benzerliği nedeniyle `SITTING` ve `STANDING` statik sınıfları arasında yoğunlaştığını göstermiştir.

**Anahtar Kelimeler:** İnsan Aktivitesi Tanıma (HAR), Derin Öğrenme, Zaman Serisi Sınıflandırma, 1D-CNN, BiLSTM, Zamansal Dikkat (Temporal Attention), UCI HAR.

---

### 1. PROBLEM TANIMI, PROJENİN AMACI VE LİTERATÜR ARAŞTIRMASI
- **1.1 Problem Tanımı ve Önemi:** Giyilebilir teknolojiler ve akıllı telefonlar aracılığıyla İnsan Aktivitesi Tanıma (HAR); yaşlı bakımı, düşme tespiti, sağlık/rehabilitasyon takibi, spor analitiği ve akıllı ortamlar için kritik öneme sahiptir.
- **1.2 Problemin Zorlukları:**
  - Sensör gürültüsü ve cihazın vücuttaki konum/açı değişimleri,
  - Kişiler arası yürüyüş ve duruş farklılıkları (subject variability),
  - Özellikle durağan aktivitelerin (`SITTING` vs `STANDING`) düşük ivme varyansı nedeniyle ayırt edilmesindeki güçlük.
- **1.3 Literatür Özeti:**
  - Klasik makine öğrenmesi dönemi: Anguita vd. (2013), 561 zaman ve frekans alanı özniteliği çıkarıp çok sınıflı SVM ile ~%96 civarında doğruluk elde etmiştir; ancak el ile öznitelik mühendisliği (feature engineering) alan uzmanlığı gerektirir ve farklı sensörlere genellenmesi zordur.
  - Derin öğrenme dönemi: Ronao & Cho (2016) ham sensör sinyalleri üzerinde 1D-CNN'in yerel zamansal örüntüleri otomatik öğrenebildiğini göstermiştir. Ordóñez & Roggen (2016) önerdikleri **DeepConvLSTM** mimarisiyle CNN'in yerel özellik çıkarım gücünü LSTM'in sıralı bağlam modelleme gücüyle birleştirmiştir. Murad & Pyun (2017) çift yönlü derin RNN'lerin (BiLSTM) zaman serilerinde geçmiş ve gelecek bağlamı birlikte değerlendirerek başarımı artırdığını ortaya koymuştur. Dikkat (Attention) mekanizmaları ise hangi zaman adımlarının kararda belirleyici olduğunu öne çıkararak hem performansı hem yorumlanabilirliği artırmaktadır.
- **1.4 Projenin Amacı ve Katkısı:** Aynı denek bazlı bölünme üzerinde üç farklı ham zaman serisi derin mimarisini (`1D-CNN`, `BiLSTM`, `CNN-BiLSTM-Attention`) ve 561 el yapımı öznitelikle çalışan bir `Derin MLP`'yi karşılaştırmak; yalnızca genel doğrulukla yetinmeyip sınıf bazlı metrikler, denek bazlı hata analizi, çıkarım hızı ve zamansal dikkat görselleştirmesi sunmaktır.

---

### 2. VERİ SETİ
- **2.1 Veri Kaynağı ve Toplama Protokolü:** UCI Machine Learning Repository — *Human Activity Recognition Using Smartphones* (Anguita vd., 2013). 19–48 yaş arası 30 gönüllü, bel bölgesine sabitlenen Samsung Galaxy S II akıllı telefon, 3 eksenli ivmeölçer ve 3 eksenli jiroskop, 50 Hz örnekleme frekansı, 2.56 saniyelik (128 örnek) %50 örtüşmeli kayan pencereler.
- **2.2 Veri Yapısı ve Özellikler:**
  - **Ham Zaman Serisi:** 9 kanal (`body_acc_x/y/z`, `body_gyro_x/y/z`, `total_acc_x/y/z`), her pencere `(128, 9)` boyutundadır. `body_acc`, `total_acc`'den 0.3 Hz Butterworth alçak geçiren filtre ile yerçekimi bileşeninin çıkarılmasıyla elde edilmiştir. Eksik değer (`NaN`) sayısı **0**'dır.
  - **Öznitelik Vektörü:** Zaman ve frekans (FFT) alanından türetilmiş 561 öznitelik (`X_train.txt`, `X_test.txt`).
- **2.3 Sınıf Dağılımı ve Denge:** `outputs/results/dataset_sinif_dagilimi.csv` tablosunu ve **Şekil 1 (`01_sinif_dagilimi.png`)** ekleyin. Sınıfların yaklaşık %13.4–%19.1 aralığında oldukça dengeli dağıldığını, en az örneğin `WALKING_DOWNSTAIRS` (1.406), en fazla örneğin `LAYING` (1.944) olduğunu belirtin.
- **2.4 Sinyal ve Frekans İncelemesi:**
  - **Şekil 2 (`02_ornek_sensor_sinyalleri.png`)**: Dinamik sınıflarda (yürüme/merdiven) periyodik salınımlar, statik sınıflarda düz çizgi + yerçekimi sabiti gözlenir.
  - **Şekil 3 (`03_frekans_spektrumu_fft.png`)**: Yürüme ve merdiven sınıfları 1–4 Hz bandında belirgin adım frekansı tepelerine sahiptir; statik aktivitelerde frekans enerjisi sıfıra yakındır.
  - **Şekil 4 (`04_statik_aktiviteler_yercekimi.png`)**: `LAYING` sınıfında yerçekimi X ekseninden Y/Z eksenine kaydığı için kolayca ayrılırken, `SITTING` ve `STANDING` sınıflarının yerçekimi bileşenleri büyük ölçüde örtüşmektedir!
- **2.5 Veri Bölme Stratejisi (Veri Sızıntısının Önlenmesi):**
  - Orijinal test kümesi (9 denek: `[2, 4, 9, 10, 12, 13, 18, 20, 24]`, 2.947 örnek) eğitim ve hiperparametre seçimi boyunca **kesinlikle kullanılmamıştır**.
  - Orijinal eğitim kümesindeki 21 denek, rastgele satır bölme yerine **denek bazlı** olarak **Eğitim (17 denek, 5.996 örnek, %58.22)** ve **Doğrulama (4 denek: `[6, 15, 22, 28]`, 1.356 örnek, %13.17)** şeklinde ayrılmıştır. *Nedenini özellikle vurgulayın:* Pencereler %50 örtüşmeli olduğu için rastgele bölme yapılırsa t anındaki pencerenin yarısı eğitimde, diğer yarısı doğrulamada yer alır ve sahte yüksek doğrulama skoru üretir.

---

### 3. KULLANILAN YÖNTEMLER VE VERİ ÖN İŞLEME
- **3.1 Veri Ön İşleme:**
  - `outputs/results/kanal_istatistikleri.csv` ve **Şekil 5 (`05_kanal_standardizasyon_karsilastirma.png`)** referans verilerek: Jiroskop kanalları (`rad/sn`, `[-5.97, +5.75]`) vücut ivmesinden (`g`, `[-1.36, +1.30]`) yaklaşık 4–5 kat geniş genliğe sahiptir; `total_acc_x` ise yerçekimi nedeniyle `+0.80g` ortalama kaymasına sahiptir.
  - Kanal bazlı Z-score standardizasyonu `x' = (x - μ_train) / σ_train` uygulanmıştır. Ortalama ve standart sapma **yalnızca 17 eğitim deneğinden** hesaplanıp doğrulama ve test kümelerine uygulanmıştır.
- **3.2 Zaman Serisi Veri Artırma (Data Augmentation):**
  - Yalnızca eğitim aşamasında ham sinyallere fiziksel olarak anlamlı üç hafif dönüşüm uygulanmıştır: Gauss sensör gürültüsü (`σ = 0.025`), kanal bazlı rastgele genlik ölçekleme (`N(1.0, 0.05)`) ve küçük zamansal kaydırma (`±4` adım = `±0.08 sn`). Bu yöntem, telefonun farklı kişilerin belinde hafif farklı konumlanmasına karşı genelleme gücünü artırır.
- **3.3 Model Mimarileri:**
  - **Model 1 — 1D-CNN (`HAR1DCNN`):** 3 evrişim bloğu (64 → 128 → 256 filtre, çekirdek boyutları 5, 5, 3), BatchNorm, ReLU, MaxPool1d, Dropout ve **Çift Havuzlama (Global Average + Global Max Pooling)**. AvgPool statik yerçekimi ortalamasını, MaxPool ise dinamik tepe ivmelerini korur.
  - **Model 2 — BiLSTM (`HARBiLSTM`):** 2 katmanlı Çift Yönlü LSTM (`hidden_size=128`, çıkış `256`), LayerNorm ve zaman boyunca Mean+Max Pooling. Hem geçmişten geleceğe hem gelecekten geçmişe zamansal bağımlılıkları öğrenir.
  - **Model 3 — Hibrit CNN-BiLSTM + Temporal Attention (`HARCNNBiLSTM`):** İlk aşamada 2 bloklu 1D-CNN yerel gürültüyü filtreler ve zaman boyutunu `128 → 32`'ye indirger; ardından 2 katmanlı BiLSTM uzun dönemli bağlamı yakalar; son olarak **Bahdanau-benzeri Zamansal Dikkat katmanı** her zaman adımına önem ağırlığı atayarak sınıflandırıcıya aktarır.
  - **Model 4 — Derin MLP (`HARFeatureMLP`):** 561 el yapımı zaman/frekans özniteliği üzerinde `561 → 256 → 128 → 64 → 6` yapısında BatchNorm ve Dropout destekli tam bağlantılı ağ.

---

### 4. DENEYSEL ÇALIŞMALAR
- **4.1 Donanım ve Yazılım Ortamı:** Python 3.11, PyTorch `[sürüm]`, scikit-learn, NumPy, Pandas, Matplotlib, Seaborn; Donanım: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM) *(veya Google Colab T4 GPU)*.
- **4.2 Hiperparametreler ve Eğitim Stratejisi (Tablo olarak sunun):**
  - Kayıp Fonksiyonu: `CrossEntropyLoss(label_smoothing=0.05)`
  - Optimizasyon: `AdamW(lr=1e-3, weight_decay=1e-4)`
  - Öğrenme Oranı Planlayıcı: `ReduceLROnPlateau(mode='max', factor=0.5, patience=4)` (Doğrulama Macro-F1 izlenir)
  - Gradyan Kırpma: `max_norm=1.0` (RNN/BiLSTM kararlılığı için)
  - Erken Durdurma: `patience=12` (En yüksek doğrulama Macro-F1 ağırlıkları saklanır)
  - Batch Size: `64`, Maksimum Epoch: `60`, Rastgelelik Tohumu: `seed=42`
- **4.3 Öğrenme Eğrileri:** **Şekil 6 (`06_egitim_egrileri.png`)** ekleyin; aşırı öğrenme (overfitting) olup olmadığını, erken durdurmanın hangi epoch'ta devreye girdiğini ve eğitim/doğrulama kaybı yakınsamasını yorumlayın.

---

### 5. SONUÇLAR
- **Tablo X:** `outputs/results/model_karsilastirma.md` tablosunu doğrudan yerleştirin (Accuracy, Macro Precision, Macro Recall, Macro F1, Weighted F1, ROC-AUC, Parametre Sayısı, Eğitim Süresi, Çıkarım Süresi).
- **Şekil 7 (`07_confusion_matrix_karsilastirma.png`)**: 4 modelin karmaşıklık matrisleri.
- **Şekil 8 (`08_model_karsilastirma_metrikler.png`)**: Modellerin genel metrik karşılaştırması.
- **Şekil 9 (`09_sinif_bazli_f1_karsilastirma.png`)** + en iyi modelin sınıf bazlı metrik tablosu (`sinif_bazli_metrikler_*.csv`).
- **Şekil 10 (`10_roc_egrileri_en_iyi_model.png`)**: Çok sınıflı (OvR) ROC eğrileri ve AUC değerleri.

---

### 6. TARTIŞMA (KARŞILAŞTIRMA, HATA ANALİZİ VE SINIRLILIKLAR)
- **6.1 Modeller Arası Karşılaştırma:**
  - 1D-CNN hızlı eğitimi ve düşük çıkarım gecikmesiyle akıllı telefon/uç cihazlar (edge) için çok verimlidir.
  - BiLSTM ham 128 adımlık gürültülü sinyalde doğrudan çalışırken eğitimi daha yavaştır; ancak CNN-BiLSTM-Attention hibrit yaklaşımı, CNN ile yerel örüntüleri sıkıştırıp BiLSTM + Attention ile bağlamı öğrendiği için ham sinyallerde dengeli ve güçlü başarım verir.
  - `MLP (561 Öznitelik)` ile ham sinyal modellerini kıyaslayın: 561 öznitelik özel sinyal işleme (Butterworth + FFT + açı özellikleri) içerdiği için özellikle `SITTING`/`STANDING` ayrımında yüksek skor verebilir; buna karşın ham sinyal modelleri hiçbir el yapımı öznitelik mühendisliği gerektirmeden uçtan uca öğrenme avantajı sunar.
- **6.2 Detaylı Hata Analizi:**
  - **Şekil 11 (`11_hata_analizi_denek_ve_ciftler.png`)**: En çok karışan sınıf çiftlerini ve 9 test deneğindeki doğruluk farklılıklarını tartışın (belirli deneklerde telefon açısı veya yürüyüş ritmi nedeniyle doğruluk ortalamanın altında kalabilir).
  - **Şekil 12 (`12_hata_analizi_yanlis_ornekler.png`)**: En yüksek güvenle yanlış sınıflandırılan örneklerin ham sensör grafiklerini inceleyin (`SITTING` ↔ `STANDING` vakalarında sinyalin neredeyse sabit olduğunu ve yerçekimi eksen açısındaki küçük kaymaların yanılttığını açıklayın).
- **6.3 Zamansal Dikkat (Temporal Attention) Yorumlanabilirliği:**
  - **Şekil 13 (`13_temporal_attention_haritasi.png`)**: Dinamik aktivitelerde (yürüme/merdiven) modelin adım vuruşlarına karşılık gelen tepe ivme/jiroskop anlarına odaklandığını, statik aktivitelerde ise daha düzgün/yaygın bir dikkat dağılımı sergilediğini belirtin.
- **6.4 Sınırlılıklar:**
  - Veri seti yalnızca 30 kişiyle, kontrollü laboratuvar ortamında ve telefon sabit olarak belde taşınırken toplanmıştır (cepte, elde veya çantada farklı yönelimler test edilmemiştir).
  - Aktiviteler arası geçiş anları (ör. oturmadan ayağa kalkma) ayrı sınıf olarak modellenmemiştir.

---

### 7. SONUÇ VE GELECEK ÇALIŞMALAR
- Ana bulguları 1 paragrafta özetleyin.
- Gelecek çalışma önerileri:
  - 1D-ResNet / Multi-Scale InceptionTime veya Transformer tabanlı zaman serisi mimarilerinin denenmesi,
  - Ham zaman serisi + spektral (STFT/Wavelet) veya 561 öznitelik füzyonu (multi-modal fusion),
  - Akıllı telefonlarda gerçek zamanlı dağıtım için model nicemleme (INT8 quantization) ve ONNX/TorchScript/ExecuTorch aktarımı,
  - Kişiselleştirilmiş aktivite tanıma için alan uyarlama (Domain Adaptation) veya Leave-One-Subject-Out (LOSO) çapraz doğrulama.

---

### 8. KAYNAKÇA (Örnek IEEE / APA Biçimi)
1. Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. 21st European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN 2013), Bruges, Belgium, 437–442.
2. Ronao, C. A., & Cho, S. B. (2016). Human activity recognition with smartphone sensors using deep learning neural networks. *Expert Systems with Applications*, 59, 235–244.
3. Ordóñez, F. J., & Roggen, D. (2016). Deep convolutional and LSTM recurrent neural networks for multimodal wearable activity recognition. *Sensors*, 16(1), 115.
4. Hammerla, N. Y., Halloran, S., & Plötz, T. (2016). Deep, convolutional, and recurrent models for human activity recognition using wearables. *Proceedings of the 25th International Joint Conference on Artificial Intelligence (IJCAI 2016)*, 1533–1540.
5. Murad, A., & Pyun, J. Y. (2017). Deep recurrent neural networks for human activity recognition. *Sensors*, 17(11), 2556.
6. Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. *ICLR 2015*.
7. Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems (NeurIPS)*, 32.

---

### 9. GRUP KATKILARI VE YAPAY ZEKÂ ARAÇLARI KULLANIM BEYANI
*(Ders yönergesi Bölüm 6 ve Bölüm 8 gereği rapora eklenmelidir.)*

- **Bireysel çalışma ise:** Çalışmanın tüm aşamalarının (veri inceleme, kodlama, deney yürütme, analiz ve rapor yazımı) tek öğrenci tarafından yürütüldüğünü belirtin. Grup çalışması ise yönergedeki 3 sütunlu katkı tablosunu (`Grup Üyesi | Sorumlu Olduğu Görevler | Projeye Katkısı`) ekleyin.
- **Yapay Zekâ Araçları Kullanım Beyanı (Örnek):**
  > "Bu proje kapsamında yapay zekâ destekli kodlama asistanından proje yapısının planlanması, PyTorch eğitim/görselleştirme betiklerinin hata ayıklanması ve rapor taslağının düzenlenmesi aşamalarında destek alınmıştır. Tüm deneyler bizzat çalıştırılmış, elde edilen sayısal sonuçlar doğrulanmış ve bilimsel yorumlamalar yazar tarafından kontrol edilerek nihai hâline getirilmiştir."
