# Akıllı Telefon Sensör Verilerinden İnsan Aktivitesi Tanıma (UCI HAR)

**Derin Öğrenme Dersi Dönem Projesi — Proje 4**

Bu proje, akıllı telefonlarda yerleşik 3 eksenli ivmeölçer ve jiroskop sensörlerinden elde edilen çok kanallı zaman serisi verileri kullanılarak 6 farklı insan aktivitesinin (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`) derin öğrenme yöntemleriyle sınıflandırılmasını, sistematik karşılaştırmasını ve detaylı hata analizini içerir.

---

## Öne Çıkan Özellikler

- **Veri Sızıntısız Denek Bazlı Bölünme (`Subject-Wise Split`):** %50 örtüşmeli pencerelerden kaynaklanan veri sızıntısını önlemek için 30 denek tamamen kişi bazlı ayrılmıştır:
  - **Eğitim:** 17 denek (5.996 pencere, %58.22)
  - **Doğrulama:** 4 denek (`[6, 15, 22, 28]`, 1.356 pencere, %13.17)
  - **Test:** 9 görülmemiş denek (2.947 pencere, %28.61)
- **4 Farklı Derin Öğrenme Mimarisi (PyTorch):**
  1. **`1D-CNN` (`HAR1DCNN`)** — Ham `(128, 9)` zaman serisi + Çift Havuzlama (Avg + Max Pooling)
  2. **`BiLSTM` (`HARBiLSTM`)** — Ham `(128, 9)` zaman serisi üzerinde 2 katmanlı Çift Yönlü LSTM
  3. **`CNN-BiLSTM-Attention` (`HARCNNBiLSTM`)** — Hibrit 1D-CNN + BiLSTM + Bahdanau Zamansal Dikkat (Temporal Attention)
  4. **`Derin MLP` (`HARFeatureMLP`)** — 561 el yapımı zaman/frekans özniteliği üzerinde derin sınıflandırıcı
- **Kapsamlı Değerlendirme & Yorumlanabilirlik:** Accuracy, Macro/Weighted Precision-Recall-F1, Multi-class OvR ROC-AUC, Karmaşıklık Matrisleri, çıkarım hızı (`ms/örnek`), denek bazlı hata analizi, en yüksek güvenli hatalı sinyaller ve **Zamansal Dikkat (Temporal Attention)** haritası.

---

## Test Kümesi Sonuçları (2.947 Örnek, 9 Görülmemiş Denek)

| Model | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Weighted F1 (%) | ROC-AUC (OvR) | Parametre | Eğitim (sn) | Çıkarım (ms/örnek) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Derin MLP (561 Öznitelik)** | **96.00** | **96.09** | **95.92** | **95.99** | **95.99** | 0.9956 | 185,862 | 11.9 | 0.0089 |
| **BiLSTM (Ham Sinyal)** | **95.52** | **95.62** | **95.55** | **95.50** | **95.50** | **0.9971** | 604,550 | 46.0 | 0.0768 |
| **1D-CNN (Ham Sinyal)** | 94.67 | 94.78 | 94.80 | 94.77 | 94.65 | 0.9952 | 209,606 | 23.6 | 0.0146 |
| **CNN-BiLSTM-Attention (Ham Sinyal)** | 92.09 | 92.15 | 92.35 | 92.18 | 92.10 | 0.9854 | 754,503 | 23.6 | 0.0347 |

### Temel Bulgular
- **Dinamik vs. Statik Uzmanlaşma:** `1D-CNN`, dinamik sınıfların tamamında (`WALKING` %100.00 F1, `WALKING_UPSTAIRS` %97.73 F1, `WALKING_DOWNSTAIRS` %98.25 F1) tüm modelleri geride bırakırken `BiLSTM`'den **5.2 kat daha hızlı** çıkarım süresi sunar.
- **Hata Analizi (BiLSTM):** Toplam 132 hatanın **%59.1'i** (`SITTING` ↔ `STANDING`, 78 örnek) yerçekimi yönelimi benzerliğinden, **%66.7'si** (`88/132`) ise tek başına **Denek #10**'daki bireysel telefon yerleşim açısı ve yürüyüş farkından kaynaklanmaktadır (3 test deneğinde `%100.0` doğruluk elde edilmiştir).

### Örnek Görseller

![Model Karşılaştırması](outputs/figures/08_model_karsilastirma_metrikler.png)

![Karmaşıklık Matrisleri](outputs/figures/07_confusion_matrix_karsilastirma.png)

![Hata Analizi](outputs/figures/11_hata_analizi_denek_ve_ciftler.png)

![Zamansal Dikkat Haritası](outputs/figures/13_temporal_attention_haritasi.png)

---

## Proje Yapısı

```text
├── main.py                              # Tüm deney hattını (EDA + 4 Model + Hata Analizi) çalıştıran ana betik
├── build_report_docx.py                 # Deney çıktılarından otomatik Word (.docx) raporu üreten betik
├── Proje4_Insan_Aktivitesi_Tanima_Raporu.docx  # 13 grafik ve 10 tabloyu içeren bilimsel proje raporu
├── proje4_har_derin_ogrenme.ipynb       # Yerel / Google Colab uyumlu bağımsız Jupyter Notebook
├── requirements.txt                     # Python bağımlılıkları
├── RAPOR_TASLAGI_VE_REHBER.md           # Rapor hazırlama rehberi ve taslağı
├── src/
│   ├── config.py                        # Sabitler, yollar, sınıf adları ve hiperparametreler
│   ├── data_loader.py                   # Denek bazlı bölme, .npz önbellek ve Z-score standardizasyon
│   ├── eda.py                           # Keşifsel veri analizi ve 300-DPI grafik üretimi
│   ├── models.py                        # 1D-CNN, BiLSTM, CNN-BiLSTM-Attention, Derin MLP
│   ├── trainer.py                       # AdamW, Label Smoothing, Early Stopping ve veri artırma
│   └── evaluation.py                    # Test metrikleri, Confusion Matrix, ROC, Hata Analizi, Attention
└── outputs/
    ├── figures/                         # 13 adet 300-DPI grafik
    └── results/                         # CSV, JSON ve Markdown deney tabloları
```

---

## Kurulum ve Çalıştırma

1. [UCI HAR Veri Setini](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) indirip `human+activity+recognition+using+smartphones.zip` olarak proje kök klasörüne yerleştirin *(veya veri setini otomatik indiren `proje4_har_derin_ogrenme.ipynb` defterini Google Colab'da çalıştırın)*.
2. Bağımlılıkları kurun:
   ```bash
   python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
   python -m pip install -r requirements.txt
   ```
3. Tüm EDA, eğitim, değerlendirme ve hata analizi hattını çalıştırın:
   ```bash
   python main.py
   ```
4. Word raporunu yeniden oluşturmak için:
   ```bash
   python build_report_docx.py
   ```

---

## Kaynakça
- Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. ESANN 2013.
