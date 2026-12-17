# Test Kümesi Model Karşılaştırma Sonuçları (UCI HAR)

| Model | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Weighted F1 (%) | ROC-AUC (OvR) | Parametre | Eğitim (sn) | Çıkarım (ms/örnek) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Derin MLP (561 Öznitelik) | 96.00 | 96.09 | 95.92 | 95.99 | 95.99 | 0.9956 | 185,862 | 11.9 | 0.0089 |
| BiLSTM (Ham Sinyal) | 95.52 | 95.62 | 95.55 | 95.50 | 95.50 | 0.9971 | 604,550 | 46.0 | 0.0768 |
| 1D-CNN (Ham Sinyal) | 94.67 | 94.78 | 94.80 | 94.77 | 94.65 | 0.9952 | 209,606 | 23.6 | 0.0146 |
| CNN-BiLSTM-Attention (Ham Sinyal) | 92.09 | 92.15 | 92.35 | 92.18 | 92.10 | 0.9854 | 754,503 | 23.6 | 0.0347 |