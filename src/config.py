"""Proje 4 (UCI HAR) için merkezi yapılandırma ve sabitler."""

from pathlib import Path

# Dizin yolları
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT_ROOT / "human+activity+recognition+using+smartphones.zip"
DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = DATA_DIR / "UCI HAR Dataset"
CACHE_PATH = DATA_DIR / "uci_har_cache.npz"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
RESULTS_DIR = OUTPUT_DIR / "results"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"

# Veri seti sabitleri
SAMPLING_RATE_HZ = 50
WINDOW_SIZE = 128          # 2.56 saniye @ 50 Hz (%50 örtüşmeli kayan pencere)
NUM_CHANNELS = 9
NUM_FEATURES = 561
NUM_CLASSES = 6

SIGNAL_NAMES = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]

SIGNAL_LABELS_TR = {
    "body_acc_x": "Vücut İvmesi X (g)",
    "body_acc_y": "Vücut İvmesi Y (g)",
    "body_acc_z": "Vücut İvmesi Z (g)",
    "body_gyro_x": "Jiroskop X (rad/sn)",
    "body_gyro_y": "Jiroskop Y (rad/sn)",
    "body_gyro_z": "Jiroskop Z (rad/sn)",
    "total_acc_x": "Toplam İvme X (g)",
    "total_acc_y": "Toplam İvme Y (g)",
    "total_acc_z": "Toplam İvme Z (g)",
}

# 0-indeksli sınıf adları (orijinal veri setinde 1..6 -> 0..5'e dönüştürülür)
ACTIVITY_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

ACTIVITY_NAMES_TR = [
    "Yürüme",
    "Merdiven Çıkma",
    "Merdiven İnme",
    "Oturma",
    "Ayakta Durma",
    "Uzanma",
]

# Veri sızıntısını (data leakage) önlemek için denek bazlı doğrulama bölümü
# 21 eğitim deneğinden 4'ü doğrulama (~%18.4), 17'si eğitim (~%81.6) için ayrılır.
# Test kümesindeki 9 denek ([2, 4, 9, 10, 12, 13, 18, 20, 24]) eğitim/doğrulamaya ASLA dahil edilmez.
VAL_SUBJECTS = [6, 15, 22, 28]

# Varsayılan eğitim hiperparametreleri
DEFAULT_SEED = 42
DEFAULT_EPOCHS = 60
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_PATIENCE = 12


def ensure_output_dirs() -> None:
    """Çıktı dizinlerinin var olduğundan emin olur."""
    for d in (DATA_DIR, OUTPUT_DIR, FIGURES_DIR, RESULTS_DIR, CHECKPOINTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
