"""UCI HAR veri setini çıkarma, yükleme, denek bazlı bölme ve ön işleme modülü.

Önemli bilimsel tasarım kararları:
1. Veri Sızıntısının Önlenmesi (Subject-Wise Split):
   UCI HAR verisi %50 örtüşmeli kayan pencerelerden oluştuğu için rastgele
   eğitim/doğrulama bölmesi komşu pencerelerin hem eğitim hem doğrulama kümesine
   düşmesine (data leakage) yol açar. Bu modül, doğrulama kümesini tamamen ayrı
   deneklerden (VAL_SUBJECTS) oluşturarak gerçek test koşulunu yansıtır.
2. Ön İşlemede Sızıntı Koruması:
   Kanal bazlı (ham zaman serisi) ve öznitelik bazlı (561 öznitelik) Z-score
   standardizasyon istatistikleri (ortalama ve standart sapma) YALNIZCA eğitim
   bölümünden hesaplanır; doğrulama ve test kümelerine aynı parametreler uygulanır.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .config import (
    ACTIVITY_NAMES,
    CACHE_PATH,
    DATA_DIR,
    DATASET_DIR,
    SIGNAL_NAMES,
    VAL_SUBJECTS,
    ZIP_PATH,
)


@dataclass
class HARDatasetBundle:
    """Eğitim, doğrulama ve test bölünmelerini ham + öznitelik biçiminde tutar."""

    # Ham zaman serileri: (N, 128, 9) - standardize edilmiş
    X_raw_train: np.ndarray
    X_raw_val: np.ndarray
    X_raw_test: np.ndarray

    # Ham zaman serileri: (N, 128, 9) - orijinal fiziksel birimlerde (g ve rad/sn)
    X_raw_train_unscaled: np.ndarray
    X_raw_val_unscaled: np.ndarray
    X_raw_test_unscaled: np.ndarray

    # 561 el yapımı öznitelik: (N, 561) - standardize edilmiş
    X_feat_train: np.ndarray
    X_feat_val: np.ndarray
    X_feat_test: np.ndarray

    # Etiketler: (N,) 0..5 aralığında int64
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray

    # Denek numaraları: (N,) int64
    subj_train: np.ndarray
    subj_val: np.ndarray
    subj_test: np.ndarray

    # Standardizasyon istatistikleri (raporlama ve yeniden kullanım için)
    raw_mean: np.ndarray  # (1, 1, 9)
    raw_std: np.ndarray   # (1, 1, 9)
    feat_mean: np.ndarray  # (1, 561)
    feat_std: np.ndarray   # (1, 561)


def extract_dataset_if_needed(
    zip_path: Path = ZIP_PATH,
    data_dir: Path = DATA_DIR,
    dataset_dir: Path = DATASET_DIR,
) -> Path:
    """Dataset çıkarılmamışsa iç içe zip arşivini otomatik olarak çıkarır."""
    expected_marker = dataset_dir / "train" / "y_train.txt"
    if expected_marker.exists():
        return dataset_dir

    if not zip_path.exists():
        raise FileNotFoundError(
            f"Veri seti bulunamadı: ne '{dataset_dir}' ne de '{zip_path}' mevcut."
        )

    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Veri] '{zip_path.name}' çıkarılıyor -> '{data_dir}' ...")

    with zipfile.ZipFile(zip_path, "r") as outer_zip:
        names = outer_zip.namelist()
        inner_zips = [n for n in names if n.endswith(".zip")]
        if inner_zips:
            inner_bytes = outer_zip.read(inner_zips[0])
            with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as inner_zip:
                for member in inner_zip.infolist():
                    if (
                        member.filename.startswith("__MACOSX")
                        or ".DS_Store" in member.filename
                        or "/._" in member.filename
                    ):
                        continue
                    inner_zip.extract(member, data_dir)
        else:
            for member in outer_zip.infolist():
                if member.filename.startswith("__MACOSX") or ".DS_Store" in member.filename:
                    continue
                outer_zip.extract(member, data_dir)

    if not expected_marker.exists():
        raise RuntimeError(f"Arşiv çıkarıldı ancak '{expected_marker}' bulunamadı.")
    return dataset_dir


def _read_whitespace_matrix(file_path: Path) -> np.ndarray:
    """Boşlukla ayrılmış sayısal metin dosyasını pandas C ayrıştırıcısıyla hızlı okur."""
    df = pd.read_csv(file_path, sep=r"\s+", header=None, dtype=np.float32)
    return df.to_numpy(dtype=np.float32)


def _load_split_from_txt(dataset_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """'train' veya 'test' klasöründeki ham sinyalleri, 561 özniteliği, etiketleri ve denek ID'lerini okur."""
    split_dir = dataset_dir / split
    inertial_dir = split_dir / "Inertial Signals"

    channels = [
        _read_whitespace_matrix(inertial_dir / f"{sig}_{split}.txt")
        for sig in SIGNAL_NAMES
    ]
    X_raw = np.stack(channels, axis=-1).astype(np.float32)  # (N, 128, 9)
    X_feat = _read_whitespace_matrix(split_dir / f"X_{split}.txt")  # (N, 561)
    y = pd.read_csv(split_dir / f"y_{split}.txt", header=None).to_numpy().ravel().astype(np.int64) - 1
    subjects = pd.read_csv(split_dir / f"subject_{split}.txt", header=None).to_numpy().ravel().astype(np.int64)
    return X_raw, X_feat, y, subjects


def load_raw_arrays(
    dataset_dir: Path = DATASET_DIR,
    cache_path: Path = CACHE_PATH,
    use_cache: bool = True,
) -> dict[str, np.ndarray]:
    """Orijinal train/test dizilerini okur; sonraki çalışmalarda hız için .npz önbelleği kullanır."""
    extract_dataset_if_needed(dataset_dir=dataset_dir)

    if use_cache and cache_path.exists():
        data = np.load(cache_path)
        return {k: data[k] for k in data.files}

    print("[Veri] Ham metin dosyaları okunuyor (ilk seferde ~5-10 sn sürebilir)...")
    X_raw_tr, X_feat_tr, y_tr, subj_tr = _load_split_from_txt(dataset_dir, "train")
    X_raw_te, X_feat_te, y_te, subj_te = _load_split_from_txt(dataset_dir, "test")

    arrays = {
        "X_raw_train_full": X_raw_tr,
        "X_feat_train_full": X_feat_tr,
        "y_train_full": y_tr,
        "subj_train_full": subj_tr,
        "X_raw_test": X_raw_te,
        "X_feat_test": X_feat_te,
        "y_test": y_te,
        "subj_test": subj_te,
    }
    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **arrays)
        print(f"[Veri] Hızlı yükleme önbelleği kaydedildi: '{cache_path}'")
    return arrays


def load_har_data(
    val_subjects: Sequence[int] = VAL_SUBJECTS,
    use_cache: bool = True,
) -> HARDatasetBundle:
    """UCI HAR verisini yükler, denek bazlı Train/Val/Test bölmesi ve Z-score standardizasyon uygular."""
    arrays = load_raw_arrays(use_cache=use_cache)

    X_raw_full = arrays["X_raw_train_full"]
    X_feat_full = arrays["X_feat_train_full"]
    y_full = arrays["y_train_full"]
    subj_full = arrays["subj_train_full"]

    X_raw_test_unscaled = arrays["X_raw_test"]
    X_feat_test_unscaled = arrays["X_feat_test"]
    y_test = arrays["y_test"]
    subj_test = arrays["subj_test"]

    # Denek bazlı eğitim / doğrulama ayrımı
    val_mask = np.isin(subj_full, list(val_subjects))
    train_mask = ~val_mask

    if not np.any(val_mask) or not np.any(train_mask):
        raise ValueError(f"Geçersiz doğrulama denek listesi: {val_subjects}")

    X_raw_train_unscaled = X_raw_full[train_mask]
    X_raw_val_unscaled = X_raw_full[val_mask]
    X_feat_train_unscaled = X_feat_full[train_mask]
    X_feat_val_unscaled = X_feat_full[val_mask]

    y_train = y_full[train_mask]
    y_val = y_full[val_mask]
    subj_train = subj_full[train_mask]
    subj_val = subj_full[val_mask]

    # Sızıntı doğrulaması (kesişimler kesinlikle boş olmalı)
    s_tr, s_va, s_te = set(subj_train.tolist()), set(subj_val.tolist()), set(subj_test.tolist())
    assert s_tr.isdisjoint(s_va), "Eğitim ve doğrulama denekleri çakışıyor!"
    assert s_tr.isdisjoint(s_te), "Eğitim ve test denekleri çakışıyor!"
    assert s_va.isdisjoint(s_te), "Doğrulama ve test denekleri çakışıyor!"

    # Kanal bazlı Z-score standardizasyon (yalnızca train üzerinden float64 hassasiyetinde hesaplanır)
    raw_mean = X_raw_train_unscaled.mean(axis=(0, 1), keepdims=True, dtype=np.float64)
    raw_std = X_raw_train_unscaled.std(axis=(0, 1), keepdims=True, dtype=np.float64) + 1e-8

    X_raw_train = ((X_raw_train_unscaled.astype(np.float64) - raw_mean) / raw_std).astype(np.float32)
    X_raw_val = ((X_raw_val_unscaled.astype(np.float64) - raw_mean) / raw_std).astype(np.float32)
    X_raw_test = ((X_raw_test_unscaled.astype(np.float64) - raw_mean) / raw_std).astype(np.float32)

    # 561 öznitelik için Z-score standardizasyon (yalnızca train üzerinden float64 hassasiyetinde hesaplanır)
    feat_mean = X_feat_train_unscaled.mean(axis=0, keepdims=True, dtype=np.float64)
    feat_std = X_feat_train_unscaled.std(axis=0, keepdims=True, dtype=np.float64) + 1e-8

    X_feat_train = ((X_feat_train_unscaled.astype(np.float64) - feat_mean) / feat_std).astype(np.float32)
    X_feat_val = ((X_feat_val_unscaled.astype(np.float64) - feat_mean) / feat_std).astype(np.float32)
    X_feat_test = ((X_feat_test_unscaled.astype(np.float64) - feat_mean) / feat_std).astype(np.float32)

    return HARDatasetBundle(
        X_raw_train=X_raw_train,
        X_raw_val=X_raw_val,
        X_raw_test=X_raw_test,
        X_raw_train_unscaled=X_raw_train_unscaled,
        X_raw_val_unscaled=X_raw_val_unscaled,
        X_raw_test_unscaled=X_raw_test_unscaled,
        X_feat_train=X_feat_train,
        X_feat_val=X_feat_val,
        X_feat_test=X_feat_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        subj_train=subj_train,
        subj_val=subj_val,
        subj_test=subj_test,
        raw_mean=raw_mean,
        raw_std=raw_std,
        feat_mean=feat_mean,
        feat_std=feat_std,
    )


def summarize_dataset(bundle: HARDatasetBundle) -> pd.DataFrame:
    """Veri setinin sınıf ve bölünme dağılım özetini tablo olarak döndürür."""
    rows = []
    for idx, name in enumerate(ACTIVITY_NAMES):
        n_tr = int((bundle.y_train == idx).sum())
        n_va = int((bundle.y_val == idx).sum())
        n_te = int((bundle.y_test == idx).sum())
        tot = n_tr + n_va + n_te
        rows.append(
            {
                "Sinif_ID": idx + 1,
                "Aktivite": name,
                "Egitim": n_tr,
                "Egitim_%": round(100.0 * n_tr / len(bundle.y_train), 2),
                "Dogrulama": n_va,
                "Dogrulama_%": round(100.0 * n_va / len(bundle.y_val), 2),
                "Test": n_te,
                "Test_%": round(100.0 * n_te / len(bundle.y_test), 2),
                "Toplam": tot,
            }
        )
    return pd.DataFrame(rows)


def print_dataset_report(bundle: HARDatasetBundle) -> None:
    """Veri seti istatistiklerini ve sızıntı kontrolünü konsola yazdırır."""
    total = len(bundle.y_train) + len(bundle.y_val) + len(bundle.y_test)
    print("=" * 72)
    print("UCI HAR VERİ SETİ ÖZETİ (DENEK BAZLI BÖLÜNME)")
    print("=" * 72)
    print(f"Toplam pencere sayısı : {total}")
    print(
        f"  Eğitim    : {len(bundle.y_train):4d} ({100*len(bundle.y_train)/total:5.2f}%) | "
        f"{len(np.unique(bundle.subj_train)):2d} denek -> {sorted(np.unique(bundle.subj_train).tolist())}"
    )
    print(
        f"  Doğrulama : {len(bundle.y_val):4d} ({100*len(bundle.y_val)/total:5.2f}%) | "
        f"{len(np.unique(bundle.subj_val)):2d} denek -> {sorted(np.unique(bundle.subj_val).tolist())}"
    )
    print(
        f"  Test      : {len(bundle.y_test):4d} ({100*len(bundle.y_test)/total:5.2f}%) | "
        f"{len(np.unique(bundle.subj_test)):2d} denek -> {sorted(np.unique(bundle.subj_test).tolist())}"
    )
    print(f"Ham sinyal boyutu     : {bundle.X_raw_train.shape} (N, zaman_adımı=128, kanal=9)")
    print(f"Öznitelik boyutu      : {bundle.X_feat_train.shape} (N, öznitelik=561)")
    print(f"Eksik değer (NaN)     : Ham={np.isnan(bundle.X_raw_train).sum()}, Öznitelik={np.isnan(bundle.X_feat_train).sum()}")
    print("\nSınıf Dağılımı:")
    print(summarize_dataset(bundle).to_string(index=False))
    print("\nKanal İstatistikleri (Eğitim - Standardizasyon Öncesi):")
    for i, sig in enumerate(SIGNAL_NAMES):
        ch = bundle.X_raw_train_unscaled[:, :, i]
        print(
            f"  {sig:12s} | ort={ch.mean():+.4f} | std={ch.std():.4f} | "
            f"min={ch.min():+.4f} | maks={ch.max():+.4f}"
        )
    print("=" * 72)
