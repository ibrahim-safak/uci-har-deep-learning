"""Keşifsel Veri Analizi (EDA) ve rapora hazır yüksek çözünürlüklü (300 DPI) grafikler."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import (
    ACTIVITY_NAMES,
    ACTIVITY_NAMES_TR,
    FIGURES_DIR,
    RESULTS_DIR,
    SAMPLING_RATE_HZ,
    SIGNAL_NAMES,
    WINDOW_SIZE,
)
from .data_loader import HARDatasetBundle, summarize_dataset


def _setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.unicode_minus"] = False


def plot_class_distribution(bundle: HARDatasetBundle, out_dir: Path = FIGURES_DIR) -> Path:
    """Eğitim, Doğrulama ve Test kümelerindeki sınıf dağılımını yan yana çizer."""
    _setup_plot_style()
    df = summarize_dataset(bundle)
    labels = [f"{en}\n({tr})" for en, tr in zip(ACTIVITY_NAMES, ACTIVITY_NAMES_TR)]
    x = np.arange(len(labels))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11, 5.2))
    b1 = ax.bar(x - width, df["Egitim"], width, label="Eğitim (17 Denek)", color="#2E86AB")
    b2 = ax.bar(x, df["Dogrulama"], width, label="Doğrulama (4 Denek)", color="#F18F01")
    b3 = ax.bar(x + width, df["Test"], width, label="Test (9 Denek)", color="#C73E1D")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Örnek (Pencere) Sayısı")
    ax.set_title("UCI HAR Veri Seti Sınıf Dağılımı (Denek Bazlı Eğitim / Doğrulama / Test Bölünmesi)")
    ax.legend(frameon=True)
    ax.set_ylim(0, df["Egitim"].max() * 1.18)
    fig.tight_layout()

    out_path = out_dir / "01_sinif_dagilimi.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sample_signals_per_activity(bundle: HARDatasetBundle, out_dir: Path = FIGURES_DIR) -> Path:
    """Her 6 aktivite için örnek bir 2.56 saniyelik pencerenin 3 eksenli ivme ve jiroskop sinyallerini çizer."""
    _setup_plot_style()
    t = np.arange(WINDOW_SIZE) / SAMPLING_RATE_HZ  # saniye

    fig, axes = plt.subplots(6, 2, figsize=(13, 13.5), sharex=True)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for cls_idx, (en_name, tr_name) in enumerate(zip(ACTIVITY_NAMES, ACTIVITY_NAMES_TR)):
        sample_idx = int(np.where(bundle.y_train == cls_idx)[0][0])
        sig = bundle.X_raw_train_unscaled[sample_idx]  # (128, 9)

        # Sol sütun: Toplam İvme (X, Y, Z) -> yerçekimi yönelimini de gösterir
        ax_acc = axes[cls_idx, 0]
        for axis_i, axis_lbl in enumerate(["X", "Y", "Z"]):
            ax_acc.plot(t, sig[:, 6 + axis_i], label=f"Toplam İvme {axis_lbl}", color=colors[axis_i], lw=1.3)
        ax_acc.set_ylabel("İvme (g)", fontsize=9)
        ax_acc.set_title(f"{en_name} ({tr_name}) - Toplam İvme", fontsize=10, fontweight="bold")
        if cls_idx == 0:
            ax_acc.legend(loc="upper right", fontsize=8, ncol=3)

        # Sağ sütun: Jiroskop (X, Y, Z) -> dönme hareketini gösterir
        ax_gyro = axes[cls_idx, 1]
        for axis_i, axis_lbl in enumerate(["X", "Y", "Z"]):
            ax_gyro.plot(t, sig[:, 3 + axis_i], label=f"Jiroskop {axis_lbl}", color=colors[axis_i], lw=1.3)
        ax_gyro.set_ylabel("Açısal Hız (rad/sn)", fontsize=9)
        ax_gyro.set_title(f"{en_name} ({tr_name}) - Jiroskop", fontsize=10, fontweight="bold")
        if cls_idx == 0:
            ax_gyro.legend(loc="upper right", fontsize=8, ncol=3)

    axes[-1, 0].set_xlabel("Zaman (saniye)")
    axes[-1, 1].set_xlabel("Zaman (saniye)")
    fig.suptitle("6 İnsan Aktivitesi İçin Örnek Ham Sensör Zaman Serileri (2.56 sn, 50 Hz)", fontsize=13, y=1.01)
    fig.tight_layout()

    out_path = out_dir / "02_ornek_sensor_sinyalleri.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_frequency_spectrum(bundle: HARDatasetBundle, out_dir: Path = FIGURES_DIR) -> Path:
    """Dinamik ve statik aktivitelerin ortalama FFT (frekans spektrumu) karşılaştırmasını çizer."""
    _setup_plot_style()
    freqs = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / SAMPLING_RATE_HZ)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    palette = sns.color_palette("tab10", len(ACTIVITY_NAMES))

    # Vücut ivmesi büyüklüğü (magnitude) üzerinden ortalama FFT genliği
    body_acc = bundle.X_raw_train_unscaled[:, :, 0:3]
    acc_mag = np.linalg.norm(body_acc, axis=-1)  # (N, 128)
    acc_mag = acc_mag - acc_mag.mean(axis=1, keepdims=True)  # DC bileşeni çıkar

    gyro = bundle.X_raw_train_unscaled[:, :, 3:6]
    gyro_mag = np.linalg.norm(gyro, axis=-1)
    gyro_mag = gyro_mag - gyro_mag.mean(axis=1, keepdims=True)

    for cls_idx, (en_name, tr_name) in enumerate(zip(ACTIVITY_NAMES, ACTIVITY_NAMES_TR)):
        mask = bundle.y_train == cls_idx
        fft_acc = np.abs(np.fft.rfft(acc_mag[mask], axis=1)).mean(axis=0)
        fft_gyro = np.abs(np.fft.rfft(gyro_mag[mask], axis=1)).mean(axis=0)
        lbl = f"{en_name} ({tr_name})"
        axes[0].plot(freqs, fft_acc, label=lbl, color=palette[cls_idx], lw=1.8)
        axes[1].plot(freqs, fft_gyro, label=lbl, color=palette[cls_idx], lw=1.8)

    axes[0].set_title("Vücut İvmesi Büyüklüğü - Ortalama Frekans Spektrumu (FFT)")
    axes[0].set_xlabel("Frekans (Hz)")
    axes[0].set_ylabel("Ortalama Genlik")
    axes[0].set_xlim(0, 15)

    axes[1].set_title("Jiroskop Büyüklüğü - Ortalama Frekans Spektrumu (FFT)")
    axes[1].set_xlabel("Frekans (Hz)")
    axes[1].set_ylabel("Ortalama Genlik")
    axes[1].set_xlim(0, 15)
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    out_path = out_dir / "03_frekans_spektrumu_fft.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_static_posture_gravity(bundle: HARDatasetBundle, out_dir: Path = FIGURES_DIR) -> Path:
    """Statik aktivitelerde (SITTING, STANDING, LAYING) ortalama toplam ivme (yerçekimi yönelimi) dağılımı.

    Bu grafik, SITTING ile STANDING arasındaki yüksek karışıklığın fiziksel nedenini açıklar.
    """
    _setup_plot_style()
    static_indices = [3, 4, 5]  # SITTING, STANDING, LAYING
    rows = []
    for cls_idx in static_indices:
        mask = bundle.y_train == cls_idx
        mean_acc = bundle.X_raw_train_unscaled[mask, :, 6:9].mean(axis=1)  # (N_c, 3)
        for vals in mean_acc:
            rows.append(
                {
                    "Aktivite": f"{ACTIVITY_NAMES[cls_idx]} ({ACTIVITY_NAMES_TR[cls_idx]})",
                    "Toplam İvme X (g)": vals[0],
                    "Toplam İvme Y (g)": vals[1],
                    "Toplam İvme Z (g)": vals[2],
                }
            )
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sns.scatterplot(
        data=df,
        x="Toplam İvme X (g)",
        y="Toplam İvme Y (g)",
        hue="Aktivite",
        alpha=0.5,
        s=18,
        ax=axes[0],
    )
    axes[0].set_title("Statik Aktivitelerde Yerçekimi Yönelimi (X vs Y)")

    sns.boxplot(
        data=df.melt(id_vars="Aktivite", var_name="Eksen", value_name="Ortalama İvme (g)"),
        x="Eksen",
        y="Ortalama İvme (g)",
        hue="Aktivite",
        ax=axes[1],
    )
    axes[1].set_title("Statik Aktivitelerde Eksen Bazlı Ortalama İvme Dağılımı")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    out_path = out_dir / "04_statik_aktiviteler_yercekimi.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_channel_scales(bundle: HARDatasetBundle, out_dir: Path = FIGURES_DIR) -> Path:
    """Standardizasyon öncesi ve sonrası 9 sensör kanalının ölçek dağılımını karşılaştırır."""
    _setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Rastgele alt örnekleme (çizim hızı için)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(bundle.X_raw_train_unscaled), size=min(1000, len(bundle.X_raw_train_unscaled)), replace=False)

    raw_flat = bundle.X_raw_train_unscaled[idx].reshape(-1, 9)
    scaled_flat = bundle.X_raw_train[idx].reshape(-1, 9)

    axes[0].boxplot([raw_flat[:, i] for i in range(9)], showfliers=False)
    axes[0].set_xticks(range(1, 10))
    axes[0].set_xticklabels(SIGNAL_NAMES, rotation=40, ha="right")
    axes[0].set_title("Ön İşleme Öncesi Kanal Ölçekleri (Ham Birimler)")
    axes[0].set_ylabel("Sensör Değeri (g veya rad/sn)")

    axes[1].boxplot([scaled_flat[:, i] for i in range(9)], showfliers=False)
    axes[1].set_xticks(range(1, 10))
    axes[1].set_xticklabels(SIGNAL_NAMES, rotation=40, ha="right")
    axes[1].set_title("Kanal Bazlı Z-Score Standardizasyonu Sonrası")
    axes[1].set_ylabel("Standardize Değer (Z-Score)")

    fig.tight_layout()
    out_path = out_dir / "05_kanal_standardizasyon_karsilastirma.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_full_eda(bundle: HARDatasetBundle, out_dir: Path = FIGURES_DIR, results_dir: Path = RESULTS_DIR) -> list[Path]:
    """Tüm EDA grafiklerini ve veri seti özet CSV tablolarını üretir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_df = summarize_dataset(bundle)
    summary_df.to_csv(results_dir / "dataset_sinif_dagilimi.csv", index=False, encoding="utf-8-sig")

    # Kanal istatistikleri tablosu
    ch_rows = []
    for i, sig in enumerate(SIGNAL_NAMES):
        ch = bundle.X_raw_train_unscaled[:, :, i]
        ch_rows.append(
            {
                "Kanal": sig,
                "Ortalama": round(float(ch.mean()), 4),
                "Std_Sapma": round(float(ch.std()), 4),
                "Min": round(float(ch.min()), 4),
                "Maks": round(float(ch.max()), 4),
            }
        )
    pd.DataFrame(ch_rows).to_csv(results_dir / "kanal_istatistikleri.csv", index=False, encoding="utf-8-sig")

    paths = [
        plot_class_distribution(bundle, out_dir),
        plot_sample_signals_per_activity(bundle, out_dir),
        plot_frequency_spectrum(bundle, out_dir),
        plot_static_posture_gravity(bundle, out_dir),
        plot_channel_scales(bundle, out_dir),
    ]
    print(f"[EDA] {len(paths)} grafik kaydedildi -> '{out_dir}'")
    return paths
