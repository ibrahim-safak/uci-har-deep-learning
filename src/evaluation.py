"""Kapsamlı test değerlendirmesi, model karşılaştırma grafikleri, hata analizi ve dikkat görselleştirme."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    ACTIVITY_NAMES,
    ACTIVITY_NAMES_TR,
    FIGURES_DIR,
    NUM_CLASSES,
    RESULTS_DIR,
    SAMPLING_RATE_HZ,
    WINDOW_SIZE,
)
from .data_loader import HARDatasetBundle
from .models import MODEL_SPECS, count_trainable_parameters
from .trainer import TrainingHistory


def _setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.unicode_minus"] = False


@dataclass
class EvaluationResult:
    """Bir modelin test kümesi üzerindeki tüm performans metrikleri ve tahmin çıktıları."""

    model_key: str
    display_name: str
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    roc_auc_ovr_macro: float
    num_params: int
    inference_ms_per_sample: float
    train_time_s: float
    best_epoch: int
    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray
    conf_matrix: np.ndarray
    per_class_df: pd.DataFrame


def evaluate_on_test(
    model: nn.Module,
    model_key: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
    history: TrainingHistory,
    device: torch.device,
    batch_size: int = 128,
) -> EvaluationResult:
    """Eğitilmiş modeli dokunulmamış test kümesinde değerlendirir ve tüm zorunlu metrikleri hesaplar."""
    model.eval()
    model = model.to(device)
    ds = TensorDataset(torch.from_numpy(X_test.astype(np.float32)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    # Isınma turu (GPU ölçümü için)
    with torch.no_grad():
        sample_x = next(iter(loader))[0].to(device)
        _ = model(sample_x)
        if device.type == "cuda":
            torch.cuda.synchronize()

    probs_list: list[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device, non_blocking=True)
            logits = model(xb)
            probs = torch.softmax(logits, dim=-1)
            probs_list.append(probs.cpu().numpy())
        if device.type == "cuda":
            torch.cuda.synchronize()
    infer_elapsed_s = time.perf_counter() - t0

    y_prob = np.concatenate(probs_list, axis=0)
    y_pred = y_prob.argmax(axis=1)
    y_true = y_test.astype(np.int64)

    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_p = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_r = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
    roc_auc = float(roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr"))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=ACTIVITY_NAMES,
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = []
    for en, tr in zip(ACTIVITY_NAMES, ACTIVITY_NAMES_TR):
        r = report_dict[en]
        per_class_rows.append(
            {
                "Aktivite": en,
                "Aktivite_TR": tr,
                "Precision": round(r["precision"], 4),
                "Recall": round(r["recall"], 4),
                "F1_Score": round(r["f1-score"], 4),
                "Support": int(r["support"]),
            }
        )

    return EvaluationResult(
        model_key=model_key,
        display_name=MODEL_SPECS[model_key]["display_name"],
        accuracy=acc,
        macro_precision=macro_p,
        macro_recall=macro_r,
        macro_f1=macro_f1,
        weighted_precision=weighted_p,
        weighted_recall=weighted_r,
        weighted_f1=weighted_f1,
        roc_auc_ovr_macro=roc_auc,
        num_params=count_trainable_parameters(model),
        inference_ms_per_sample=(infer_elapsed_s * 1000.0) / len(y_true),
        train_time_s=history.total_train_time_s,
        best_epoch=history.best_epoch,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        conf_matrix=cm,
        per_class_df=pd.DataFrame(per_class_rows),
    )


def save_comparison_tables(
    results: dict[str, EvaluationResult],
    results_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    """Model karşılaştırma tablosunu CSV, Markdown ve JSON biçimlerinde kaydeder."""
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for res in results.values():
        rows.append(
            {
                "Model": res.display_name,
                "Accuracy_%": round(res.accuracy * 100, 2),
                "Macro_Precision_%": round(res.macro_precision * 100, 2),
                "Macro_Recall_%": round(res.macro_recall * 100, 2),
                "Macro_F1_%": round(res.macro_f1 * 100, 2),
                "Weighted_F1_%": round(res.weighted_f1 * 100, 2),
                "ROC_AUC_OvR": round(res.roc_auc_ovr_macro, 4),
                "Parametre_Sayisi": res.num_params,
                "Egitim_Suresi_sn": round(res.train_time_s, 1),
                "Cikarim_ms_ornek": round(res.inference_ms_per_sample, 4),
                "En_Iyi_Epoch": res.best_epoch,
            }
        )
        res.per_class_df.to_csv(
            results_dir / f"sinif_bazli_metrikler_{res.model_key}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    comp_df = pd.DataFrame(rows).sort_values("Macro_F1_%", ascending=False).reset_index(drop=True)
    comp_df.to_csv(results_dir / "model_karsilastirma.csv", index=False, encoding="utf-8-sig")

    # Rapora doğrudan kopyalanabilecek Markdown tablosu
    md_lines = [
        "# Test Kümesi Model Karşılaştırma Sonuçları (UCI HAR)",
        "",
        "| Model | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Weighted F1 (%) | ROC-AUC (OvR) | Parametre | Eğitim (sn) | Çıkarım (ms/örnek) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in comp_df.iterrows():
        md_lines.append(
            f"| {r['Model']} | {r['Accuracy_%']:.2f} | {r['Macro_Precision_%']:.2f} | "
            f"{r['Macro_Recall_%']:.2f} | {r['Macro_F1_%']:.2f} | {r['Weighted_F1_%']:.2f} | "
            f"{r['ROC_AUC_OvR']:.4f} | {r['Parametre_Sayisi']:,} | {r['Egitim_Suresi_sn']:.1f} | "
            f"{r['Cikarim_ms_ornek']:.4f} |"
        )
    (results_dir / "model_karsilastirma.md").write_text("\n".join(md_lines), encoding="utf-8")

    # Özet JSON
    summary_json = comp_df.to_dict(orient="records")
    (results_dir / "model_karsilastirma.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return comp_df


def plot_training_curves(
    histories: dict[str, TrainingHistory],
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Tüm modellerin eğitim/doğrulama kayıp (loss) ve doğrulama Macro-F1 eğrilerini çizer."""
    _setup_style()
    n = len(histories)
    fig, axes = plt.subplots(2, n, figsize=(4.5 * n, 7.6), sharex=False)
    if n == 1:
        axes = axes.reshape(2, 1)

    for col, (key, hist) in enumerate(histories.items()):
        ep = np.arange(1, len(hist.train_loss) + 1)
        title = MODEL_SPECS[key]["display_name"]

        # Üst sıra: Loss
        ax_loss = axes[0, col]
        ax_loss.plot(ep, hist.train_loss, label="Eğitim Kaybı", color="#1f77b4", lw=1.8)
        ax_loss.plot(ep, hist.val_loss, label="Doğrulama Kaybı", color="#d62728", lw=1.8)
        ax_loss.axvline(hist.best_epoch, color="gray", ls="--", lw=1.1, label=f"En İyi (Ep {hist.best_epoch})")
        ax_loss.set_title(title, fontsize=10, fontweight="bold")
        ax_loss.set_ylabel("Cross-Entropy Kaybı" if col == 0 else "")
        ax_loss.legend(fontsize=8)

        # Alt sıra: Accuracy & Macro-F1
        ax_f1 = axes[1, col]
        ax_f1.plot(ep, np.array(hist.train_acc) * 100, label="Eğitim Acc (%)", color="#2ca02c", lw=1.6, alpha=0.8)
        ax_f1.plot(ep, np.array(hist.val_acc) * 100, label="Doğrulama Acc (%)", color="#ff7f0e", lw=1.6)
        ax_f1.plot(ep, np.array(hist.val_macro_f1) * 100, label="Doğrulama Macro-F1 (%)", color="#9467bd", lw=2.0)
        ax_f1.axvline(hist.best_epoch, color="gray", ls="--", lw=1.1)
        ax_f1.set_xlabel("Epoch")
        ax_f1.set_ylabel("Skor (%)" if col == 0 else "")
        ax_f1.set_ylim(50, 101)
        ax_f1.legend(fontsize=7.5, loc="lower right")

    fig.suptitle("Modellerin Eğitim ve Doğrulama Öğrenme Eğrileri", fontsize=13, y=1.01)
    fig.tight_layout()
    out_path = out_dir / "06_egitim_egrileri.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion_matrices(
    results: dict[str, EvaluationResult],
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Tüm modellerin normalize edilmiş + ham sayılı karmaşıklık matrislerini (Confusion Matrix) çizer."""
    _setup_style()
    keys = list(results.keys())
    n = len(keys)
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))

    short_labels = ["WALK", "UPSTAIRS", "DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 5.4 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, key in zip(axes_flat, keys):
        res = results[key]
        cm = res.conf_matrix
        cm_norm = cm.astype(np.float64) / (cm.sum(axis=1, keepdims=True) + 1e-12)

        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

        sns.heatmap(
            cm_norm * 100,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            cbar=False,
            xticklabels=short_labels,
            yticklabels=short_labels,
            annot_kws={"size": 8},
            ax=ax,
        )
        ax.set_title(
            f"{res.display_name}\nAcc: {res.accuracy*100:.2f}% | Macro-F1: {res.macro_f1*100:.2f}%",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xlabel("Tahmin Edilen Sınıf")
        ax.set_ylabel("Gerçek Sınıf")
        ax.tick_params(axis="x", rotation=25)

    for ax in axes_flat[len(keys) :]:
        ax.axis("off")

    fig.suptitle("Test Kümesi Karmaşıklık Matrisleri (Sayı ve Satır Yüzdesi)", fontsize=13, y=1.01)
    fig.tight_layout()
    out_path = out_dir / "07_confusion_matrix_karsilastirma.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison_bars(
    results: dict[str, EvaluationResult],
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Modellerin genel test metriklerini (Accuracy, Precision, Recall, Macro-F1, ROC-AUC) karşılaştırır."""
    _setup_style()
    metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "ROC-AUC (x100)"]
    rows = []
    for res in results.values():
        vals = [
            res.accuracy * 100,
            res.macro_precision * 100,
            res.macro_recall * 100,
            res.macro_f1 * 100,
            res.roc_auc_ovr_macro * 100,
        ]
        for m, v in zip(metrics, vals):
            rows.append({"Model": res.display_name, "Metrik": m, "Skor (%)": v})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    sns.barplot(data=df, x="Metrik", y="Skor (%)", hue="Model", palette="viridis", ax=ax)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=7.5, padding=2)

    min_val = max(0, df["Skor (%)"].min() - 6)
    ax.set_ylim(min_val, 102)
    ax.set_title("Derin Öğrenme Modellerinin Test Kümesi Performans Karşılaştırması")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()

    out_path = out_dir / "08_model_karsilastirma_metrikler.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_per_class_f1(
    results: dict[str, EvaluationResult],
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Sınıf bazlı F1-score değerlerini tüm modeller için yan yana karşılaştırır."""
    _setup_style()
    rows = []
    for res in results.values():
        for _, r in res.per_class_df.iterrows():
            rows.append(
                {
                    "Aktivite": f"{r['Aktivite']}\n({r['Aktivite_TR']})",
                    "Model": res.display_name,
                    "F1-Score (%)": r["F1_Score"] * 100,
                }
            )
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(12, 5.2))
    sns.barplot(data=df, x="Aktivite", y="F1-Score (%)", hue="Model", palette="Set2", ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=7.5, padding=2)

    ax.set_ylim(max(0, df["F1-Score (%)"].min() - 8), 103)
    ax.set_title("Aktivite Sınıflarına Göre F1-Score Karşılaştırması")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()

    out_path = out_dir / "09_sinif_bazli_f1_karsilastirma.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_roc_curves(
    best_res: EvaluationResult,
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """En başarılı modelin çok sınıflı (One-vs-Rest) ROC eğrilerini çizer."""
    _setup_style()
    y_bin = label_binarize(best_res.y_true, classes=list(range(NUM_CLASSES)))

    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    palette = sns.color_palette("tab10", NUM_CLASSES)

    for i in range(NUM_CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], best_res.y_prob[:, i])
        auc_i = roc_auc_score(y_bin[:, i], best_res.y_prob[:, i])
        ax.plot(
            fpr,
            tpr,
            color=palette[i],
            lw=2.0,
            label=f"{ACTIVITY_NAMES[i]} ({ACTIVITY_NAMES_TR[i]}) — AUC = {auc_i:.4f}",
        )

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Rastgele Sınıflandırıcı (AUC = 0.50)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("Yanlış Pozitif Oranı (False Positive Rate)")
    ax.set_ylabel("Doğru Pozitif Oranı (True Positive Rate)")
    ax.set_title(
        f"Çok Sınıflı (OvR) ROC Eğrileri — {best_res.display_name}\n"
        f"(Macro ROC-AUC = {best_res.roc_auc_ovr_macro:.4f})"
    )
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.tight_layout()

    out_path = out_dir / "10_roc_egrileri_en_iyi_model.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_error_analysis(
    best_res: EvaluationResult,
    bundle: HARDatasetBundle,
    out_dir: Path = FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
) -> tuple[Path, Path]:
    """Kapsamlı hata analizi: denek bazlı doğruluk, en çok karışan sınıf çiftleri ve en yüksek güvenli hatalar."""
    _setup_style()
    y_true = best_res.y_true
    y_pred = best_res.y_pred
    y_prob = best_res.y_prob
    subj_test = bundle.subj_test

    # 1) Denek bazlı test doğruluğu
    subj_rows = []
    for s in sorted(np.unique(subj_test)):
        mask = subj_test == s
        acc_s = float((y_pred[mask] == y_true[mask]).mean()) * 100
        err_cnt = int((y_pred[mask] != y_true[mask]).sum())
        subj_rows.append(
            {
                "Denek_ID": int(s),
                "Ornek_Sayisi": int(mask.sum()),
                "Hatali_Sayisi": err_cnt,
                "Dogruluk_%": round(acc_s, 2),
            }
        )
    subj_df = pd.DataFrame(subj_rows)
    subj_df.to_csv(results_dir / f"denek_bazli_hatalar_{best_res.model_key}.csv", index=False, encoding="utf-8-sig")

    # 2) En çok karışan sınıf çiftleri
    pair_rows = []
    cm = best_res.conf_matrix
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                pair_rows.append(
                    {
                        "Gercek": ACTIVITY_NAMES[i],
                        "Tahmin": ACTIVITY_NAMES[j],
                        "Cift": f"{ACTIVITY_NAMES[i]} -> {ACTIVITY_NAMES[j]}",
                        "Hata_Sayisi": int(cm[i, j]),
                    }
                )
    pair_df = pd.DataFrame(pair_rows).sort_values("Hata_Sayisi", ascending=False).reset_index(drop=True)
    pair_df.to_csv(results_dir / f"karisan_sinif_ciftleri_{best_res.model_key}.csv", index=False, encoding="utf-8-sig")

    # Grafik 11: Denek bazlı doğruluk + En çok karışan çiftler
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    colors = ["#d62728" if v < best_res.accuracy * 100 else "#2E86AB" for v in subj_df["Dogruluk_%"]]
    bars = axes[0].bar(subj_df["Denek_ID"].astype(str), subj_df["Dogruluk_%"], color=colors)
    axes[0].axhline(best_res.accuracy * 100, color="black", ls="--", lw=1.2, label=f"Genel Ortalama ({best_res.accuracy*100:.2f}%)")
    axes[0].bar_label(bars, fmt="%.1f%%", fontsize=8, padding=2)
    axes[0].set_ylim(max(0, subj_df["Dogruluk_%"].min() - 10), 104)
    axes[0].set_xlabel("Test Deneği ID")
    axes[0].set_ylabel("Doğruluk (%)")
    axes[0].set_title(f"Test Deneklerine Göre Doğruluk ({best_res.display_name})")
    axes[0].legend(fontsize=8.5)

    top_pairs = pair_df.head(8)
    if len(top_pairs) > 0:
        sns.barplot(
            data=top_pairs,
            y="Cift",
            x="Hata_Sayisi",
            hue="Cift",
            palette="Reds_r",
            legend=False,
            ax=axes[1],
        )
        for c in axes[1].containers:
            axes[1].bar_label(c, fmt="%d", padding=3, fontsize=8.5)
    axes[1].set_xlabel("Yanlış Sınıflandırma Sayısı")
    axes[1].set_ylabel("Gerçek -> Tahmin")
    axes[1].set_title("En Sık Karıştırılan Aktivite Çiftleri")

    fig.tight_layout()
    path_subj = out_dir / "11_hata_analizi_denek_ve_ciftler.png"
    fig.savefig(path_subj, bbox_inches="tight")
    plt.close(fig)

    # 3) Grafik 12: En yüksek güvenle yanlış sınıflandırılan 6 test örneğinin ham sinyalleri
    wrong_idx = np.where(y_pred != y_true)[0]
    t = np.arange(WINDOW_SIZE) / SAMPLING_RATE_HZ

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), sharex=True)
    axes_flat = axes.ravel()

    if len(wrong_idx) > 0:
        confidences = y_prob[wrong_idx, y_pred[wrong_idx]]
        top_wrong = wrong_idx[np.argsort(-confidences)[:6]]
        wrong_records = []

        for ax, idx in zip(axes_flat, top_wrong):
            sig = bundle.X_raw_test_unscaled[idx]  # (128, 9)
            true_lbl = ACTIVITY_NAMES[y_true[idx]]
            pred_lbl = ACTIVITY_NAMES[y_pred[idx]]
            conf = float(y_prob[idx, y_pred[idx]]) * 100
            subj_id = int(subj_test[idx])

            wrong_records.append(
                {
                    "Test_Indeksi": int(idx),
                    "Denek_ID": subj_id,
                    "Gercek_Sinif": true_lbl,
                    "Tahmin_Edilen": pred_lbl,
                    "Tahmin_Guveni_%": round(conf, 2),
                    "Gercek_Sinif_Olasiligi_%": round(float(y_prob[idx, y_true[idx]]) * 100, 2),
                }
            )

            ax.plot(t, sig[:, 6], label="Toplam İvme X", color="#1f77b4", lw=1.3)
            ax.plot(t, sig[:, 7], label="Toplam İvme Y", color="#ff7f0e", lw=1.3)
            ax.plot(t, sig[:, 8], label="Toplam İvme Z", color="#2ca02c", lw=1.3)
            ax.plot(t, sig[:, 3], label="Jiroskop X", color="#9467bd", lw=1.0, ls="--", alpha=0.8)
            ax.set_title(
                f"Gerçek: {true_lbl}\nTahmin: {pred_lbl} (%{conf:.1f}) | Denek #{subj_id}",
                fontsize=9,
                color="#a00000",
                fontweight="bold",
            )
            ax.set_ylabel("Sensör Değeri")

        axes_flat[0].legend(fontsize=7.5, loc="upper right")
        for ax in axes_flat[3:]:
            ax.set_xlabel("Zaman (sn)")
        for ax in axes_flat[len(top_wrong) :]:
            ax.axis("off")

        pd.DataFrame(wrong_records).to_csv(
            results_dir / f"en_yuksek_guvenli_hatalar_{best_res.model_key}.csv",
            index=False,
            encoding="utf-8-sig",
        )
    else:
        for ax in axes_flat:
            ax.text(0.5, 0.5, "Hatalı örnek yok", ha="center", va="center")

    fig.suptitle(
        f"En Yüksek Güvenle Yanlış Sınıflandırılan Test Örnekleri ({best_res.display_name})",
        fontsize=12.5,
        y=1.01,
    )
    fig.tight_layout()
    path_wrong = out_dir / "12_hata_analizi_yanlis_ornekler.png"
    fig.savefig(path_wrong, bbox_inches="tight")
    plt.close(fig)

    print(
        f"[Hata Analizi] Toplam hatalı test örneği ({best_res.display_name}): "
        f"{len(wrong_idx)} / {len(y_true)} (%{100*len(wrong_idx)/len(y_true):.2f})"
    )
    if len(pair_df) > 0:
        top3 = ", ".join(
            f"{r['Cift']} ({r['Hata_Sayisi']})" for _, r in pair_df.head(3).iterrows()
        )
        print(f"[Hata Analizi] En sık karışan ilk 3 çift: {top3}")
    return path_subj, path_wrong


def plot_temporal_attention(
    attn_model: nn.Module,
    bundle: HARDatasetBundle,
    device: torch.device,
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """CNN-BiLSTM-Attention modelinin her aktivitede 2.56 sn'lik pencerenin hangi anlarına odaklandığını çizer."""
    _setup_style()
    attn_model.eval()
    attn_model = attn_model.to(device)
    t = np.arange(WINDOW_SIZE) / SAMPLING_RATE_HZ

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), sharex=True)
    axes_flat = axes.ravel()

    with torch.no_grad():
        for cls_idx, (en_name, tr_name) in enumerate(zip(ACTIVITY_NAMES, ACTIVITY_NAMES_TR)):
            # Doğru sınıflandırılan ilk test örneğini seç
            cand = np.where(bundle.y_test == cls_idx)[0]
            sample_idx = int(cand[0])
            x_scaled = torch.from_numpy(bundle.X_raw_test[sample_idx : sample_idx + 1]).to(device)
            logits, attn_w = attn_model(x_scaled, return_attention=True)
            pred_cls = int(logits.argmax(dim=1).item())
            conf = float(torch.softmax(logits, dim=1)[0, pred_cls].item()) * 100

            # 32 adımlık dikkat ağırlığını 128 zaman adımına doğrusal interpolasyonla ölçekle
            w_32 = attn_w.squeeze(0).cpu().numpy()
            w_128 = np.interp(np.linspace(0, len(w_32) - 1, WINDOW_SIZE), np.arange(len(w_32)), w_32)
            w_norm = (w_128 - w_128.min()) / (w_128.max() - w_128.min() + 1e-8)

            raw_sig = bundle.X_raw_test_unscaled[sample_idx]
            acc_mag = np.linalg.norm(raw_sig[:, 6:9], axis=-1)
            gyro_mag = np.linalg.norm(raw_sig[:, 3:6], axis=-1)

            ax = axes_flat[cls_idx]
            ymin = min(acc_mag.min(), gyro_mag.min()) - 0.15
            ymax = max(acc_mag.max(), gyro_mag.max()) + 0.15

            # Dikkat yoğunluğunu arka plan renk bandı olarak çiz
            ax.imshow(
                w_norm[np.newaxis, :],
                aspect="auto",
                extent=[t[0], t[-1], ymin, ymax],
                cmap="YlOrRd",
                alpha=0.45,
                origin="lower",
            )
            ax.plot(t, acc_mag, color="#1f3a93", lw=1.6, label="Toplam İvme Büyüklüğü (g)")
            ax.plot(t, gyro_mag, color="#006400", lw=1.3, ls="--", label="Jiroskop Büyüklüğü (rad/sn)")
            ax.set_ylim(ymin, ymax)
            ax.set_title(
                f"{en_name} ({tr_name})\nTahmin: {ACTIVITY_NAMES[pred_cls]} (%{conf:.1f})",
                fontsize=9.5,
                fontweight="bold",
            )
            if cls_idx % 3 == 0:
                ax.set_ylabel("Büyüklük")
            if cls_idx >= 3:
                ax.set_xlabel("Zaman (sn)")

    axes_flat[0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle(
        "CNN-BiLSTM-Attention Zamansal Dikkat (Temporal Attention) Haritası\n"
        "(Koyu kırmızı bölgeler modelin karar verirken daha fazla odaklandığı zaman aralıklarıdır)",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()

    out_path = out_dir / "13_temporal_attention_haritasi.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
