"""Proje 4: Sensör Verilerinden İnsan Aktivitesi Tanıma (UCI HAR) — Ana Çalıştırma Betiği.

Kullanım örnekleri:
    python main.py
    python main.py --epochs 50 --batch-size 64
    python main.py --models 1d_cnn cnn_bilstm_attn --no-augment
"""

from __future__ import annotations

import argparse
import platform
import sys

import torch

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_PATIENCE,
    DEFAULT_SEED,
    FIGURES_DIR,
    RESULTS_DIR,
    ensure_output_dirs,
)
from src.data_loader import load_har_data, print_dataset_report
from src.eda import run_full_eda
from src.evaluation import (
    EvaluationResult,
    evaluate_on_test,
    plot_confusion_matrices,
    plot_model_comparison_bars,
    plot_per_class_f1,
    plot_roc_curves,
    plot_temporal_attention,
    plot_training_curves,
    run_error_analysis,
    save_comparison_tables,
)
from src.models import MODEL_SPECS, build_model, count_trainable_parameters
from src.trainer import TrainingHistory, get_device, set_seed, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Derin Öğrenme Dönem Projesi - Proje 4 (UCI HAR) Tam Deney Hattı"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_SPECS.keys()),
        choices=list(MODEL_SPECS.keys()),
        help="Eğitilecek ve karşılaştırılacak model listesi",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Maksimum epoch sayısı")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Mini-batch boyutu")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="Başlangıç öğrenme oranı")
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE, help="Erken durdurma sabrı")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Rastgelelik tohumu")
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Ham zaman serisi veri artırmasını devre dışı bırakır (ablation deneyi için)",
    )
    parser.add_argument("--skip-eda", action="store_true", help="EDA grafik üretimini atlar")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    set_seed(args.seed)
    device = get_device()

    print("=" * 72)
    print("DERİN ÖĞRENME DÖNEM PROJESİ - PROJE 4: İNSAN AKTİVİTESİ TANIMA (UCI HAR)")
    print("=" * 72)
    print(f"Python  : {sys.version.split()[0]} | OS: {platform.system()} {platform.release()}")
    print(f"PyTorch : {torch.__version__} | Cihaz: {device}", end="")
    if device.type == "cuda":
        print(f" ({torch.cuda.get_device_name(0)})")
    else:
        print(" (CPU)")
    print(f"Modeller: {args.models} | Veri Artırma: {not args.no_augment}")
    print("=" * 72)

    # 1. Veri yükleme, denek bazlı bölme ve sızıntısız ön işleme
    bundle = load_har_data()
    print_dataset_report(bundle)

    # 2. Keşifsel Veri Analizi (EDA)
    if not args.skip_eda:
        run_full_eda(bundle)

    # 3. Modellerin eğitilmesi (YALNIZCA Train + Validation)
    trained_models: dict[str, torch.nn.Module] = {}
    histories: dict[str, TrainingHistory] = {}

    for model_key in args.models:
        spec = MODEL_SPECS[model_key]
        print(f"\n{'-' * 72}")
        print(f"MODEL EĞİTİMİ BAŞLIYOR: {spec['display_name']} ({spec['description']})")
        print(f"{'-' * 72}")

        model = build_model(model_key)
        print(f"Eğitilebilir parametre sayısı: {count_trainable_parameters(model):,}")

        if spec["input_type"] == "raw":
            X_tr, X_va = bundle.X_raw_train, bundle.X_raw_val
            use_aug = not args.no_augment
        else:
            X_tr, X_va = bundle.X_feat_train, bundle.X_feat_val
            use_aug = False

        model, hist = train_model(
            model=model,
            model_key=model_key,
            X_train=X_tr,
            y_train=bundle.y_train,
            X_val=X_va,
            y_val=bundle.y_val,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            use_augmentation=use_aug,
            seed=args.seed,
        )
        trained_models[model_key] = model
        histories[model_key] = hist

    # 4. Nihai değerlendirme (Dokunulmamış Test Kümesi - 2947 örnek, 9 denek)
    print(f"\n{'=' * 72}")
    print("NİHAİ TEST KÜMESİ DEĞERLENDİRMESİ (9 GÖRÜLMEMİŞ DENEK, 2947 ÖRNEK)")
    print(f"{'=' * 72}")

    results: dict[str, EvaluationResult] = {}
    for model_key, model in trained_models.items():
        X_te = bundle.X_raw_test if MODEL_SPECS[model_key]["input_type"] == "raw" else bundle.X_feat_test
        res = evaluate_on_test(
            model=model,
            model_key=model_key,
            X_test=X_te,
            y_test=bundle.y_test,
            history=histories[model_key],
            device=device,
        )
        results[model_key] = res

    comp_df = save_comparison_tables(results)
    print("\n" + comp_df.to_string(index=False))

    # 5. Karşılaştırma ve değerlendirme grafikleri
    plot_training_curves(histories)
    plot_confusion_matrices(results)
    plot_model_comparison_bars(results)
    plot_per_class_f1(results)

    # En iyi ham zaman serisi modelini (veya genel en iyi modeli) hata analizi için seç
    raw_results = {k: v for k, v in results.items() if MODEL_SPECS[k]["input_type"] == "raw"}
    pool = raw_results if raw_results else results
    best_key = max(pool, key=lambda k: pool[k].macro_f1)
    best_res = results[best_key]

    print(f"\n[Hata Analizi] Seçilen en iyi zaman serisi modeli: {best_res.display_name}")
    print(best_res.per_class_df.to_string(index=False))

    plot_roc_curves(best_res)
    run_error_analysis(best_res, bundle)

    # 6. Zamansal Dikkat (Temporal Attention) görselleştirmesi
    if "cnn_bilstm_attn" in trained_models:
        plot_temporal_attention(trained_models["cnn_bilstm_attn"], bundle, device)

    print(f"\n{'=' * 72}")
    print("TÜM DENEYLER VE GRAFİKLER TAMAMLANDI!")
    print(f"  Grafikler : {FIGURES_DIR}")
    print(f"  Tablolar  : {RESULTS_DIR}")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()
