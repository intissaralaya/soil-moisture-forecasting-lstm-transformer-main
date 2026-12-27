# -*- coding: utf-8 -*-
"""
Evaluation et graphiques du modèle hybride sauvegardé.
Exemple:
python evaluate_hybrid.py --checkpoint experiment_hybrid/models/best_hybrid_model.pt
"""
import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

from models_hybrid import (
    DEVICE, HybridLSTMTransformer, load_station_csv,
    transform_frame, make_sequences, inverse_target
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_path", default=None,
                        help="CSV à évaluer. Par défaut, le CSV du checkpoint.")
    parser.add_argument("--output_dir", default="evaluation_hybrid")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    ckpt = torch.load(
        args.checkpoint, map_location=DEVICE, weights_only=False
    )
    csv_path = args.data_path or ckpt["source_csv"]
    frame = load_station_csv(csv_path)

    # Pour reproduire le test du script d'entraînement : 20% finaux.
    split = int(len(frame) * 0.80)
    test_frame = frame.iloc[split:].copy()
    x_test_raw, y_test_raw = transform_frame(test_frame, ckpt["scalers"])

    lookback = int(ckpt["lookback"])
    horizon = int(ckpt["horizon"])
    x_test, y_test = make_sequences(
        x_test_raw, y_test_raw, lookback, horizon
    )
    if len(x_test) == 0:
        raise RuntimeError("Aucune séquence de test n'a été générée.")

    model = HybridLSTMTransformer(**ckpt["model_config"]).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        pred = model(x_test, horizon=horizon)

    y_true_blocks = inverse_target(y_test.cpu().numpy(), ckpt["scalers"])
    y_pred_blocks = inverse_target(pred.cpu().numpy(), ckpt["scalers"])

    # Comparaison bloc par bloc, sans chevauchement.
    true_series, pred_series = [], []
    starts = range(0, len(y_pred_blocks), horizon)
    for start in starts:
        true_series.extend(y_true_blocks[start].tolist())
        pred_series.extend(y_pred_blocks[start].tolist())

    true_series = np.asarray(true_series)
    pred_series = np.asarray(pred_series)
    rmse = float(np.sqrt(mean_squared_error(true_series, pred_series)))
    r2 = float(r2_score(true_series, pred_series))

    plt.figure(figsize=(14, 6))
    plt.plot(true_series, label="Humidité réelle", color="black", linewidth=1.5)
    plt.plot(pred_series, label="Prédiction hybride", alpha=0.85)
    plt.xlabel("Index temporel du test")
    plt.ylabel("Humidité du sol (%)")
    plt.title(
        f"Modèle hybride LSTM-Transformer | Horizon {horizon}h\n"
        f"RMSE = {rmse:.4f} | R² = {r2:.4f}"
    )
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plot_path = os.path.join(args.output_dir, "hybrid_predictions.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()

    metrics_path = os.path.join(args.output_dir, "metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"CSV: {csv_path}\n")
        f.write(f"Horizon: {horizon}\n")
        f.write(f"Lookback: {lookback}\n")
        f.write(f"RMSE: {rmse:.6f}\n")
        f.write(f"R2: {r2:.6f}\n")

    print(f"RMSE = {rmse:.4f}")
    print(f"R2 = {r2:.4f}")
    print(f"Graphique : {plot_path}")
    print(f"Métriques : {metrics_path}")

if __name__ == "__main__":
    main()
