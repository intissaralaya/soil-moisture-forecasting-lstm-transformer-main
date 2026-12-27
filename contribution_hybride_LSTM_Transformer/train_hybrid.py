# -*- coding: utf-8 -*-
"""
Entraînement du modèle hybride avec Optuna.
Le test n'est PAS utilisé pour choisir les hyperparamètres.
Exemple:
python train_hybrid.py --interval device_xxx --horizon 8 --hours 2
"""
import os
import copy
import argparse
import json
import random
import numpy as np
import torch
import torch.nn as nn
import optuna
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_squared_error, r2_score

from models_hybrid import (
    DEVICE, FEATURES, HybridLSTMTransformer,
    load_station_csv, fit_scalers, transform_frame,
    make_sequences, inverse_target
)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return rmse, r2

def train_one_model(model, train_loader, x_val, y_val, params, max_epochs):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )
    loss_fn = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_state = None
    best_val = float("inf")
    patience_count = 0
    patience = params["patience"]

    for epoch in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(
                xb,
                horizon=yb.shape[1],
                targets=yb,
                teacher_forcing_ratio=params["teacher_forcing"],
            )
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), params["clip"]
            )
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(x_val, horizon=y_val.shape[1])
            val_loss = loss_fn(val_pred, y_val).item()

        scheduler.step(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="data/intervals")
    parser.add_argument("--interval", required=True,
                        help="Nom du CSV sans extension, ou chemin CSV")
    parser.add_argument("--horizon", type=int, default=8,
                        choices=[1, 8, 24])
    parser.add_argument("--hours", type=float, default=2.0,
                        help="Durée maximale Optuna en heures")
    parser.add_argument("--output_dir", default="experiment_hybrid")
    parser.add_argument("--trials", type=int, default=None,
                        help="Nombre maximal de trials (optionnel)")
    args = parser.parse_args()

    set_seed(42)
    os.makedirs(args.output_dir, exist_ok=True)
    model_dir = os.path.join(args.output_dir, "models")
    metrics_dir = os.path.join(args.output_dir, "metrics")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    csv_path = args.interval
    if not csv_path.lower().endswith(".csv"):
        csv_path = os.path.join(args.data_path, args.interval + ".csv")

    frame = load_station_csv(csv_path)
    n = len(frame)
    i_train = int(n * 0.60)
    i_val = int(n * 0.80)
    if i_train < 20 or i_val <= i_train or n <= i_val:
        raise ValueError("Découpage train/validation/test insuffisant.")

    train_frame = frame.iloc[:i_train].copy()
    val_frame = frame.iloc[i_train:i_val].copy()
    test_frame = frame.iloc[i_val:].copy()

    # Les scalers sont ajustés sur train uniquement
    scalers = fit_scalers(train_frame)
    x_train_raw, y_train_raw = transform_frame(train_frame, scalers)
    x_val_raw, y_val_raw = transform_frame(val_frame, scalers)
    x_test_raw, y_test_raw = transform_frame(test_frame, scalers)

    def objective(trial):
        lookback = trial.suggest_int("lookback", 12, 48)
        batch_size = trial.suggest_categorical("batch_size", [16, 32])
        params = {
            "lr": trial.suggest_float("lr", 1e-5, 3e-3, log=True),
            "weight_decay": trial.suggest_float(
                "weight_decay", 1e-7, 1e-4, log=True
            ),
            "dropout": trial.suggest_float("dropout", 0.05, 0.35),
            "patience": trial.suggest_int("patience", 10, 30),
            "clip": trial.suggest_float("clip", 0.5, 5.0),
            "teacher_forcing": trial.suggest_float(
                "teacher_forcing", 0.0, 0.5
            ),
            "nhead": trial.suggest_categorical("nhead", [4, 8]),
            "layers": trial.suggest_int("layers", 1, 3),
        }

        xtr, ytr = make_sequences(
            x_train_raw, y_train_raw, lookback, args.horizon
        )
        xva, yva = make_sequences(
            x_val_raw, y_val_raw, lookback, args.horizon
        )
        if len(xtr) == 0 or len(xva) == 0:
            raise optuna.exceptions.TrialPruned()

        loader = DataLoader(
            TensorDataset(xtr, ytr),
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
        )
        model = HybridLSTMTransformer(
            input_size=4,
            d_model=128,
            nhead=params["nhead"],
            num_transformer_layers=params["layers"],
            dim_feedforward=256,
            decoder_hidden=128,
            dropout=params["dropout"],
        ).to(DEVICE)

        model, val_loss = train_one_model(
            model, loader, xva, yva, params, max_epochs=120
        )
        trial.set_user_attr("lookback", lookback)
        trial.set_user_attr("batch_size", batch_size)
        return val_loss

    study = optuna.create_study(
        direction="minimize",
        study_name=f"hybrid_h{args.horizon}",
    )
    study.optimize(
        objective,
        timeout=max(1, int(args.hours * 3600)),
        n_trials=args.trials,
    )

    if len(study.trials) == 0 or study.best_trial is None:
        raise RuntimeError("Optuna terminé  essai valide.")

    best = study.best_trial
    best_params = dict(best.params)
    lookback = int(best.user_attrs["lookback"])
    batch_size = int(best.user_attrs["batch_size"])

    # Réentraînement final sur train + validation.
    trainval_frame = frame.iloc[:i_val].copy()
    final_scalers = fit_scalers(trainval_frame)
    x_trainval_raw, y_trainval_raw = transform_frame(
        trainval_frame, final_scalers
    )
    x_test_raw, y_test_raw = transform_frame(test_frame, final_scalers)

    xtr, ytr = make_sequences(
        x_trainval_raw, y_trainval_raw, lookback, args.horizon
    )
    xte, yte = make_sequences(
        x_test_raw, y_test_raw, lookback, args.horizon
    )
    if len(xtr) == 0 or len(xte) == 0:
        raise RuntimeError("Séquences train/test insuffisantes.")

    loader = DataLoader(
        TensorDataset(xtr, ytr),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    train_params = {
        "lr": best_params["lr"],
        "weight_decay": best_params["weight_decay"],
        "dropout": best_params["dropout"],
        "patience": best_params["patience"],
        "clip": best_params["clip"],
        "teacher_forcing": best_params["teacher_forcing"],
        "nhead": best_params["nhead"],
        "layers": best_params["layers"],
    }
    final_model = HybridLSTMTransformer(
        input_size=4,
        d_model=128,
        nhead=train_params["nhead"],
        num_transformer_layers=train_params["layers"],
        dim_feedforward=256,
        decoder_hidden=128,
        dropout=train_params["dropout"],
    ).to(DEVICE)

    # Utilise une partie de trainval comme validation d'arrêt anticipé.
    # Le test final reste totalement à l'écart.
    split_tv = int(len(xtr) * 0.90)
    if split_tv < 1 or split_tv >= len(xtr):
        raise RuntimeError("Impossible de créer la validation interne finale.")
    final_loader = DataLoader(
        TensorDataset(xtr[:split_tv], ytr[:split_tv]),
        batch_size=batch_size,
        shuffle=True,
    )
    final_model, _ = train_one_model(
        final_model,
        final_loader,
        xtr[split_tv:],
        ytr[split_tv:],
        train_params,
        max_epochs=160,
    )

    final_model.eval()
    with torch.no_grad():
        pred_test = final_model(xte, horizon=args.horizon)

    y_true = inverse_target(yte.cpu().numpy(), final_scalers).reshape(-1)
    y_pred = inverse_target(pred_test.cpu().numpy(), final_scalers).reshape(-1)
    rmse, r2 = metrics(y_true, y_pred)

    checkpoint = {
        "model_state_dict": final_model.state_dict(),
        "model_config": {
            "input_size": 4,
            "d_model": 128,
            "nhead": train_params["nhead"],
            "num_transformer_layers": train_params["layers"],
            "dim_feedforward": 256,
            "decoder_hidden": 128,
            "dropout": train_params["dropout"],
        },
        "params": best_params,
        "lookback": lookback,
        "horizon": args.horizon,
        "features": FEATURES,
        "scalers": final_scalers,
        "metrics": {"rmse": rmse, "r2": r2},
        "source_csv": csv_path,
    }
    ckpt_path = os.path.join(model_dir, "best_hybrid_model.pt")
    torch.save(checkpoint, ckpt_path)

    report = {
        "horizon": args.horizon,
        "lookback": lookback,
        "best_validation_loss_normalized": float(best.value),
        "test_RMSE": rmse,
        "test_R2": r2,
        "best_params": best_params,
        "device": str(DEVICE),
        "checkpoint": ckpt_path,
    }
    with open(os.path.join(metrics_dir, "test_metrics.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    print("\n===== RESULTATS DU MODELE HYBRIDE =====")
    print(f"Horizon : {args.horizon}")
    print(f"Lookback : {lookback}")
    print(f"RMSE test : {rmse:.4f}")
    print(f"R2 test : {r2:.4f}")
    print(f"Checkpoint : {ckpt_path}")

if __name__ == "__main__":
    main()
