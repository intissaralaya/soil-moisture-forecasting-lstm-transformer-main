# -*- coding: utf-8 -*-
"""
Architecture de contribution : LSTM Encoder + Transformer Encoder
en parallèle, fusion, puis un unique LSTM Decoder.
Les 4 entrées sont : precipitation, temperature, humidite ambiante,
humidite du sol passee. La cible future est l'humidite du sol.
"""
import math
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FEATURES = [
    "precipitacion",
    "temperatura",
    "humedad_ambiente",
    "soil_moisture",
]
TARGET = "soil_moisture"


class HybridLSTMTransformer(nn.Module):
    """
    X: (batch, lookback, 4)
    sortie: (batch, horizon)

    Deux encodeurs traitent la même séquence projetée :
      - LSTM Encoder
      - Transformer Encoder
    Leurs sorties sont concaténées puis projetées.
    Le contexte fusionné initialise un seul LSTM Decoder.
    Le décodeur prédit de manière autoregressive.
    """
    def __init__(
        self,
        input_size=4,
        d_model=128,
        nhead=4,
        num_transformer_layers=2,
        dim_feedforward=256,
        decoder_hidden=128,
        dropout=0.2,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model doit être divisible par nhead.")

        self.input_projection = nn.Linear(input_size, d_model)
        self.position_dropout = nn.Dropout(dropout)

        # Encodeur recurrent
        self.lstm_encoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=1,
            batch_first=True,
        )

        # Encodeur Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_transformer_layers,
        )

        # Fusion : concaténation de deux vecteurs de dimension d_model
        self.fusion = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )

        # Le contexte fusionné initialise l'unique décodeur LSTM
        self.init_hidden = nn.Linear(d_model, decoder_hidden)
        self.init_cell = nn.Linear(d_model, decoder_hidden)

        # Le décodeur reçoit la dernière humidité connue / prédite
        self.lstm_decoder = nn.LSTM(
            input_size=1,
            hidden_size=decoder_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.output_layer = nn.Linear(decoder_hidden, 1)
        self.dropout = nn.Dropout(dropout)

        self.d_model = d_model
        self.decoder_hidden = decoder_hidden

    def encode(self, x):
        # x : (B, T, 4)
        embedded = self.input_projection(x)  # (B, T, d_model)

        # Encodage positionnel sinusoïdal ajouté à l'embedding
        seq_len = embedded.size(1)
        position = torch.arange(
            seq_len, device=x.device, dtype=embedded.dtype
        ).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(
                0, self.d_model, 2, device=x.device, dtype=embedded.dtype
            ) * (-math.log(10000.0) / self.d_model)
        )
        pe = torch.zeros(
            seq_len, self.d_model, device=x.device, dtype=embedded.dtype
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        embedded = self.position_dropout(embedded + pe.unsqueeze(0))

        lstm_features, _ = self.lstm_encoder(embedded)
        transformer_features = self.transformer_encoder(embedded)

        # Fusion temporelle : (B, T, 2*d_model) -> (B, T, d_model)
        combined = torch.cat(
            [lstm_features, transformer_features], dim=-1
        )
        fused_sequence = self.fusion(combined)

        # Dernier état temporel comme vecteur de contexte
        context = fused_sequence[:, -1, :]  # (B, d_model)
        return context

    def forward(
        self,
        x,
        horizon=1,
        targets=None,
        teacher_forcing_ratio=0.0,
    ):
        """
        teacher_forcing_ratio:
          0.0 pendant validation/test (autoregressif pur).
          Une valeur entre 0 et 1 peut être utilisée pendant l'entraînement.
        targets : (B, horizon), valeurs normalisées de la cible.
        """
        context = self.encode(x)

        h = torch.tanh(self.init_hidden(context)).unsqueeze(0)
        c = torch.tanh(self.init_cell(context)).unsqueeze(0)

        # Dernière valeur observée de soil_moisture.
        # FEATURES[3] correspond à l'indice 3.
        decoder_input = x[:, -1, 3].view(-1, 1, 1)

        predictions = []
        for step in range(horizon):
            decoder_output, (h, c) = self.lstm_decoder(
                decoder_input, (h, c)
            )
            pred = self.output_layer(self.dropout(decoder_output[:, -1, :]))
            predictions.append(pred)

            use_teacher = (
                self.training
                and targets is not None
                and step < targets.size(1)
                and teacher_forcing_ratio > 0
            )
            if use_teacher and torch.rand(1).item() < teacher_forcing_ratio:
                next_value = targets[:, step].view(-1, 1, 1)
            else:
                next_value = pred.unsqueeze(1)

            decoder_input = next_value

        return torch.cat(predictions, dim=1)


def load_station_csv(csv_path):
    """
    Lit une station et convertit soil_moisture en pourcentage,
    comme dans le prétraitement du dépôt initial.
    Les valeurs sentinelles <= -998 sont considérées invalides.
    """
    data = pd.read_csv(csv_path)

    required = FEATURES
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Colonnes absentes dans {csv_path}: {missing}")

    data = data[FEATURES].copy()
    for col in FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data.loc[data[col] <= -998, col] = np.nan

    # Même principe que le code de départ : si beaucoup de NaN,
    # on conserve la partie précédant la première ligne incomplète.
    if data.isnull().sum().sum() > 20:
        invalid_rows = data.isnull().any(axis=1)
        if invalid_rows.any():
            first_invalid = np.flatnonzero(invalid_rows.to_numpy())[0]
            data = data.iloc[:first_invalid]

    data = data.dropna().reset_index(drop=True)
    if len(data) < 20:
        raise ValueError("Pas assez de lignes valides pour créer des séquences.")

    # Dans le dépôt initial, soil_moisture est multipliée par 100.
    data[TARGET] = data[TARGET].astype(float) * 100.0
    return data


def fit_scalers(train_frame):
    """Min-max par variable, ajusté uniquement sur la partie train."""
    x_min = train_frame[FEATURES].min().to_numpy(dtype=np.float64)
    x_max = train_frame[FEATURES].max().to_numpy(dtype=np.float64)
    y_min = float(train_frame[TARGET].min())
    y_max = float(train_frame[TARGET].max())

    x_range = np.where((x_max - x_min) == 0, 1.0, x_max - x_min)
    y_range = y_max - y_min if y_max != y_min else 1.0
    return {
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "x_range": x_range,
        "y_range": y_range,
    }


def transform_frame(frame, scalers):
    """Normalise les 4 entrées et la cible séparément dans [-1, 1]."""
    x = frame[FEATURES].to_numpy(dtype=np.float32)
    x_min = np.asarray(scalers["x_min"], dtype=np.float32)
    x_range = np.asarray(scalers["x_range"], dtype=np.float32)
    x_norm = 2.0 * (x - x_min) / x_range - 1.0

    y = frame[TARGET].to_numpy(dtype=np.float32)
    y_norm = (
        2.0 * (y - float(scalers["y_min"])) / float(scalers["y_range"])
        - 1.0
    )
    return x_norm.astype(np.float32), y_norm.astype(np.float32)


def make_sequences(x, y, lookback, horizon, device=DEVICE):
    xs, ys = [], []
    for i in range(len(x) - lookback - horizon + 1):
        x_window = x[i:i + lookback]
        y_window = y[i + lookback:i + lookback + horizon]
        if np.isfinite(x_window).all() and np.isfinite(y_window).all():
            xs.append(x_window)
            ys.append(y_window)

    if not xs:
        return (
            torch.empty((0, lookback, len(FEATURES)), device=device),
            torch.empty((0, horizon), device=device),
        )

    return (
        torch.tensor(np.asarray(xs), dtype=torch.float32, device=device),
        torch.tensor(np.asarray(ys), dtype=torch.float32, device=device),
    )


def inverse_target(values, scalers):
    """Retour de [-1,1] vers l'échelle physique en pourcentage."""
    return (
        (values + 1.0) / 2.0 * float(scalers["y_range"])
        + float(scalers["y_min"])
    )
