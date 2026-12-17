"""Arsitektur deep learning. Keluaran: satu nilai terstandardisasi (target H+h)."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import keras
from keras import layers as L

DEFAULT = dict(units=64, layers=1, filters=64, kernel=3, dropout=0.2, lr=1e-3, batch=256, optimizer="adam",
               epochs=60, patience=8, window=30, residual=False)
DL = ["Simple RNN", "LSTM", "GRU", "Stacked LSTM", "Bidirectional LSTM", "CNN-LSTM", "CNN-GRU", "Transformer"]


@keras.saving.register_keras_serializable("hydrowatch")
class PositionEmbedding(L.Layer):
    def build(self, s): self.p = self.add_weight(name="p", shape=s[1:], initializer="random_normal")
    def call(self, x): return x + self.p


def build(arch, shape, p, last_index=None):
    """residual=True: jaringan memprediksi PERUBAHAN terhadap nilai terakhir (last_index = kolom q_z)."""
    inp = x = L.Input(shape); u, dr = p["units"], p["dropout"]
    if arch.startswith("CNN"):
        x = L.Conv1D(p["filters"], p["kernel"], padding="causal", activation="relu")(x); x = L.MaxPooling1D(2)(x)
    if arch == "Transformer":
        x = PositionEmbedding()(L.Dense(u)(x))
        for _ in range(max(2, p["layers"])):
            x = L.LayerNormalization()(x + L.MultiHeadAttention(4, u // 4, dropout=dr)(x, x))
            x = L.LayerNormalization()(x + L.Dropout(dr)(L.Dense(u)(L.Dense(2 * u, activation="relu")(x))))
        x = L.GlobalAveragePooling1D()(x)
    else:
        cell = {"Simple RNN": L.SimpleRNN, "GRU": L.GRU, "CNN-GRU": L.GRU}.get(arch, L.LSTM)
        n = max(2, p["layers"]) if arch == "Stacked LSTM" else p["layers"]
        for i in range(n):
            r = cell(u, return_sequences=i < n - 1)
            x = L.Bidirectional(r)(x) if arch == "Bidirectional LSTM" else r(x)
            if i < n - 1: x = L.Dropout(dr)(x)
    x = L.Dense(1, name="head")(L.Dropout(dr)(x))
    m = keras.Model(inp, x, name=arch.replace(" ", "_").replace("-", "_"))
    opt = {"adam": keras.optimizers.Adam, "rmsprop": keras.optimizers.RMSprop}[p["optimizer"]]
    m.compile(opt(p["lr"], clipnorm=1.0), loss="mse"); return m
