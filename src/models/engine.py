"""Mesin inferensi NumPy: menjalankan bobot hasil latihan tanpa TensorFlow (dipakai pembaruan harian & API).
Versi JavaScript yang setara ada di frontend/js/model.js; kesamaan keduanya diuji di tests/."""
import numpy as np

sig = lambda x: 1 / (1 + np.exp(-x))
def _rnn(x, w, seq):
    k, r, b = w; h = np.zeros((len(x), b.size)); H = []
    for t in range(x.shape[1]): h = np.tanh(x[:, t] @ k + h @ r + b); H.append(h)
    return np.stack(H, 1) if seq else h
def _lstm(x, w, seq):
    k, r, b = w; u = r.shape[0]; h = c = np.zeros((len(x), u)); H = []
    for t in range(x.shape[1]):
        i, f, g, o = np.split(x[:, t] @ k + h @ r + b, 4, 1); c = sig(f) * c + sig(i) * np.tanh(g); h = sig(o) * np.tanh(c); H.append(h)
    return np.stack(H, 1) if seq else h
def _gru(x, w, seq):          # reset_after=True (bawaan Keras)
    k, r, b = w; u = r.shape[0]; h = np.zeros((len(x), u)); H = []
    for t in range(x.shape[1]):
        a, d = x[:, t] @ k + b[0], h @ r + b[1]; z, q = sig(a[:, :u] + d[:, :u]), sig(a[:, u:2*u] + d[:, u:2*u])
        n = np.tanh(a[:, 2*u:] + q * d[:, 2*u:]); h = z * h + (1 - z) * n; H.append(h)
    return np.stack(H, 1) if seq else h
CELL = dict(SimpleRNN=_rnn, LSTM=_lstm, GRU=_gru)


def forward(layers, x):
    x = np.asarray(x, "float64")
    for l in layers:
        w = [np.asarray(a, "float64") for a in l["w"]]; t = l["type"]
        if t == "Dense": x = x @ w[0] + w[1]
        elif t == "Conv1D":
            K = w[0].shape[0]; p = np.pad(x, ((0, 0), (K - 1, 0), (0, 0)))
            x = np.maximum(sum(p[:, j:j + x.shape[1]] @ w[0][j] for j in range(K)) + w[1], 0)
        elif t == "MaxPool": n = x.shape[1] // 2; x = np.maximum(x[:, 0:2*n:2], x[:, 1:2*n:2])
        elif t.startswith("Bi"):
            f, s = CELL[t[2:]], l["seq"]; a, b = f(x, w[:3], s), f(x[:, ::-1], w[3:], s)
            x = np.concatenate([a, b[:, ::-1] if s else b], -1)
        else: x = CELL[t](x, w, l["seq"])
    return x[:, 0]


def export(m):
    """Model Keras -> daftar lapisan JSON."""
    out = []
    for l in m.layers:
        n = type(l).__name__; w = [np.round(np.asarray(a, "float64"), 6).tolist() for a in l.get_weights()]
        if n in ("InputLayer", "Dropout"): continue
        if n == "Bidirectional": out.append(dict(type="Bi" + type(l.forward_layer).__name__, seq=l.forward_layer.return_sequences, w=w))
        elif n in CELL: out.append(dict(type=n, seq=l.return_sequences, w=w))
        elif n == "MaxPooling1D": out.append(dict(type="MaxPool", w=[]))
        elif n in ("Dense", "Conv1D"): out.append(dict(type=n, w=w))
        else: raise ValueError(f"{n} belum didukung mesin web")
    return out


def predict_bundle(b, X, last):
    """X: jendela fitur yang sudah distandardisasi -> z prediksi."""
    z = forward(b["layers"], X[:, -b["window"]:]); return z + last if b["residual"] else z
