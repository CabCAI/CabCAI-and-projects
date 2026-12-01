# -*- coding: utf-8 -*-
"""
不依赖 TensorFlow，直接从 action_cnn_lstm.keras 读取权重，用 numpy 复现前向计算，
用来客观评估已训练模型的效果（也作为 JS 端实现的参考实现）。
"""
import io
import json
import os
import zipfile

import h5py
import numpy as np
import pandas as pd

DATA_DIR = r"D:\data"
KERAS = os.path.join(DATA_DIR, "action_cnn_lstm.keras")
FILES_TO_LABEL = [
    ("01.Forward_Fall_2.xlsx", "向前跌倒", 0),
    ("02.Backward_Fall_2.xlsx", "向后跌倒", 1),
    ("03.Walking_2.xlsx", "走路", 2),
    ("04.Running_2.xlsx", "跑步", 3),
]
NAMES = ["向前跌倒", "向后跌倒", "走路", "跑步"]
FEATURE_IDX = [1, 2, 3, 4, 5, 6]
WINDOW, STEP = 64, 64


# ---------------- 权重 ----------------
def load_weights(path):
    z = zipfile.ZipFile(path)
    f = h5py.File(io.BytesIO(z.read("model.weights.h5")), "r")
    w = {}
    for name in ["conv1d", "conv1d_1", "lstm", "lstm_1", "dense", "dense_1"]:
        g = f["layers"][name]
        sub = "cell/vars" if "lstm" in name else "vars"
        arrs = [np.array(g[sub][str(i)]) for i in range(len(g[sub]))]
        w[name] = arrs
    return w


# ---------------- 层 ----------------
def conv1d(x, kernel, bias):
    """x: (T, C) -> (T-K+1, F)，padding=valid, stride=1。"""
    T, C = x.shape
    K, C2, F = kernel.shape
    assert C == C2
    n = T - K + 1
    out = np.zeros((n, F), dtype=np.float32)
    for t in range(n):
        out[t] = x[t:t + K].reshape(-1) @ kernel.reshape(K * C, F)
    return out + bias


def maxpool(x, size=2):
    n = x.shape[0] // size
    return x[: n * size].reshape(n, size, -1).max(axis=1)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def lstm(x, kernel, recurrent, bias, return_seq=False):
    """Keras 顺序: kernel 输出 [i, f, c, o] 四组 gate；activation=relu, recurrent_activation=sigmoid。"""
    T, _ = x.shape
    U = x.shape[1]
    units = kernel.shape[1] // 4
    h = np.zeros(units, dtype=np.float32)
    c = np.zeros(units, dtype=np.float32)
    hs = []
    for t in range(T):
        z = x[t] @ kernel + h @ recurrent + bias
        i = sigmoid(z[:units])
        f = sigmoid(z[units:2 * units])
        g = np.maximum(z[2 * units:3 * units], 0.0)      # relu(candidate)
        o = sigmoid(z[3 * units:4 * units])
        c = f * c + i * g
        h = np.maximum(c, 0.0) * o                        # relu(c) * o
        hs.append(h)
    return np.stack(hs) if return_seq else h


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def forward(w, win):
    """win: (64, 6) 已标准化 -> 4 类概率。"""
    x = conv1d(win, w["conv1d"][0], w["conv1d"][1])
    x = np.maximum(x, 0)
    x = maxpool(x)
    x = conv1d(x, w["conv1d_1"][0], w["conv1d_1"][1])
    x = np.maximum(x, 0)
    x = maxpool(x)
    x = lstm(x, *w["lstm"], return_seq=True)
    x = lstm(x, *w["lstm_1"], return_seq=False)
    x = np.maximum(x @ w["dense"][0] + w["dense"][1], 0)
    return softmax(x @ w["dense_1"][0] + w["dense_1"][1])


# ---------------- 数据 ----------------
def load_all():
    X, y, stat = [], [], []
    for fname, cname, label in FILES_TO_LABEL:
        df = pd.read_excel(os.path.join(DATA_DIR, fname), sheet_name="MyRecord1", header=None)
        sig = df.iloc[:, FEATURE_IDX].dropna().to_numpy("float64")
        wins = np.stack([sig[i:i + WINDOW] for i in range(0, len(sig) - WINDOW + 1, STEP)])
        X.append(wins)
        y.append(np.full(len(wins), label))
        stat.append((cname, len(sig), len(wins)))
    return np.concatenate(X), np.concatenate(y), stat


def main():
    w = load_weights(KERAS)
    mean = np.load(os.path.join(DATA_DIR, "scaler_mean.npy")).astype(np.float32)
    scale = np.load(os.path.join(DATA_DIR, "scaler_scale.npy")).astype(np.float32)
    print("scaler mean :", np.round(mean, 2))
    print("scaler scale:", np.round(scale, 2))

    X, y, stat = load_all()
    print("\n窗口统计：")
    for cname, npts, nwin in stat:
        print(f"  {cname:<6s} {npts:4d} 点 -> {nwin:3d} 窗口")
    print("  合计:", X.shape)

    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.3, random_state=42, stratify=y)
    va, te = train_test_split(tmp, test_size=0.5, random_state=42, stratify=y[tmp])

    Xs = ((X - mean) / scale).astype(np.float32)
    preds = np.stack([forward(w, Xs[i]) for i in range(len(Xs))])
    pl = preds.argmax(1)

    for tag, sel in [("train", tr), ("val", va), ("test", te), ("all", idx)]:
        acc = (pl[sel] == y[sel]).mean()
        print(f"{tag:<5s} n={len(sel):3d}  acc={acc*100:5.1f}%")

    print("\n混淆矩阵 (行=真, 列=预测):")
    cm = np.zeros((4, 4), int)
    for t, p in zip(y, pl):
        cm[t, p] += 1
    print("        " + "".join(f"{n:>8s}" for n in NAMES))
    for i, n in enumerate(NAMES):
        print(f"  {n:<6s}" + "".join(f"{v:8d}" for v in cm[i]))

    print("\n逐窗口置信度（测试集）：")
    for i in te:
        p = preds[i]
        flag = "OK " if p.argmax() == y[i] else "ERR"
        print(f"  {flag} 真值={NAMES[y[i]]:<5s} 预测={NAMES[p.argmax()]:<5s} "
              f"p={p.max():.3f}  概率={np.round(p, 3)}")

    # 静止站立探针：只有重力（mg），无角速度
    print("\n[探针] 静止站立窗口（acc=1000mg 垂直, gyro=0）:")
    for gdir, dd in [("传感器Z轴向下", [0, 0, 1000]), ("传感器Y轴向下", [0, 1000, 0])]:
        win = np.tile(np.array(dd + [0, 0, 0], dtype=np.float64), (WINDOW, 1))
        win = np.random.default_rng(0).normal(0, 3, win.shape).astype(np.float64) + win
        p = forward(w, ((win - mean) / scale).astype(np.float32))
        print(f"  {gdir}: 预测={NAMES[p.argmax()]} p={p.max():.3f} {np.round(p,3)}")

    np.save(os.path.join(os.path.dirname(__file__), "probe_preds.npy"), preds)


if __name__ == "__main__":
    main()
