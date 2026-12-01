# -*- coding: utf-8 -*-
"""导出评估用的窗口与 numpy 参考预测，供 Node 端校验 JS 引擎。"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_model import load_all, load_weights, forward, KERAS, DATA_DIR  # noqa: E402

w = load_weights(KERAS)
mean = np.load(os.path.join(DATA_DIR, "scaler_mean.npy")).astype(np.float32)
scale = np.load(os.path.join(DATA_DIR, "scaler_scale.npy")).astype(np.float32)
X, y, stat = load_all()
Xs = ((X - mean) / scale).astype(np.float32)
preds = np.stack([forward(w, Xs[i]) for i in range(len(Xs))])

out = {
    "windows": X.tolist(),
    "labels": y.tolist(),
    "preds": preds.tolist(),
}
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_windows.json")
with open(p, "w", encoding="utf-8") as f:
    json.dump(out, f)
print("ok", p, os.path.getsize(p) // 1024, "KB")
