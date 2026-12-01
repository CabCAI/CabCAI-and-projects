# -*- coding: utf-8 -*-
"""回归测试：v2 模型 -> 导出网页权重 -> JS 引擎输出必须与 Keras 一致"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = r"D:\data\v2_test"
OUT_JS = os.path.join(MODEL, "model_data.js")

py = sys.executable
subprocess.check_call([py, os.path.join(HERE, "export_weights.py"),
                       "--model", os.path.join(MODEL, "model.keras"),
                       "--scaler", os.path.join(MODEL, "scaler.npz"),
                       "--labels", os.path.join(MODEL, "labels.json"),
                       "--out", OUT_JS])

import tensorflow as tf  # noqa: E402

m = tf.keras.models.load_model(os.path.join(MODEL, "model.keras"))
z = np.load(os.path.join(MODEL, "scaler.npz"))
t = json.load(open(os.path.join(HERE, "test_windows.json"), encoding="utf-8"))
X = np.array(t["windows"], dtype="float32")
Xs = ((X - z["mean"]) / z["scale"]).astype("float32")
p = m.predict(Xs, verbose=0)
json.dump(p.tolist(), open(os.path.join(HERE, "v2_keras_preds.json"), "w"))
print("v2 模型在 39 窗口上的预测分布：", np.bincount(p.argmax(1), minlength=4))
print("与原始标签一致率：%.1f%%" % ((p.argmax(1) == np.array(t["labels"])).mean() * 100))
