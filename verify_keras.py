# -*- coding: utf-8 -*-
"""用真正的 Keras 加载 action_cnn_lstm.keras，与网页 JS 引擎的输出逐样本比对。"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

import tensorflow as tf  # noqa: E402

model = tf.keras.models.load_model(os.path.join(r"D:\data", "action_cnn_lstm.keras"))
model.summary()

t = json.load(open(os.path.join(HERE, "test_windows.json"), encoding="utf-8"))
X = np.array(t["windows"], dtype="float32")
y = np.array(t["labels"])
mean = np.load(os.path.join(r"D:\data", "scaler_mean.npy")).astype("float32")
scale = np.load(os.path.join(r"D:\data", "scaler_scale.npy")).astype("float32")
Xs = ((X - mean) / scale).astype("float32")

keras_pred = model.predict(Xs, verbose=0)

js = json.load(open(os.path.join(HERE, "js_preds.json"), encoding="utf-8"))
js_pred = np.array(js, dtype="float32")

np_ref = np.array(t["preds"], dtype="float32")

print("\nKeras vs numpy 最大差:", np.abs(keras_pred - np_ref).max())
print("Keras vs JS    最大差:", np.abs(keras_pred - js_pred).max())
print("Keras argmax 与 JS argmax 一致:", (keras_pred.argmax(1) == js_pred.argmax(1)).all())
print("Keras 在 39 窗口上的准确率: %.1f%%" % ((keras_pred.argmax(1) == y).mean() * 100))
