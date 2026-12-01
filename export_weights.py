# -*- coding: utf-8 -*-
r"""
把 Keras 模型（.keras）+ 标准化参数导出成浏览器可直接 <script> 加载的 model_data.js。

不依赖 TensorFlow：直接读 .keras(zip) 内的 config.json 与 model.weights.h5。
网络结构要求（与 engine.js 对应）：
    Conv1D -> MaxPool -> Conv1D -> MaxPool -> [Dropout] -> LSTM -> LSTM -> [Dropout] -> Dense -> Dense

用法：
    python export_weights.py                                  # 用 D:\\data 下的旧模型
    python export_weights.py --model 新模型.keras --scaler scaler.npz --labels labels.json --out ..\model_data.js
"""
import argparse
import base64
import io
import json
import os
import zipfile

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def b64(a):
    a = np.ascontiguousarray(a, dtype="<f4")
    return base64.b64encode(a.tobytes()).decode("ascii")


def read_config(keras_path):
    z = zipfile.ZipFile(keras_path)
    cfg = json.loads(z.read("config.json").decode("utf-8"))
    names = [l["class_name"] for l in cfg["config"]["layers"]]
    win = feat = None
    nclass = None
    for l in cfg["config"]["layers"]:
        if l["class_name"] == "InputLayer":
            bs = l["config"].get("batch_shape") or l["config"].get("batch_input_shape")
            if bs:
                win, feat = bs[1], bs[2]
        if l["class_name"] == "Dense":
            nclass = l["config"]["units"]
    return win, feat, nclass, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(r"D:\data", "action_cnn_lstm.keras"))
    ap.add_argument("--mean", default=os.path.join(r"D:\data", "scaler_mean.npy"))
    ap.add_argument("--scale", default=os.path.join(r"D:\data", "scaler_scale.npy"))
    ap.add_argument("--scaler", default=None, help="改用 npz（含 mean/scale）")
    ap.add_argument("--labels", default=None, help="labels.json：[类名, ...]")
    ap.add_argument("--out", default=os.path.join(ROOT, "model_data.js"))
    a = ap.parse_args()

    win, feat, nclass, names = read_config(a.model)
    print(f"模型：{os.path.basename(a.model)}  输入 {win}×{feat}  类别 {nclass}")

    if a.scaler:
        z = np.load(a.scaler)
        mean, scale = z["mean"], z["scale"]
    else:
        mean = np.load(a.mean)
        scale = np.load(a.scale)

    if a.labels and os.path.exists(a.labels):
        classes = json.load(open(a.labels, encoding="utf-8"))
    else:
        classes = ["向前跌倒", "向后跌倒", "走路", "跑步"]
    if len(classes) != nclass:
        raise ValueError(f"labels 数量 {len(classes)} 与模型输出 {nclass} 不一致")

    f = h5py.File(io.BytesIO(zipfile.ZipFile(a.model).read("model.weights.h5")), "r")

    def get(layer, i=0):
        sub = "cell/vars" if "lstm" in layer else "vars"
        return np.array(f["layers"][layer][sub][str(i)])

    model = {
        "window": int(win), "features": int(feat), "classes": classes,
        "mean": mean.astype("<f4").tolist(), "scale": scale.astype("<f4").tolist(),
        "w": {},
        "meta": {"source": os.path.basename(a.model),
                 "note": "acc 单位 mg，gyro 单位 deg/s；输入先按 mean/scale 标准化"},
    }
    for key, (layer, idx) in {
        "c1_k": ("conv1d", 0), "c1_b": ("conv1d", 1),
        "c2_k": ("conv1d_1", 0), "c2_b": ("conv1d_1", 1),
        "l1_k": ("lstm", 0), "l1_u": ("lstm", 1), "l1_b": ("lstm", 2),
        "l2_k": ("lstm_1", 0), "l2_u": ("lstm_1", 1), "l2_b": ("lstm_1", 2),
        "d1_k": ("dense", 0), "d1_b": ("dense", 1),
        "d2_k": ("dense_1", 0), "d2_b": ("dense_1", 1),
    }.items():
        arr = get(layer, idx)
        model["w"][key] = {"b64": b64(arr), "shape": list(arr.shape)}

    body = json.dumps(model, ensure_ascii=False, separators=(",", ":"))
    with open(a.out, "w", encoding="utf-8") as fp:
        fp.write("// 由 export_weights.py 自动生成，请勿手工修改\n")
        fp.write("window.__MODEL__ = ")
        fp.write(body)
        fp.write(";\n")
    print(f"写入 {a.out}  {os.path.getsize(a.out)/1024:.0f} KB")


if __name__ == "__main__":
    main()
