# -*- coding: utf-8 -*-
"""把录制数据内嵌成 demo_data.js，网页"演示模式"直接回放真实动作。"""
import json
import os

import pandas as pd

DATA_DIR = r"D:\data"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo_data.js")

SEGMENTS = [
    ("03.Walking_2.xlsx", "走路"),
    ("04.Running_2.xlsx", "跑步"),
    ("01.Forward_Fall_2.xlsx", "向前跌倒"),
    ("02.Backward_Fall_2.xlsx", "向后跌倒"),
]

segs = []
for fname, name in SEGMENTS:
    df = pd.read_excel(os.path.join(DATA_DIR, fname), sheet_name="MyRecord1", header=None)
    sig = df.iloc[:, [1, 2, 3, 4, 5, 6]].dropna().to_numpy("float64")
    segs.append({"name": name, "fs": 50, "data": [[round(float(v), 1) for v in row] for row in sig]})

body = json.dumps(segs, ensure_ascii=False, separators=(",", ":"))
with open(OUT, "w", encoding="utf-8") as fp:
    fp.write("// 由 tools/make_demo_data.py 生成：演示模式回放的真实录制片段\n")
    fp.write("window.__DEMO__ = ")
    fp.write(body)
    fp.write(";\n")
print(f"写入 {OUT}  {os.path.getsize(OUT)/1024:.0f} KB，片段：" +
      ", ".join(f"{s['name']}({len(s['data'])}点)" for s in segs))
