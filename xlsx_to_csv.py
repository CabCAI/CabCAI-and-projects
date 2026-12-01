# -*- coding: utf-8 -*-
"""把 4 个 xlsx 转成网页回放用的 CSV（无表头，6 列：Ax Ay Az Gx Gy Gz，单位 mg / deg/s）。"""
import os

import pandas as pd

DATA_DIR = r"D:\data"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "replay")
FILES = [
    ("01.Forward_Fall_2.xlsx", "01_向前跌倒.csv"),
    ("02.Backward_Fall_2.xlsx", "02_向后跌倒.csv"),
    ("03.Walking_2.xlsx", "03_走路.csv"),
    ("04.Running_2.xlsx", "04_跑步.csv"),
]

os.makedirs(OUT_DIR, exist_ok=True)
for src, dst in FILES:
    df = pd.read_excel(os.path.join(DATA_DIR, src), sheet_name="MyRecord1", header=None)
    sig = df.iloc[:, [1, 2, 3, 4, 5, 6]].dropna()
    sig.to_csv(os.path.join(OUT_DIR, dst), header=False, index=False,
               float_format="%.1f")
    print(f"{src} -> {dst}  {len(sig)} 行")
