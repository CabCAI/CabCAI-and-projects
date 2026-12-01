# -*- coding: utf-8 -*-
"""
把网页导出的 CSV（表头 idx,ax,ay,az,gx,gy,gz）转成训练脚本能直接读的 xlsx。

用法：
    python csv_to_xlsx.py 05.Idle_20261201T101500.csv
    python csv_to_xlsx.py --dir .          # 批量转换当前目录所有 csv

生成的 xlsx：单表 MyRecord1、无表头、12 列，与原始录制文件结构一致
（第 0 列序号，1-3 加速度 mg，4-6 角速度 deg/s，7-11 留空/0）。
转换后把文件名和标签加进训练脚本的 FILES_TO_LABEL 即可。
"""
import argparse
import glob
import os

import pandas as pd


def convert(csv_path):
    df = pd.read_csv(csv_path)
    need = ["ax", "ay", "az", "gx", "gy", "gz"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"{os.path.basename(csv_path)} 缺少列 {missing}，需要表头 idx,ax,ay,az,gx,gy,gz")
    out = pd.DataFrame(index=range(len(df)))
    out[0] = range(len(df))
    for i, c in enumerate(need, start=1):
        out[i] = df[c].to_numpy()
    for i in range(7, 12):
        out[i] = 0
    dst = os.path.splitext(csv_path)[0] + ".xlsx"
    with pd.ExcelWriter(dst, engine="openpyxl") as xw:
        out.to_excel(xw, sheet_name="MyRecord1", header=False, index=False)
    print(f"{os.path.basename(csv_path)} -> {os.path.basename(dst)}  {len(df)} 行")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--dir", default=None)
    a = ap.parse_args()
    files = list(a.files)
    if a.dir:
        files += sorted(glob.glob(os.path.join(a.dir, "*.csv")))
    if not files:
        ap.print_help()
        return
    for f in files:
        convert(f)


if __name__ == "__main__":
    main()
