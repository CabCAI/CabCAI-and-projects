# 跌倒 / 运动状态检测 —— 实时网页系统

把 `action_cnn_lstm.keras` 搬进浏览器，实时读 IMU、判断运动状态、跌倒报警。
整个推理不依赖 TensorFlow.js，权重从 `.keras` 里解析出来打进 `model_data.js`，用纯 JS 跑 CNN-LSTM。

## 1. 已经跑通并验证过的东西

| 验证项 | 结果 |
|---|---|
| Keras 原生预测 vs 网页 JS 引擎 | 最大概率差 **1.2e-7**，39/39 窗口 argmax 一致 |
| 模型在原训练集（39 窗口）上的准确率 | 94.9%（37/39） |
| 论文式"测试集"（随机抽 6 窗口） | 66.7%，**样本太少，不可作为结论** |
| 4 段真实录制回放（信号→窗口→推理→判定） | 正确类占比 97% / 87% / 100% / 100% |
| 跌倒报警 | 两段跌倒各触发 1 次；走路、跑步全程 0 次误报 |
| 单次推理耗时 | 约 2.3 ms（桌面 Node），远快于 160 ms 的推理节拍 |
| 重训模型换进网页（v2 全链路回归） | 导出后 Keras vs JS 最大差 **2.5e-7**，39/39 一致 |

## 2. 快速开始

```powershell
# 双击也行：start_web.bat（起服务 + 自动打开浏览器）
powershell -ExecutionPolicy Bypass -File D:\data\fall_web\start_server.ps1
# 然后打开
http://localhost:8000/
```

页面是**手机优先**的布局（单列大卡片 + 底部四个 Tab；桌面打开时居中一列 560px）：

| Tab | 内容 |
|---|---|
| 监测 | 大号当前状态、四类概率条、数据源切换、开始/停止、双通道波形 |
| 采集 | 选动作 + 时长 → 录一段 → 导出 CSV（给下一轮训练用） |
| 日志 | 事件流水（报警、标定、采集、启停） |
| 设置 | 采样率、灵敏度、连续命中、平滑、量纲标定、轴序、陀螺零偏、屏幕常亮 |

![](preview_mobile.png)

页面三种数据源：

- **手机传感器**：实时读 `devicemotion`，最接近你最终要的形态
- **回放数据**：喂 CSV，用来复现/对比你的四段录制（`tools/xlsx_to_csv.py` 已经把四个 xlsx 转好放在 `replay/`）
- **演示模式**：离线回放内嵌的真实录制片段（静止 4 s → 走路 → 向前跌倒 → 躺地 → 跑步 → 向后跌倒），不开硬件也能看到完整判定与报警，也可用 `index.html?autostart=demo` 自动播放

手机上还有几个细节：

- 设置里有 **「监测时保持屏幕常亮」**（Wake Lock，Android Chrome 支持；iOS Safari 暂不支持，需要手动关自动锁屏）
- 锁屏/切后台会停掉传感器，页面离开前台时日志里有提示，回来会自动续上
- 支持 `?tab=settings` 这类深链，直接打开指定 Tab
- 适配了刘海屏安全区（`env(safe-area-inset-*)`）和 `100dvh`

手机访问的坑：**浏览器只允许在安全上下文读运动传感器**。局域网 `http://192.168.x.x:8000` 默认不行，三种解法：

1. 开发阶段：手机 Chrome 打开 `chrome://flags/#unsafely-treat-insecure-origin-as-secure`，把 `http://192.168.x.x:8000` 加进去（仅调试用）
2. 用 `cloudflared` / `ngrok` 之类的临时隧道拿一个 HTTPS 地址
3. 正式部署：给站点配 HTTPS

iOS 需要用户点击"开始监测"后才能申请运动权限（代码里已处理 `DeviceMotionEvent.requestPermission`），并且必须在前台。

## 3. 必须知道的模型现状（很重要）

这个模型目前是**流程验证版**，不能直接当产品：

1. **数据太少**：4 个文件共 2566 个采样点，切出 39 个窗口（10/8/13/8）。测试集只有 6 个窗口，"66.7%" 这种数字统计上毫无意义。
2. **类别不全**：只有 前跌/后跌/走/跑，**没有静止、站立、坐下、躺下、上下楼**。实测把一个静止站立窗口喂进去，模型以 p=1.000 判成"跑步"。现在网页端用启发式兜底（模长标准差 < 30 且角速度均值 < 20，单位同训练数据），但这是补丁不是解法。
3. **softmax 饱和**：几乎所有输出都是 0.000 / 1.000，概率没有校准，**不能当置信度阈值用**。所以报警逻辑用的是"概率平滑 + 连续 N 次命中 + 冷却时间"，不是单帧阈值。
4. **量纲与训练数据不同**：从数据反推，训练数据的 **1 g ≈ 1420**（不是标准 1000 mg），角速度单位是 **0.1 deg/s**（静止时零偏 −32，若按 deg/s 就是 3.2 deg/s 的合理零偏；按整段转动积分也验证了这一点）。手机 `accelerationIncludingGravity` 是 m/s²，程序 ×101.97 → mg，再 ×1.42；`rotationRate` 是 deg/s，程序 ×10。页面上的"静止 3 秒自动标定"会用重力重新量一次刻度并扣掉陀螺零偏。
5. **单受试者**：跨人、跨佩戴位置的泛化完全没有验证过。实测把重力方向强行对齐到训练集平均方向后，四分类正确率反而从 97/87 掉到 72/62 —— 说明模型学了不少"姿态记忆"，不是纯粹的动力学特征。

结论：**下一步的价值 90% 在数据，10% 在模型结构。**

## 4. 下一步该做什么（按优先级）

### P0 采集数据（网页里就能做）

页面右下角"数据采集"：选动作 → 设时长（10–20 s）→ 开始记录 → 导出 CSV。

建议采集量（够训一个能看的版本）：

- 3–5 个受试者，每人每类 5–10 次
- 类别：前跌、后跌、侧跌、走路、跑步，**外加静止站立、坐下、躺下、上下楼、弯腰捡东西**（后几个是抑制误报的关键负样本）
- 跌倒要真跌（垫子），把"跌倒前站立 → 跌倒 → 躺地不动"整段录下来
- 手机/传感器固定位置要记录（口袋、手持、腰部、胸前 —— 每换一种都算新场景）

导出后转成训练脚本能读的 xlsx：

```powershell
$py = "D:\data\fall_web\.venv\Scripts\python.exe"
& $py D:\data\fall_web\tools\csv_to_xlsx.py --dir C:\Users\...\Downloads
```

### P1 用 v2 脚本重训

`D:\data\训练_v2.py`（与网页 `engine.js` 结构完全兼容，可直接覆盖模型）。用我装好的环境跑，不用再配 TF：

```powershell
$py = "D:\data\fall_web\.venv\Scripts\python.exe"
& $py D:\data\训练_v2.py --check --dir D:\data                      # 先看数据划分
& $py D:\data\训练_v2.py --dir D:\data --out D:\data\v2 --epochs 80
```

相比 v1 的改动：按时间划分（不随机切窗口，避免重叠泄漏）、训练集重叠窗口 + val/test 大间隔、数据增强（抖动/幅值/时间扭曲/±10° 旋转）、L2 + 早停 + 学习率衰减 + 类别权重。

### P2 把新模型换进网页

```powershell
$py = "D:\data\fall_web\.venv\Scripts\python.exe"
& $py D:\data\fall_web\tools\export_weights.py `
  --model D:\data\v2\model.keras `
  --scaler D:\data\v2\scaler.npz `
  --labels D:\data\v2\labels.json `
  --out D:\data\fall_web\model_data.js
```

页面会按 `labels.json` 自动生成概率条；类名带"跌倒"的类别自动计入报警概率，带"静止/站/坐/躺"的自动识别为静止类。
（换成 5 类以上时，模板里的静止启发式可以关掉 —— 见 `pipeline.js` 的 `detectIdle`。）

### P3 系统侧（要变成能用的产品还缺）

- 报警确认流程已经做了（15 s 倒计时 + 取消 + 升级），但"升级"只是占位，需要接短信/推送/电话
- 事件日志需要落库（目前只在页面内存里）
- 手机锁屏/后台会停传感器：要么用 PWA + Wake Lock 保持前台，要么改成端侧 App / 蓝牙手环
- 误报抑制：加入"跌倒后是否保持不动"的二次确认（现有逻辑只有时间窗）

## 5. 目录与文件

```
D:\data\fall_web\
  index.html          页面
  styles.css          样式
  app.js              界面逻辑：数据源、渲染、报警、采集、标定
  engine.js           CNN-LSTM 纯 JS 推理（与 Keras 数值一致）
  pipeline.js         重采样 → 滑窗 → 静止判定 → 概率平滑 → 跌倒迟滞判定（Node 可测）
  model_data.js       权重 + 标准化参数（由 export_weights.py 生成，1.1 MB）
  demo_data.js        演示模式用的真实录制片段（92 KB）
  start_web.bat       一键起服务并打开浏览器
  preview_mobile.png  手机尺寸（390×844）界面预览
  start_server.ps1    本地静态服务器
  .venv\              Python 3.13 + TensorFlow 2.20 + pandas/sklearn/openpyxl（1.5 GB）
                      训练与导出都用它：.venv\Scripts\python.exe；不需要可整个删掉，不影响网页
  replay\             四个录制文件转出的 CSV，供回放
  tools\
    eval_model.py       不装 TF 也能用 numpy 复现前向，评估模型
    export_weights.py   .keras -> model_data.js（网页权重）
    verify_keras.py     Keras 与 JS 引擎逐样本比对
    check_v2_roundtrip.py / .js  v2 重训模型导出后的回归测试
    csv_to_xlsx.py      网页导出的 CSV -> 训练用 xlsx
    xlsx_to_csv.py      原始 xlsx -> 回放 CSV
    make_demo_data.py   原始 xlsx -> demo_data.js（演示模式内嵌片段）
    test_engine.js      Node 下校验 JS 引擎（对 numpy）
    test_pipeline.js    Node 下回放真实录制，检查判定与报警
    test_align.js       重力方向对齐实验（结论：不要对齐）
D:\data\训练_v2.py     改进版训练脚本（防泄漏划分 + 增强 + 正则）
```

## 6. 常见问题

**手机上一直显示"未开始 / 无数据"**
先看是不是 `file://` 或局域网 HTTP 打开的。用 `start_server.ps1` + `http://localhost`，或按第 2 节处理 HTTPS。iOS 还要允许"运动与健身"权限。

**静止时被判成"跑步"**
不是 bug：训练集里没有静止类。已加启发式兜底；彻底解决要补静止/坐/躺的数据重训。

**回放功能说"请先选择 CSV"**
先跑 `python tools\xlsx_to_csv.py`（`replay\` 里已经转好了，一般不用再跑），再用"选择 CSV 文件…"选 `replay\` 里的文件。

**页面打开一片空白**
确认 `model_data.js`、`engine.js`、`pipeline.js`、`app.js` 都在同目录；按 F12 看 Console。

**这个能用于真实看护场景吗**
不能。当前是算法链路原型：数据量、类别覆盖、跨人验证都不够，且没有任何医疗认证。真实使用必须重新采数、验证，并按医疗器械/看护设备的合规要求做。

## 7. 参考：模型结构

```
Input 64×6 (mg, deg/s)
Conv1D 64, k=5, relu      -> 60×64
MaxPool 2                 -> 30×64
Conv1D 128, k=5, relu     -> 26×128
MaxPool 2                 -> 13×128
LSTM 100 (relu)
LSTM 100 (relu)
Dense 64 (relu)
Dense 4 (softmax)
```
参数 665,390（约 2.5 MB）。窗口 64 点 @ 50 Hz = 1.28 s；页面每 160 ms 推理一次（步长 8 点）。
