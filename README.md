# TrafficFlow-YOLO

基于 [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) 的**实时车辆计数与交通流量分析系统**（计算机视觉课程项目）。

本项目不止运行官方示例，而是在开源项目之上完成了完整的功能扩展：**检测 → 多目标跟踪 → 稳健双向越线计数 → 分车道/车型/方向统计 → 单应性车速估计 → 流量时序与拥堵评估 → 带 HUD 的标注视频 → Flask Web 可视化平台**。

**GitHub 仓库**：<https://github.com/yumi0623/trafficflow-yolo>

![结果页面](demo/screenshots/05_result_top.png)

## 功能特性

- **车辆检测与跟踪**：支持 YOLO11n / YOLO11s，4 类道路目标（轿车、卡车、公交车、摩托车），可切换 BoT-SORT / ByteTrack。
- **稳健双向越线计数**：在朴素"前后帧异侧即计数"基础上，增加迟滞带、连续确认、最短轨迹年龄、运动回归一致性、稀疏光流方向校验、事件去重 6 层机制，显著抑制检测框抖动与跟踪 ID 跳变造成的误计/重复计数。
- **分车道 / 分车型 / 分方向统计**：虚拟计数线自动等分或按比例划分车道，输出各车道流量、车型分布、驶近/驶离方向分布，并支持配置合法行驶方向，将反向越线标记为异常（疑似逆行）。
- **车速估计**：支持单应性矩阵（4 点标定）与线性比例尺两种模式，时间窗口中位数平滑，自动过滤轨迹中断与画面边缘截断造成的异常速度。
- **流量分析与拥堵评估**：输出逐秒流量时序、折算峰值流量、平均在场车辆数、车速分布，以及基于密度与速度的拥堵指数（畅通 / 缓行 / 拥堵）。
- **可视化输出**：标注视频（检测框、轨迹、越线闪光、计数线、实时 HUD、进度条）、事件 CSV、汇总 JSON、4 张统计图表（matplotlib）。
- **Web 可视化平台**：上传视频 / 加载示例视频，在首帧画面上**拖拽标定计数线**，实时 MJPEG 预览分析过程，结果页提供标注视频播放、统计卡片、图表与事件明细下载。
- **命令行工具**：`info` / `analyze`（视频或摄像头）/ `web`，配置文件驱动，可复现实验。
- **测试与实验脚本**：20 个单元测试；模型/输入尺寸对比、置信度消融、跟踪器对比、计数模块消融、事件截图复核脚本。

## 演示效果

| 计数线标定 | 实时分析 | 分析结果 |
|---|---|---|
| ![标定](demo/screenshots/02_setup.png) | ![运行](demo/screenshots/04_running.png) | ![结果](demo/screenshots/05_result_top.png) |

- 标注演示视频：[demo/output/annotated.mp4](demo/output/annotated.mp4)
- 事件明细：[demo/output/events.csv](demo/output/events.csv)
- 汇总结果：[demo/output/summary.json](demo/output/summary.json)
- 34 个越线事件逐事件复核拼图：[demo/output/events_sheet.jpg](demo/output/events_sheet.jpg)
- 完整实验报告：[docs/实验报告.md](docs/实验报告.md)

## 目录结构

```text
trafficflow-yolo/
├── app.py                      # Flask Web 平台（上传、标定、任务线程、MJPEG 实时流、结果接口）
├── cli.py                      # 命令行入口：info / analyze / web
├── configs/
│   └── las_vegas.yaml          # 示例视频配置（计数线、车道、单应性标定、分析参数）
├── trafficflow/
│   ├── config.py               # 配置数据类与 YAML 加载
│   ├── geometry.py             # 有符号距离、线段交点、单应性矩阵（DLT+SVD）
│   ├── counter.py              # 稳健双向/分车道/分类别越线计数器
│   ├── motion.py               # 稀疏 Lucas-Kanade 光流方向校验
│   ├── speed.py                # 单应性 / 线性车速估计
│   ├── analytics.py            # 流量时序、分布统计、拥堵指数
│   ├── visualize.py            # OpenCV + Pillow 中文 HUD 渲染
│   ├── charts.py               # matplotlib 图表生成
│   ├── pipeline.py             # 视频分析流水线与 H.264 输出
│   ├── labels.py / utils.py    # 类别映射与通用工具
├── templates/index.html        # 单页 Web 控制台
├── static/css/style.css        # 深色主题样式
├── static/js/app.js            # 画布拖拽标定、任务轮询、结果渲染（原生 JS）
├── scripts/
│   ├── run_experiments.py      # 模型/阈值/跟踪器/性能对比实验
│   ├── ablation.py             # 计数模块消融与参数灵敏度实验
│   └── verify_events.py        # 生成逐事件车辆截图拼图，辅助人工复核
├── tests/                      # pytest 单元测试（20 项）
├── demo/
│   ├── input/                  # 示例视频（Mixkit #4251，1280×720，30fps，287 帧）
│   ├── output/                 # 标注视频、CSV、JSON、图表、复核拼图
│   └── screenshots/            # Web 平台各阶段截图
├── docs/
│   ├── 实验报告.md
│   ├── experiment_results.json # 对比实验原始结果
│   └── ablation_results.json   # 消融实验原始结果
├── models/                     # yolo11n.pt / yolo11s.pt（Ultralytics 官方权重）
├── requirements.txt
└── LICENSE
```

## 环境配置

本项目在以下环境验证通过：

| 组件 | 版本 |
|---|---|
| 操作系统 | Windows 11 |
| Python | 3.10.11 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (8GB) |
| PyTorch | 2.6.0+cu124（CUDA 可用） |
| Ultralytics | 8.4.253 |
| OpenCV | 4.10.0 |
| Flask / NumPy / Pillow / Matplotlib | 3.1.3 / 2.2.6 / 12.2.0 / 3.10.9 |
| imageio-ffmpeg | 0.8.2（提供 H.264 编码器） |

安装步骤（建议在虚拟环境中）：

```bash
# 1. 安装与本机 CUDA 匹配的 PyTorch（示例为 CUDA 12.4）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. 安装其余依赖
pip install -r requirements.txt

# 3. 检查环境
python cli.py info
```

> 模型权重已随仓库放在 `models/` 下；如需其他权重，Ultralytics 会在首次使用时自动下载到当前目录。
> `imageio-ffmpeg` 自带 ffmpeg 可执行文件，无需单独安装系统 ffmpeg；若其不可用，输出会自动回退到 OpenCV `mp4v`（部分浏览器可能无法直接播放）。

## 快速开始

### 1. 命令行分析示例视频

```bash
python cli.py analyze \
  --source demo/input/las_vegas_traffic.mp4 \
  --config configs/las_vegas.yaml \
  --output outputs/final_demo
```

常用参数：`--model models/yolo11n.pt`、`--conf 0.3`、`--tracker bytetrack.yaml`、`--device cpu`、`--lanes 5`、`--line 440,560 970,560`、`--no-video`、`--no-speed`。

分析完成后输出目录包含：`annotated.mp4`、`events.csv`、`summary.json`、`chart_flow.png`、`chart_class.png`、`chart_lane.png`、`chart_speed.png`。

### 2. 启动 Web 可视化平台

```bash
python app.py
# 或
python cli.py web --host 127.0.0.1 --port 7860
```

浏览器访问 `http://127.0.0.1:7860`：

1. 点击「加载示例视频」或上传本地视频；
2. 在首帧画面中拖动 A / B 端点调整计数线，设置车道数、方向、模型、置信度等参数；
3. 点击「开始分析」，实时查看带检测框与 HUD 的处理画面；
4. 完成后查看统计卡片、标注视频、图表与事件明细，并下载标注视频 / CSV / JSON。

### 3. 摄像头实时分析（CLI）

```bash
python cli.py analyze --source 0 --config configs/las_vegas.yaml --output outputs/camera --lanes 4
```

> 摄像头画面需按实际场景调整计数线坐标（可先运行 Web 端上传一段录制视频标定后，将坐标写入配置）。

### 4. 运行测试与实验

```bash
python -m pytest -q                  # 20 项单元测试
python scripts/run_experiments.py    # 模型/阈值/跟踪器/性能对比实验
python scripts/ablation.py           # 计数模块消融与参数灵敏度
python scripts/verify_events.py --output outputs/final_demo --config configs/las_vegas.yaml
```

## 配置说明（`configs/las_vegas.yaml`）

| 配置项 | 说明 | 示例值 |
|---|---|---|
| `model` / `imgsz` | 检测模型与输入尺寸 | `models/yolo11s.pt` / `1280` |
| `conf` / `iou` | 置信度与 NMS IoU 阈值 | `0.25` / `0.7` |
| `tracker` | 跟踪器 | `botsort.yaml` |
| `classes` | COCO 类别过滤（car/truck/bus/motorcycle） | `[2, 3, 5, 7]` |
| `line.start` / `line.end` | 计数线端点（图像像素坐标） | `[440, 580]` → `[970, 580]` |
| `line.lanes` | 车道数量（沿 A→B 等分） | `6` |
| `line.legal_direction` | 合法方向：`both` / `forward`（向下）/ `reverse`（向上） | `reverse` |
| `line.hysteresis_px` / `confirm_frames` | 迟滞带宽度与连续确认帧数 | `10` / `2` |
| `line.min_track_age` | 参与计数的最短轨迹帧数 | `5` |
| `line.dedup_frames` / `dedup_dist_px` | 事件去重时间窗与沿线距离阈值 | `10` / `26` |
| `line.motion_window` / `min_slope` / `min_r2` | 运动回归一致性窗口、最小斜率与拟合优度 | `12` / `1.0` / `0.5` |
| `line.use_flow_check` / `min_flow_px` | 稀疏光流方向校验开关与阈值 | `true` / `0.4` |
| `speed.mode` | `homography` 或 `linear` | `homography` |
| `speed.src_points` / `dst_points` | 图像四点与地面真实坐标（米） | 近左、近右、远右、远左 ↔ 18m×10m |
| `analytics.capacity` / `free_flow_speed_kmh` | 拥堵指数评估容量与自由流速度 | `30` / `50` |

## 实验结果摘要

完整实验过程、公式推导与图表见 [docs/实验报告.md](docs/实验报告.md)。

**主配置（YOLO11s @1280 + BoT-SORT，计数线 y=580，6 车道）在 9.57 秒示例视频上的结果：**

| 指标 | 结果 |
|---|---|
| 有效过车数 | **34 辆**（驶离 34，驶近 0，异常方向 0） |
| 车型分布 | 轿车 30、卡车 2、公交车 2 |
| 分车道流量 | 车道1 10、车道2 3、车道3 3、车道4 10、车道5 8、车道6 0 |
| 平均车速 | 均值 31.9 km/h，中位数 28.0 km/h，P90 61.5 km/h（22 个有效样本） |
| 峰值流量（折算） | 420 辆/分钟（1s 时间窗最大 7 辆） |
| 平均在场车辆 | 21.4 辆（最大 36 辆） |
| 拥堵指数 | 0.538（缓行） |
| 处理性能 | 15.2~15.5 FPS（含渲染与 H.264 编码）；不含渲染约 20.1 FPS |

**模型 × 输入尺寸对比（推理+分析，不含渲染）：**

| 模型 | 输入尺寸 | 模型大小 | 有效计数 | 平均在场车辆 | 平均车速 (km/h) | 稳态 FPS |
|---|---|---|---|---|---|---|
| YOLO11n | 640 | 5.4 MB | 11 | 9.52 | 55.1 | 23.57 |
| YOLO11n | 960 | 5.4 MB | 17 | 12.47 | 31.3 | 30.83 |
| YOLO11n | 1280 | 5.4 MB | 24 | 17.32 | 30.2 | 26.90 |
| YOLO11s | 640 | 18.4 MB | 14 | 10.00 | 50.2 | 23.01 |
| YOLO11s | 960 | 18.4 MB | 23 | 15.16 | 37.4 | 25.93 |
| **YOLO11s** | **1280** | **18.4 MB** | **34** | **21.40** | **31.9** | **20.11** |

> 小模型 / 小输入尺寸会漏检远处小目标（平均在场车辆从 21.4 降至 9.5~15.2），计数明显偏低；YOLO11s@1280 计数与人工复核一致。

**计数模块消融（YOLO11s@1280 + BoT-SORT，双向统计）：**

| 配置 | 总事件 | 正向（向下） | 反向（向上） |
|---|---|---|---|
| ① 基线：前后帧异侧即计数 | 89 | 8 | 81 |
| ② + 迟滞带 (10px) | 76 | 3 | 73 |
| ③ + 连续确认 (2帧) | 67 | 1 | 66 |
| ④ + 最短轨迹年龄 (5帧) | 67 | 1 | 66 |
| ⑤ + 运动回归一致性 | 63 | 1 | 62 |
| ⑥ + 光流方向校验 | 56 | 0 | 56 |
| ⑦ + 事件去重（完整配置） | **34** | **0** | **34** |

完整配置下的 34 起事件经逐事件截图人工复核，均为不同车辆的真实越线，无重复、无反向误计。

## 已知限制

- 高密度、遮挡严重、运动模糊明显的场景下跟踪 ID 仍会切换，计数依赖多级校验与去重抑制，极端拥堵时仍可能漏计或误计。
- 车速估计依赖地面标定假设（示例视频假设 6 车道总宽 18m、纵深 10m），绝对值存在近似误差，适合做相对比较与趋势分析。
- 拥堵指数为基于在场车辆数与平均车速的启发式指标，阈值需按实际道路容量标定。
- Web 平台使用 Flask 开发服务器与内存任务表，适合单机演示；生产部署应换用 WSGI 服务器并持久化任务。
- 输出视频不含原视频音频（`-an`）。

## 致谢与许可

- 基础开源项目：[Ultralytics YOLO](https://github.com/ultralytics/ultralytics)（AGPL-3.0），提供 YOLO11 检测、跟踪与训练框架。
- 示例视频素材：Mixkit 免费视频 #4251（Las Vegas 街景），仅用于课程演示。
- 本项目扩展代码以 MIT 许可证发布，详见 [LICENSE](LICENSE)；使用 Ultralytics 及其权重需遵守其 AGPL-3.0 许可。
