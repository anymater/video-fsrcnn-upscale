# video-fsrcnn-upscale

适用于无 GPU / Vulkan 环境的 CPU 视频超分抛光工具与工作流：基于 OpenCV `dnn_superres`（FSRCNN）进行整倍数过采样超分，再通过 Lanczos 缩回精确目标分辨率，输出 H.264 / yuv420p MP4 并校验首尾帧不黑。

## 为什么采用「整倍数过采样 + Lanczos 缩回」

AI 生成视频的常见原片分辨率（如 `704×1248`）往往低于交付目标（如 `1080×1920`，缩放倍率约 `1.53×`）：
- **Real-ESRGAN** 在无 GPU / Vulkan 的 CPU 服务器上无法运行；
- **ffmpeg lanczos 直放** 虽然极快，但边缘容易出现振铃，皮肤区域易产生颗粒感；
- **OpenCV FSRCNN** 仅提供 `x2` / `x3` / `x4` 整倍数模型，没有 `1.53×` 模型。因此先用 FSRCNN 整倍数放大到目标尺寸以上（过采样），再用 `INTER_LANCZOS4` 缩回精确目标尺寸。

## 安装

需要 Python 3.10+、`ffmpeg` / `ffprobe`，以及包含 `dnn_superres` 模块的 `opencv-contrib-python`：

```bash
pip install opencv-contrib-python numpy
# 系统需安装 ffmpeg 与 ffprobe，例如：
# sudo apt-get install -y ffmpeg
```

> 注意：普通 `opencv-python` 不包含 `cv2.dnn_superres`，必须安装 `opencv-contrib-python`（或 `opencv-contrib-python-headless`）。

## 快速开始

三步完成探测、超分抛光与验片：

```bash
# 1. 探测原片信息与推荐模型
python3 scripts/fsrcnn_upscale.py probe input.mp4 --target 1080x1920

# 2. 超分抛光（默认 auto 选模型，不加视频淡入淡出）
python3 scripts/fsrcnn_upscale.py upscale input.mp4 output.mp4 --target 1080x1920

# 3. 校验输出规格、帧数与首尾帧不黑
python3 scripts/fsrcnn_upscale.py verify output.mp4 --target 1080x1920
```

## 参数说明（`upscale`）

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--target WxH` | 输入 2 倍（偶数） | 目标分辨率，如 `1080x1920`；宽高比偏差 >2% 时报错 |
| `--model` | `auto` | 可选 `auto`、`x2`、`x3`、`x4`、`small-x2`、`small-x3`、`small-x4` |
| `--method` | `fsrcnn` | `fsrcnn`（超分）或 `lanczos`（ffmpeg 应急直放） |
| `--fallback-lanczos` | `false` | FSRCNN 失败时降级为 Lanczos 并打印警告（默认报错退出） |
| `--model-dir` | `~/.cache/video-fsrcnn-upscale/models/` | 模型缓存目录 |
| `--no-download` | `false` | 禁止联网下载缺失模型 |
| `--work-dir` | 输出同目录临时文件夹 | 中间 PNG 帧目录（默认不放 `/tmp`） |
| `--keep-frames` | `false` | 保留中间 PNG 帧 |
| `--audio-fade-in` | `0.0` | 可选音频淡入秒数（如 `1.0`）；**绝不加视频淡入淡出** |
| `--audio-fade-out` | `0.0` | 可选音频淡出秒数（如 `1.5`） |
| `--allow-stretch` | `false` | 允许目标宽高比与输入偏差超过 2% |
| `--force` | `false` | 覆盖已存在的输出文件 |
| `--dry-run` | `false` | 仅打印执行计划，不实际运行 |

## 实测数据与方案取舍

实测环境：`704×1248` → `1080×1920`，4 vCPU VM，OpenCV 5.0.0：

| 方案 | 速度 / 耗时（300 帧） | 峰值内存 | 画质表现 |
| --- | --- | --- | --- |
| `FSRCNN_x3` | 1.91 秒/帧（约 9.6 分钟） | 约 1082 MB | 边缘无振铃、皮肤更干净不颗粒；发丝/针织略柔 |
| `FSRCNN-small_x3` | 0.84 秒/帧（约 4.2 分钟） | — | 轻量加速版 |
| `ffmpeg lanczos + unsharp` | 整条约 12.5 秒 | 低 | 极快，但画质输给 FSRCNN |
| `FSRCNN_x2` | 未测 | 未测 | **尚未与 `FSRCNN_x3` 做过画质对比** |

**路线取舍：**
- **对比 Real-ESRGAN**：Real-ESRGAN 依赖 GPU / Vulkan，纯 CPU 机器不可用；FSRCNN 可在纯 CPU 稳定运行。
- **对比 Lanczos**：Lanczos 适合预览或应急直放（`--method lanczos`），正式出片优先 FSRCNN。

## 许可证与模型归属

- 本项目源码采用 [MIT License](LICENSE)。
- FSRCNN `.pb` 模型文件来自 [Saafke/FSRCNN_Tensorflow](https://github.com/Saafke/FSRCNN_Tensorflow)（Apache-2.0），按需下载并校验 SHA-256，不随本仓库分发。详见 [NOTICE.md](NOTICE.md)。
