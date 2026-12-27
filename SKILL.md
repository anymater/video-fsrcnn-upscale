---
name: video-fsrcnn-upscale
description: CPU-friendly video super-resolution and polishing workflow using OpenCV FSRCNN oversampling + Lanczos downscale. 适用于无 GPU/Vulkan 环境下将低分辨率 AI 生成视频（如 704x1248）超分抛光到目标分辨率（如 1080x1920），包含 probe、upscale、verify 全流程。
version: 1.0.0
---

# Video FSRCNN Upscale Workflow

在无 GPU / Vulkan 环境中，使用 OpenCV `dnn_superres` 的 FSRCNN 模型对低分辨率视频进行整倍数超分（过采样），再用 Lanczos 缩回精确目标分辨率，最后封装为兼容各平台的 H.264/yuv420p MP4 并校验首尾帧不黑。

## 触发与不适用场景

**适用场景：**
- CPU-only 环境（无 NVIDIA GPU / Vulkan，Real-ESRGAN 无法运行）
- AI 生成视频原片分辨率低于目标尺寸（例如 `704x1248` → `1080x1920`，倍率约 `1.53x`）
- 需要比纯 `ffmpeg lanczos` 更干净的边缘与皮肤质感（无振铃、低颗粒感）

**不适用场景：**
- 原片分辨率已达到或超过目标分辨率（此时无需超分，仅需 Lanczos 精确缩放或直接交付）
- 有可用 GPU 且追求极高纹理重建速度的场景（应优先 Real-ESRGAN 等 GPU 方案）
- 极长视频（数千帧以上）且要求分钟级出片（CPU 逐帧推理耗时较高，见下文实测数据）

## 依赖安装

需要 Python 3.10+、`ffmpeg` / `ffprobe`、`numpy` 以及 **带 contrib 模块的 OpenCV**：

```bash
# 必须安装 opencv-contrib-python（或 headless 版），普通 opencv-python 不含 cv2.dnn_superres
pip install opencv-contrib-python numpy
```

系统需安装 `ffmpeg` 与 `ffprobe`（例如 Ubuntu/Debian: `sudo apt-get install -y ffmpeg`）。

## 完整工作流

### 1. Probe（探测原片规格与推荐倍率）

```bash
python3 scripts/fsrcnn_upscale.py probe input.mp4 --target 1080x1920
```

确认原片分辨率、FPS、帧数、音频流及所需倍率。若原片已达目标尺寸，`probe` 会明确提示无需超分。

### 2. 选模型（Model Selection）

`upscale` 默认 `--model auto`：计算 `所需倍率 = max(目标宽/输入宽, 目标高/输入高)`，选择能覆盖所需倍率的最小整倍数模型（`x2` / `x3` / `x4`）。若已有明确偏好（例如历史默认 `x3` 或追求更快速度的 `small-x3`），可通过 `--model` 显式指定。

| 模型参数 | 模型文件 | 放大倍率 | 定位 | 备注 |
| --- | --- | --- | --- | --- |
| `x2` | `FSRCNN_x2.pb` | 2x | 标准版 2 倍 | **x2 画质尚未与 x3 做过实测对比** |
| `x3` | `FSRCNN_x3.pb` | 3x | 标准版 3 倍 | 历史默认（「10 分钟可接受、优先效果」） |
| `x4` | `FSRCNN_x4.pb` | 4x | 标准版 4 倍 | 所需倍率 >3x 时使用 |
| `small-x2` | `FSRCNN-small_x2.pb` | 2x | 轻量版 2 倍 | **未与标准版做过画质对比** |
| `small-x3` | `FSRCNN-small_x3.pb` | 3x | 轻量版 3 倍 | 速度约快 2.3x |
| `small-x4` | `FSRCNN-small_x4.pb` | 4x | 轻量版 4 倍 | 轻量版 4 倍 |

### 3. Upscale（过采样超分 + 缩回 + 封装）

```bash
python3 scripts/fsrcnn_upscale.py upscale input.mp4 output.mp4 --target 1080x1920
```

可选音频淡入淡出抛光（仅作用于音频，**绝不添加视频淡入淡出**）：

```bash
python3 scripts/fsrcnn_upscale.py upscale input.mp4 output.mp4 \
  --target 1080x1920 \
  --audio-fade-in 1.0 \
  --audio-fade-out 1.5
```

若仅需应急直放（或显式允许失败降级）：
- 应急直放：`--method lanczos`
- 失败降级：`--fallback-lanczos`（默认不静默降级，FSRCNN 失败直接报错退出）

### 4. Verify（强制验片）

```bash
python3 scripts/fsrcnn_upscale.py verify output.mp4 --target 1080x1920
```

校验输出分辨率、时长、帧数，并抽取 `t=0` 首帧与尾帧计算平均亮度（`mean > 8.0 / 255`），确保无黑帧。

## 历史实测数据（704×1248 → 1080×1920，4 vCPU VM，OpenCV 5.0.0）

- **FSRCNN_x3**：平均 **1.91 秒/帧**，300 帧约 **9.6 分钟**；峰值内存约 **1082 MB**
- **FSRCNN-small_x3**：平均 **0.84 秒/帧**，300 帧约 **4.2 分钟**
- **ffmpeg lanczos + unsharp**：整条 300 帧约 **12.5 秒**，但画质输给 FSRCNN
- **视觉对比结论**：FSRCNN 边缘无振铃、皮肤更干净不颗粒；发丝/针织纹理与 lanczos+unsharp 差不多、略柔。
- **x2 说明**：`FSRCNN_x2` 从未与 `FSRCNN_x3` 做过画质对比，文档如实标注「未测」。

## 铁律（Production Guardrails）

1. **绝不加视频淡入淡出**：首帧纯黑会被分发平台抓成黑色封面。只允许可选的音频淡入淡出（`--audio-fade-in` / `--audio-fade-out`）。
2. **抛光后必须验首尾帧**：每次出片后必须运行 `verify`，确保 `t=0` 首帧与尾帧亮度正常（`mean > 8/255`）。
3. **中间帧目录不放 `/tmp`**：小 `tmpfs` 装不下数百帧无损 PNG，默认放在输出文件同盘隐藏目录并在完成后自动清理。
4. **不覆盖输入文件**：输出路径与输入相同时拒绝执行；输出已存在时需显式 `--force`。

## 故障排查

- **缺 `cv2.dnn_superres`**：常见原因是误装了 `opencv-python`。执行 `pip uninstall -y opencv-python opencv-python-headless && pip install opencv-contrib-python`。
- **模型下载失败 / SHA-256 校验失败**：默认从 GitHub Raw 下载并校验 SHA-256；内网或离线环境可提前下载 `.pb` 模型到本地目录，通过 `--model-dir <dir> --no-download` 使用。
- **内存不足**：3x 模型在 704×1248 下峰值内存约 1082 MB，请确保容器/VM 至少有 2 GB 可用内存。
- **耗时预期**：CPU 逐帧推理较慢（`FSRCNN_x3` 约 1.91 秒/帧），可先用 `--dry-run` 预估帧数与计划，或切换 `--model small-x3` 提速。
