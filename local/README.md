# AtomSeek Local · 本地识别工作台

本地版复用官网的识别组件，提供上传、粘贴、框选裁剪、结构编辑、SMILES（可转换时）、Mol-JSON、重绘和 ChemDraw CDXML 导出。示例菜单改为框选裁剪。无需网站账号或 Node.js。模型和依赖需要单独安装。上传的图片仅在本机处理。

The bundled recognition workspace uses the website’s components. Crop replaces the hosted examples menu. Sign-in, quotas and hosted services are omitted. Images stay local. Predictions may differ from the website due to model and processing versions. Review all predictions.

## 安装与启动 / Install and run

在项目根目录使用 Python 3.10 或 3.11。首次安装需要联网。推荐使用独立虚拟环境。GPU 用户请先在该环境中安装适合设备的 CUDA 版 PyTorch 和匹配的 torchvision。macOS 默认使用 CPU。

From the repository root, create a virtual environment with Python 3.10 or 3.11. For CUDA, install matching PyTorch and torchvision in it first. The first download requires internet access.

Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install . -r local/requirements.txt
.\.venv\Scripts\python.exe local/start.py --download
```

macOS / Linux

```sh
python3 -m venv .venv
.venv/bin/python -m pip install . -r local/requirements.txt
.venv/bin/python local/start.py --download
```

再次启动可双击 Windows 的 `local/start.cmd` 或在 macOS / Linux 运行 `sh local/start.sh`。默认打开 http://127.0.0.1:18110/#recognize ，端口冲突时以终端输出为准。按 Ctrl+C 停止。仅在本机使用，请勿转发到公网。

Restart with the platform launcher above, or omit `--download`. Stop with Ctrl+C. The browser opens the loopback URL printed on startup. Use `--no-browser` for headless use. Check `/healthz` for device and detector status. Use `--device cpu` or `--device cuda` to override automatic selection. Keep the service local.

## 组图 / Multi-panel images

默认请先框选单个分子，再点识别。启用自动定位需要另行取得 [MolDetv2](https://huggingface.co/UniParser/MolDetv2) 使用授权并遵守其 CC BY-NC-SA 4.0 和 [Ultralytics](https://www.ultralytics.com/license) 的适用许可。请在上述环境中运行以下命令。后续启动保留 `--detect`，去掉 `--download` 即可。未启用检测时，整张输入会按单分子处理。

For optional multi-panel detection, check the licenses above before installing. Run with your virtual environment's Python. Keep `--detect` on subsequent launches. Without it, crop to one molecule before recognition.

```sh
python -m pip install "ultralytics>=8.3,<9"
python local/start.py --download --detect
```

离线部署可将 [AtomSeek 权重包](../docs/weights.md) 中的 atomseek.safetensors、inference.json、model.json 和 characters.json 放到项目根目录的 weights/。可选检测器文件名为 moldet_v2_yolo11n_640_general.pt。使用 `--weights DIRECTORY` 可指定其他路径。

Offline startup uses those files in weights/ or a directory supplied with `--weights`. The default AtomSeek revision is mol-json-q256-ema969312. MolDetv2 uses revision 88b3836ae4fe692dd2d4c123b4aa0d4a5039eb75. Neither model is distributed here. See the repository LICENSE and the third-party license files under web/.
