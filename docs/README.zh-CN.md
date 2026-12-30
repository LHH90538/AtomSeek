<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/atomseek-dark.svg">
    <img src="assets/atomseek-light.svg" width="420" alt="AtomSeek">
  </picture>
</p>

<p align="center"><strong>化学结构图识别</strong></p>

<p align="center">
  <a href="https://huggingface.co/docs/transformers/model_doc/swin"><img alt="Hugging Face Transformers" src="https://img.shields.io/badge/Hugging%20Face-Transformers-FFD45E?logo=huggingface&amp;logoColor=FFD45E&amp;labelColor=24344E&amp;style=flat"></a>
  <a href="../src/atomseek/resources/model.json"><img alt="103,952,941 parameters" src="https://img.shields.io/badge/Parameters-0.1B-2855D9?labelColor=24344E&amp;style=flat"></a>
  <a href="../LICENSE"><img alt="Code: Non-Commercial Share-Alike" src="https://img.shields.io/badge/Code-Non--Commercial%20Share--Alike-087E78?labelColor=24344E&amp;style=flat"></a>
</p>

<p align="center"><a href="https://app.atomseek.top/"><strong>官网</strong></a> · <a href="https://app.atomseek.top/#recognize"><strong>在线识别</strong></a> · <a href="https://app.atomseek.top/demo/atomseek-zh.mp4?v=638-outputs">观看介绍视频（35 秒）</a> · <a href="https://app.atomseek.top/#setup">定制部署提示词</a></p>

<p align="center"><a href="../README.md">English</a> · <a href="https://huggingface.co/Lanva/AtomSeek">Hugging Face</a> · <a href="weights.md">模型权重</a> · <a href="../LICENSE">代码许可</a></p>

AtomSeek 使用 Swin-B 将单个分子结构图片识别为带坐标的 Mol-JSON，
并对可表示的结构输出 SMILES。训练、微调和推理使用同一份模型实现。

<p align="center">
  <a href="https://app.atomseek.top/demo/atomseek-zh.mp4?v=638-outputs"><img src="assets/atomseek-demo-zh.webp" width="800" alt="AtomSeek 官网演示，定位组图中的分子、保留布局与手性、导出 SMILES 和 Mol-JSON 并粘贴到 ChemDraw"></a>
</p>

视频展示官网工作台。公开仓库提供单分子识别、重绘和导出组件。完整工作台和组图检测器需要另行提供。

## 用 AI 在本地部署 AtomSeek

将下面的提示词复制给能操作本机的 AI 助手。也可以在[官网选择系统、推理设备和启动方式](https://app.atomseek.top/#setup)。

<details>
<summary>展开并复制部署提示词</summary>

```text
请在本机部署 AtomSeek，完成后在浏览器打开识别页。参考 https://app.atomseek.top/#recognize ，图片和推理都留在本机。

1. 检查操作系统、Python 3.10+、硬件和现有项目。缺少源码时克隆 https://github.com/LHH90538/AtomSeek 。在独立虚拟环境中按 README 安装。优先使用可用的 CUDA，否则用 CPU。
2. 从 https://huggingface.co/Lanva/AtomSeek 下载 mol-json-q256-ema969312 版本，保留配套的权重、配置和字符表。先用一张单分子图测试 atomseek predict。
3. 若已有完整工作台，按其文档启动前后端，保留原版识别界面。若只有公开仓库，请用 Predictor 和 browser/ 下的渲染器搭建本地识别页，复用已加载的模型。支持上传、粘贴、原图与重绘对比、Mol-JSON、可转换时的 SMILES 和 ChemDraw CDXML 导出。
4. 检查是否已安装兼容的组图检测器和授权权重。有则逐框识别并允许切换分子。缺少时提供手动裁剪并说明还需哪些组件。
5. 仅监听 127.0.0.1，优先用 18110 端口。服务就绪后打开 http://127.0.0.1:18110/#recognize ，若端口冲突请同步更新地址。测试单分子和组图，报告实际设备、可用功能、限制和启停命令，并创建一键启动入口。无法直接操作时请给出分步命令。
```

</details>

## 安装与推理

从 [Hugging Face](https://huggingface.co/Lanva/AtomSeek) 下载公开的 Q256 EMA 969312 权重、字符表及配套配置，无需登录。
在 Python 3.10 或更高版本的虚拟环境中运行以下命令。请将 molecule.png 替换为单个分子的结构图路径。

```bash
git clone https://github.com/LHH90538/AtomSeek.git
cd AtomSeek
python -m pip install -e .
python -m pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('Lanva/AtomSeek', revision='mol-json-q256-ema969312', local_dir='weights', token=False)"
atomseek predict molecule.png --weights weights/atomseek.safetensors --config weights/inference.json --output prediction.json
```

默认模型在 384 像素输入上使用 256 个热图引导 Query，最多支持 256 个节点。
推理结果中的 `mol_json` 为后处理后的分子图，`raw_mol_json` 为原始预测图。详见 [Mol-JSON 格式](data-format.md)。
旧版 EMA 814004 推理请加 `--config configs/inference-ema814004.json`。CPU 推理增加 `--device cpu`。
`configs/train-drug5.json` 提供 Drug-5 占 5%、ChemDraw 占 20% 的训练采样示例。
输入应为单个分子裁剪图，多分子页面检测由上层应用负责。

## 训练与评估

```bash
atomseek prepare --train data/train.jsonl --valid data/valid.jsonl --output data/prepared
atomseek train --config configs/train.json --dry-run
atomseek train --config configs/train.json
```

先修改配置中的数据路径、设备、批量大小和训练时长。`initial_weights: null`
表示随机初始化，微调需要明确提供兼容权重；完整续训通过 `--resume` 恢复优化器、
随机数和采样状态。[训练说明](training.md)、[数据格式](data-format.md)和
[推理说明](inference.md)给出了完整操作方法。

## 许可

采用 [AtomSeek 非商业源码共享许可](../LICENSE)：允许非商业使用、修改、
发布改进版；分发或公开部署衍生版本时须提供相应源码并沿用相同许可。
商业使用需要单独书面授权。这属于源码可用许可，不是 MIT，也不属于
OSI 定义的开源许可。权重、数据集和第三方依赖的授权分别处理。
