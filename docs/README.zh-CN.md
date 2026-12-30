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

<p align="center"><a href="../README.md">English</a> · <a href="https://huggingface.co/Lanva/AtomSeek">Hugging Face</a> · <a href="weights.md">模型权重</a> · <a href="../LICENSE">代码许可</a></p>

AtomSeek 使用 Swin-B 将单个分子结构图片识别为带坐标的 Mol-JSON，
并对可表示的结构输出 SMILES。训练、微调和推理使用同一份模型实现。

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
