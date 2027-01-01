<p align="center">
  <a href="https://app.atomseek.top/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/atomseek-dark.svg">
    <img src="assets/atomseek-light.svg" width="420" alt="AtomSeek">
  </picture>
  </a>
</p>

<p align="center"><strong>化学结构图识别</strong></p>

<p align="center">
  <a href="https://huggingface.co/docs/transformers/model_doc/swin"><img alt="Hugging Face Transformers" src="https://img.shields.io/badge/Hugging%20Face-Transformers-FFD45E?logo=huggingface&amp;logoColor=FFD45E&amp;labelColor=24344E&amp;style=flat"></a>
  <a href="../src/atomseek/resources/model.json"><img alt="103,952,941 parameters" src="https://img.shields.io/badge/Parameters-0.1B-2855D9?labelColor=24344E&amp;style=flat"></a>
  <a href="../LICENSE"><img alt="Code: Non-Commercial Share-Alike" src="https://img.shields.io/badge/Code-Non--Commercial%20Share--Alike-087E78?labelColor=24344E&amp;style=flat"></a>
</p>

<h2 align="center"><a href="https://app.atomseek.top/">app.atomseek.top</a> &nbsp;·&nbsp; <a href="https://app.atomseek.top/#recognize">在线识别 →</a></h2>

<p align="center"><a href="../README.md">English</a> · <a href="#基准测试">基准测试</a> · <a href="https://huggingface.co/Lanva/AtomSeek">Hugging Face</a> · <a href="weights.md">模型权重</a> · <a href="../LICENSE">代码许可</a></p>

AtomSeek 使用 Swin-B 将单个分子结构图片识别为带坐标的 Mol-JSON，
并对可表示的结构输出 SMILES。训练、微调和推理使用同一份模型实现。

<p align="center">
  <a href="https://app.atomseek.top/demo/atomseek-zh.mp4?v=638-outputs"><img src="assets/atomseek-demo-zh.webp" width="800" alt="AtomSeek 官网演示，定位组图中的分子、保留布局与手性、导出 SMILES 和 Mol-JSON 并粘贴到 ChemDraw"></a>
</p>

[本地工作台](../local/README.md) 已包含视频中的识别界面。模型权重与可选的组图检测器需要单独安装。

## 用 AI 在本地部署 AtomSeek

将下面的提示词复制给能操作本机的 AI 助手。也可以在[官网选择系统、推理设备和启动方式](https://app.atomseek.top/#setup)。

<details>
<summary>展开并复制部署提示词</summary>

```text
请在本机上部署 https://github.com/LHH90538/AtomSeek 自带的本地识别工作台。检查 local/start.py 和 local/web/index.html。如缺失，请在新目录获取最新版或报告缺失文件。禁止自行搭建替代界面，禁止上传图片到远程服务。
按 local/README.md 创建 Python 3.10 或 3.11 虚拟环境，执行 python -m pip install . -r local/requirements.txt。首次下载模型时执行 python local/start.py --download，已有匹配权重则省略 --download。
如有授权并需要组图自动定位，按说明安装 ultralytics，首次下载及后续启动均加 --detect。否则说明单分子模式，指导用“框选裁剪”处理组图。无需私有 Lab 服务。
仅监听 127.0.0.1。确认 /healthz 返回 workspace 为 atomseek-local 且 ready 为 true，打开终端输出的 /#recognize 地址。验证单分子、SMILES、Mol-JSON、重绘及 CDXML。启用检测时再验证组图切换。报告实际设备、网址、限制和启停方式。
请创建一键启动入口。
```

</details>

## 基准测试

在 **8 个数据集的 19,880 张图片**中，AtomSeek（EMA 979055）在 **6 个数据集**上准确率最高。
COMO 在 CLEF 和 USPTO-10K 上排名第一。[本地部署](weights.md)默认下载的权重为 EMA 969312。

![六种模型在八个数据集上的准确率（%）。AtomSeek 在 Indigo、ACS、Drug 和三个 Wild 子集上排名第一。](benchmarks/accuracy-ema979055.png)

每列**粗体**表示最高分，下划线表示第二高的不同分数，排名按显示前的精度计算。[下载完整数据](benchmarks/accuracy-ema979055.csv)
主指标保留原子手性，忽略 E/Z。三个 Wild 子集共 2,392 张图片，采用 MolRecBench 官方评分程序。

<details>
<summary>查看 2027 年 1 月 1 日的官网数据及差异</summary>

[官网](https://app.atomseek.top/#benchmark)的 AtomSeek 数据有三项与上表不同，分别为 Drug（96.9%）、Wild-A（95.7%）和 Wild-C（62.8%）。
官网未标明该表使用的权重版本。[下载官网准确率表](benchmarks/accuracy-website.csv)

![官网列出的六种模型准确率及各数据集样本量](benchmarks/site.png)

</details>

### Diverse-1000

在 [Diverse-1000](https://huggingface.co/Lanva/AtomSeek/blob/main/datasets/Diverse-1000.zip) 上，
[官网测试](https://app.atomseek.top/#benchmark)中 AtomSeek 的准确率为 **94.4%**，节点误差为 **1.68 像素**。
GPT-6.3 Astra 准确率最高，达到 95.9%。

![AtomSeek 与八个大模型的准确率、节点误差、速度和费用对比](benchmarks/diverse.png)

AtomSeek 在 NVIDIA RTX 4090 上的速度为 **3,020 张/分钟**。大模型均使用 8 并发，DeepSeek 的推理强度为 high，其余为 medium。
费用栏的斜杠表示未报告费用。[下载对比数据](benchmarks/diverse-1000.csv)

<details>
<summary>查看五组识别结果与错误标注</summary>

每行左侧为输入图片，右侧为四个模型预测结果的重绘示意。红框标出了重复单元、Fmoc 连接方式、环标签、连接位置和彩色占位符等识别错误。
[在线对比](https://app.atomseek.top/#recognition-examples)

![AtomSeek、GPT-6.1 Sol、Claude Sonnet 5.6 和 Gemini 4 Hydrogen 的五组识别实例](benchmarks/examples.png)

</details>

### Mol-JSON 与人工标注来源

<details>
<summary>查看 Mol-JSON 与其他五种格式对特殊结构的表示能力</summary>

在[这四个示例](https://app.atomseek.top/#format-comparison)中，勾号表示该格式可以保留图中标出的特征。
[查看 Mol-JSON 数据格式](data-format.md)

![六种格式对不定位基团、彩色占位符、Ar 或 Het 环标签和特殊键的表示能力](benchmarks/formats.png)

</details>

人工标注的文献来自多本期刊。统计的 12 本期刊中，前六本共提供 **3,039 篇论文**，占 **96.2%**。
热图按论文篇数统计，一篇论文可包含多个分子结构。[下载分时段统计](benchmarks/journals.csv) · [官网热图](https://app.atomseek.top/#sources)

![人工标注文献的期刊和年份分布，其中 Organic Letters 741 篇，The Journal of Organic Chemistry 720 篇。](benchmarks/journals.png)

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
