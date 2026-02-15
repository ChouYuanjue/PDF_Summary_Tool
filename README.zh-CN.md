<h1 align="center">PDF Summary Tool</h1>

<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>

<p align="center">
  <a href="requirements.txt"><img alt="Python CLI" src="https://img.shields.io/badge/Python-CLI-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white"></a>
  <a href="models/doclayout_yolo.py"><img alt="OCR DocLayout-YOLO" src="https://img.shields.io/badge/OCR-DocLayout--YOLO-337e76?style=flat-square"></a>
  <a href="pipeline/openai.py"><img alt="OpenRouter API" src="https://img.shields.io/badge/OpenRouter-API-67599d?style=flat-square&amp;logo=openrouter&amp;logoColor=white"></a>
  <a href="md_to_summary.py"><img alt="Output Markdown + YAML" src="https://img.shields.io/badge/Output-Markdown%20%2B%20YAML-ab5a26?style=flat-square"></a>
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/License-MIT-527261?style=flat-square"></a>
</p>

![PDF Summary Tool · 数学笔记转为 Markdown 和 YAML 的示意图](docs/workflow.svg)

<p align="center"><strong>批量将 PDF 转成可编辑的 Markdown，为每篇文档生成英文摘要和关键词，方便检索。</strong></p>

<p align="center">
  <a href="https://github.com/ChouYuanjue/Informal_Notes_on_Mathematics/tree/master/md_crop-region">分区识别样例</a>　·　
  <a href="https://github.com/ChouYuanjue/Informal_Notes_on_Mathematics/tree/master/md_full-page">整页识别样例</a>　·　
  <a href="LICENSE">MIT License</a>
</p>

## 两种页面识别方式

一页讲义里可能同时有证明、插图和表格。默认模式先用 DocLayout-YOLO 定位各个区域，再交给视觉模型分别处理。如果图中的标注散落在页面各处，可以把整页一次交给模型，保留图文之间的位置关系。

| 模式 | 模型输入 | 同一批数学笔记的实际输出 |
| --- | --- | --- |
| 分区 · 默认 | 按区域裁剪，分别使用[正文](prompts/text_extraction.yaml)、[表格](prompts/table_extraction.yaml)和[插图](prompts/figure_analysis.yaml)提示词 | [md_crop-region ↗](https://github.com/ChouYuanjue/Informal_Notes_on_Mathematics/tree/master/md_crop-region) |
| `--full-page` | 每页一张完整图像 | [md_full-page ↗](https://github.com/ChouYuanjue/Informal_Notes_on_Mathematics/tree/master/md_full-page) |

## 快速开始

建议使用独立的 Python 3.11 环境。额外安装的 SDK 提供客户端依赖的 `google.genai` 模块。

```bash
git clone https://github.com/ChouYuanjue/PDF_Summary_Tool.git
cd PDF_Summary_Tool
python -m pip install -r requirements.txt google-genai
```

在仓库根目录新建本地 `.env`，填入 [OpenRouter 密钥](https://openrouter.ai/keys)。识别时会向模型服务发送页面图像，摘要阶段会发送 Markdown 正文，请选用允许外发的文档。

```dotenv
OPENROUTER_API_KEY=your_key_here
```

新建 `papers/` 目录，放入一份 PDF，例如 `series.pdf`。在仓库根目录执行以下命令，程序会递归扫描子目录并完成两个阶段。

```bash
python pdf_to_summary_pipeline.py ./papers --full-page
```

| 输出文件 | 内容 |
| --- | --- |
| `output/series.md` | 可编辑的识别正文，可在生成摘要前校对公式和图注。 |
| `yaml_output/series.yaml` | 英文摘要、关键词，以及来源文件名、处理时间和模型信息。 |

## 先校对，再生成摘要

长文档可以先抽几页试读。单文件模式会写入 `papers/series/series.md`，与批处理目录分开。

```bash
python pdf_to_md.py --file ./papers/series.pdf --pages 1,3,5 --dpi 300
```

处理整批文档时，分两次执行下面的命令。第一步结束后，打开 `output/` 校对正文，再执行第二步。已有的 Markdown 也可以直接放进该目录，从第二步开始。

```bash
python pdf_to_md.py --dir ./papers --model google/gemini-2.5-flash
python md_to_summary.py ./output
```

## 处理流程

[PDF 识别](pdf_to_md.py)与[摘要提取](md_to_summary.py)通过磁盘上的 Markdown 文件衔接，[批处理脚本](pdf_to_summary_pipeline.py)按顺序调用这两个阶段。正文保留下来后，校正公式或更换摘要模型都只需重跑摘要阶段，省去重复渲染和识别的开销。

**页面渲染与版面分析**　程序默认用 PyMuPDF 以 300 DPI 渲染所选页面，失败后才尝试通过 pdf2image 调用 Poppler。分区模式下，[版面检测器](models/doclayout_yolo.py)在本地运行，优先使用 CUDA，也支持 CPU。首次运行可能从 Hugging Face 下载权重。程序将裁剪后的区域发给视觉模型，再把各部分识别结果合并成页面正文。整页模式跳过区域检测。

**摘要与元数据**　摘要阶段会对同一份 Markdown 分别发起两次请求。第一次提炼主要发现和结论，生成英文摘要。第二次提取术语和方法，程序再将返回内容拆成关键词列表。每份 YAML 除了 `summary` 和 `keywords`，还记录源文件名 `document`、处理时间 `processed_at` 和模型标识 `model_used`。

## 识别参数

下表适用于 [`pdf_to_md.py`](pdf_to_md.py)，完整参数可通过 `python pdf_to_md.py --help` 查看。

| 参数 | 作用 |
| --- | --- |
| `--file` / `--dir` | 单文件结果写到源文件旁的同名目录，递归批处理结果统一写入 `output/`。 |
| `--max-pages` / `--page-range` / `--pages` | 限制页数、选择包含首尾的连续页段，或指定离散页码。页码从 1 开始。 |
| `--dpi` | 控制渲染分辨率。提高分辨率会增加图像体积和内存占用。 |
| `--confidence` | 设置版面检测阈值，默认 `0.5`。调低阈值可保留更多候选区域。 |
| `--full-page` | 将每页作为一张图发送，保留周围的标注。 |
| `--model` | 在识别脚本中选择 OCR 模型。在一键批处理脚本中，该参数选择 SiliconFlow 的摘要模型。 |
| `--no-cache` | 本次运行跳过图像识别缓存的读取和写入。 |

## 中断续跑与结果更新

批处理会先检查目标文件是否存在。图像缓存是另一层检查，因此单独使用 `--no-cache` 无法覆盖已有文件。

| 目标 | 文件处理方式 |
| --- | --- |
| 中断后继续 | 保留两个输出目录。每个阶段都会跳过已写出的同名文件。 |
| 更新摘要 | 保留 Markdown，移走对应的 YAML，单独运行摘要脚本。 |
| 比较识别设置 | 移走旧的 Markdown 和 YAML。更换模型或提示词时加上 `--no-cache`。 |

> **目录范围**　批处理输出只保留文件名，不保留原目录层级。不同子目录下的 PDF 请使用不同文件名。摘要脚本虽然要求传入目录参数，实际只扫描 `./output/` 顶层，也会读到之前批次留下的 Markdown。

---

OCR 流程参考了 [NoUnique/vlm-ocr-pipeline](https://github.com/NoUnique/vlm-ocr-pipeline)。示例文档来自 [Informal Notes on Mathematics](https://github.com/ChouYuanjue/Informal_Notes_on_Mathematics)。
