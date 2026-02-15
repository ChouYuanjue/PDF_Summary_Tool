<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>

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

<details>
<summary>YAML 记录示例</summary>

```yaml
document: series.md
processed_at: "2026-02-15 14:30:00"
model_used: deepseek/deepseek-chat-v3.1
summary: >
  The geometric series converges to 1/(1-r) when |r| is less than one.
keywords:
  - geometric series
  - convergence
```

</details>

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

> [!TIP]
> 批处理会分别跳过已有的 Markdown 和 YAML。不同子目录下的 PDF 请使用不同文件名。比较两种识别模式前，先移走旧的 Markdown。修改正文后要重新生成摘要，先移走对应的 YAML。摘要脚本虽然要求传入目录参数，实际只读取当前工作目录下 `output/` 的顶层文件。

默认使用 PyMuPDF 渲染页面，只有备用渲染方式需要 Poppler。更多参数可通过 `python pdf_to_md.py --help` 查看。

---

OCR 流程参考了 [NoUnique/vlm-ocr-pipeline](https://github.com/NoUnique/vlm-ocr-pipeline)。示例文档来自 [Informal Notes on Mathematics](https://github.com/ChouYuanjue/Informal_Notes_on_Mathematics)。
