<h1 align="center">PDF Summary Tool</h1>

<p align="center"><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center">
  <a href="requirements.txt"><img alt="Python CLI" src="https://img.shields.io/badge/Python-CLI-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white"></a>
  <a href="models/doclayout_yolo.py"><img alt="OCR DocLayout-YOLO" src="https://img.shields.io/badge/OCR-DocLayout--YOLO-337e76?style=flat-square"></a>
  <a href="pipeline/openai.py"><img alt="OpenRouter API" src="https://img.shields.io/badge/OpenRouter-API-67599d?style=flat-square&amp;logo=openrouter&amp;logoColor=white"></a>
  <a href="md_to_summary.py"><img alt="Output Markdown + YAML" src="https://img.shields.io/badge/Output-Markdown%20%2B%20YAML-ab5a26?style=flat-square"></a>
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/License-MIT-527261?style=flat-square"></a>
</p>

![PDF Summary Tool · Illustrative example of a math note converted to Markdown and YAML](docs/workflow.svg)

<p align="center"><strong>Turn a folder of PDFs into editable Markdown and a searchable collection of English summaries and keywords.</strong></p>

<p align="center">
  <a href="https://github.com/ChouYuanjue/Informal_Notes_on_Mathematics/tree/master/md_crop-region">Region OCR samples</a>　·　
  <a href="https://github.com/ChouYuanjue/Informal_Notes_on_Mathematics/tree/master/md_full-page">Full-page OCR samples</a>　·　
  <a href="LICENSE">MIT License</a>
</p>

## Two ways to read a page

A page of lecture notes might mix a proof, a diagram and a table. By default, DocLayout-YOLO locates regions so the vision model can process each part separately. If a diagram depends on annotations scattered across the page, try sending the whole page in one request.

| Mode | What the model sees | Compare on the same math notes |
| --- | --- | --- |
| Regions · default | Individual crops with prompts for [text](prompts/text_extraction.yaml), [tables](prompts/table_extraction.yaml) and [figures](prompts/figure_analysis.yaml) | [md_crop-region ↗](https://github.com/ChouYuanjue/Informal_Notes_on_Mathematics/tree/master/md_crop-region) |
| `--full-page` | One rendered image per page | [md_full-page ↗](https://github.com/ChouYuanjue/Informal_Notes_on_Mathematics/tree/master/md_full-page) |

## Quick start

Use a fresh Python 3.11 environment. The extra SDK provides the `google.genai` import used by the client.

```bash
git clone https://github.com/ChouYuanjue/PDF_Summary_Tool.git
cd PDF_Summary_Tool
python -m pip install -r requirements.txt google-genai
```

Create a local `.env` in the repository root with an [OpenRouter key](https://openrouter.ai/keys). The models receive page images for OCR and Markdown for summarization. Use documents you can share with the provider.

```dotenv
OPENROUTER_API_KEY=your_key_here
```

Put a PDF such as `series.pdf` in a new `papers/` folder. Run both stages from the repository root. Subfolders are scanned recursively.

```bash
python pdf_to_summary_pipeline.py ./papers --full-page
```

| File | Contents |
| --- | --- |
| `output/series.md` | Editable transcription. Check equations and captions here before indexing. |
| `yaml_output/series.yaml` | English summary and keywords, plus the source filename, processing time and model. |

## Review the transcription before summarizing

For a long document, preview a few pages first. Single-file mode writes to `papers/series/series.md`, separate from the batch output.

```bash
python pdf_to_md.py --file ./papers/series.pdf --pages 1,3,5 --dpi 300
```

For a collection, run the commands below separately. Pause after the first command to edit the Markdown in `output/`. The second command also works with Markdown you place there yourself.

```bash
python pdf_to_md.py --dir ./papers --model google/gemini-2.5-flash
python md_to_summary.py ./output
```

## How the pipeline works

[PDF extraction](pdf_to_md.py) and [summarization](md_to_summary.py) share a directory of Markdown files. The [batch runner](pdf_to_summary_pipeline.py) calls them in sequence. Keeping the transcription on disk lets you correct a formula or change the summary model without rendering the PDF or paying for OCR again.

**Page rendering and layout.** PyMuPDF renders the selected pages at 300 DPI by default. If rendering fails, the converter tries pdf2image with Poppler. In region mode, the [layout detector](models/doclayout_yolo.py) runs locally on CUDA when available, otherwise on CPU. Its first run may download weights from Hugging Face. The vision model receives the cropped regions, and the converter assembles their responses into page text. Full-page mode skips region detection.

**Summary and metadata.** The summary stage sends the Markdown through two prompts. One asks for the main findings and conclusions in English. The other extracts terms and methods, which the script splits into a keyword list. Each YAML record keeps the source filename (`document`), timestamp (`processed_at`) and model label (`model_used`) alongside `summary` and `keywords`.

## Extraction controls

These switches belong to [`pdf_to_md.py`](pdf_to_md.py). Run `python pdf_to_md.py --help` for the full list.

| Option | Effect |
| --- | --- |
| `--file` / `--dir` | Process one PDF beside its source or scan a directory recursively into `output/`. |
| `--max-pages` / `--page-range` / `--pages` | Limit the page count, select an inclusive range or choose individual pages. Page numbers start at 1. |
| `--dpi` | Set the rendering resolution. Higher values increase image size and memory use. |
| `--confidence` | Set the region detector threshold (default `0.5`). Lowering it admits more candidate regions. |
| `--full-page` | Send each page as one image, keeping surrounding annotations in view. |
| `--model` | Choose the OCR model. On the combined runner, this flag instead selects the SiliconFlow summary model. |
| `--no-cache` | Bypass image-result cache reads and writes for this run. |

## Resuming a batch

The batch runner checks output filenames before processing. The image cache is a separate check, so `--no-cache` alone will not replace existing files.

| Goal | What to keep or move |
| --- | --- |
| Resume an interrupted run | Keep both output directories. Each stage skips files it has already written. |
| Refresh a summary | Keep the Markdown and move the corresponding YAML aside. Run only the summary stage. |
| Compare OCR settings | Move the old Markdown and YAML aside. Use `--no-cache` when changing models or prompts. |

> **Directory scope.** Give PDFs distinct filenames across subfolders. Batch output uses the filename without its source directory. The summary script requires a directory argument but scans only the top level of `./output/`, including files from earlier runs.

---

The OCR workflow draws on [NoUnique/vlm-ocr-pipeline](https://github.com/NoUnique/vlm-ocr-pipeline). Sample documents come from [Informal Notes on Mathematics](https://github.com/ChouYuanjue/Informal_Notes_on_Mathematics).
