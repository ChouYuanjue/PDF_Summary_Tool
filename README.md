<p align="center"><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a></p>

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

<details>
<summary>Example YAML record</summary>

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

> [!TIP]
> Batch runs skip existing Markdown and YAML files independently. Use unique PDF filenames across subfolders. To compare OCR modes, move the previous Markdown aside first. To refresh a summary after editing, move its YAML file aside. The summary script always reads the top level of `./output/`, regardless of its directory argument.

PyMuPDF renders pages first. Poppler is only needed for the fallback renderer. For more options, run `python pdf_to_md.py --help`.

---

The OCR workflow draws on [NoUnique/vlm-ocr-pipeline](https://github.com/NoUnique/vlm-ocr-pipeline). Sample documents come from [Informal Notes on Mathematics](https://github.com/ChouYuanjue/Informal_Notes_on_Mathematics).
