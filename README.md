# Multilingual YouTube Comment Analysis

A Python project for exploring YouTube comments and preparing multilingual text for downstream sentiment, toxicity, and spam analysis. The repository includes a first-pass machine-translation pipeline, a second-pass language-detection/refinement pipeline, a merge utility, and an exploratory Jupyter notebook.

## Repository structure

```text
textproject/
├── data/
│   ├── first_translation/
│   │   ├── checkpoints/
│   │   └── translated/
│   └── refined/
│       ├── processing/
│       ├── refined.csv
│       └── manual_reviews/
├── notebook/
│   └── text_analysis.ipynb
├── src/
│   ├── translation.py
│   ├── translation_second.py
│   └── merge.py
├── requirements.txt
└── README.md
```

The `data/` directory is intended for local datasets and generated translation files. Large datasets, model caches, checkpoints, logs, and manual-review files should not be committed unless there is a specific reason to share them.

> **Important — current path behavior:** the translation scripts currently locate their input CSV files directly inside `data/` (or the legacy `data,/` directory), and write their outputs beside those inputs. They do not yet resolve the nested `first_translation/` and `refined/` folders shown above automatically. Until the scripts are updated to use the nested layout, place the active input files directly in `data/`. Do not assume that moving files into the subfolders alone will keep the commands working.

## Project workflow

### 1. First-pass translation

`src/translation.py` translates comments to English using `facebook/m2m100_418M`. It validates language labels against the supplied FLORES-101 archive, handles already-English comments, and saves progress to a checkpoint so interrupted work can be resumed.

Required input files:

- `youtube_comments.csv`
- `flores101_dataset.tar.gz`

The source CSV must include at least `comment_text` and `language`.

Run a preflight check:

```bash
python src/translation.py --check-only
```

Run the translation:

```bash
python src/translation.py
```

Generated files (in the same directory as the input CSV):

- `youtube_comments_checkpoint.csv` — resumable first-pass progress.
- `youtube_comments_translated.csv` — first-pass output, including translation metadata and status columns.

The script synchronizes an existing checkpoint against the source rows before resuming. Keep the original source CSV unchanged while a run is in progress.

### 2. Second-pass detection and refinement

`src/translation_second.py` examines the first-pass output for comments that may still contain untranslated, romanized, or mixed-language text. It uses MixLID and Indic Chat language-identification models, then routes detected rows to the configured translation backend. The default non-Indic backend is NLLB-200.

Check that the required model files are already available locally:

```bash
python src/translation_second.py --check-only
```

Run detection only (optional sample):

```bash
python src/translation_second.py --detect-only --sample-size 200
```

Run the complete second pass:

```bash
python src/translation_second.py
```

Useful options:

- `--sample-size N` — process only the first N input rows for a test run.
- `--batch-size N` — set the generation mini-batch size.
- `--num-beams N` — set the decoding beam count.
- `--non-indic-backend nllb|m2m100` — choose the non-Indic translation backend.
- `--local-files-only` — require model files to be present in the local Hugging Face cache.

Generated files (beside `youtube_comments_translated.csv`):

- `second_translation_lid_checkpoint.csv` and its JSON manifest — cached language-identification progress.
- `second_translation_checkpoint.csv` — resumable second-pass translation progress.
- `second_translation.csv` — completed second-pass result.
- `second_translation_errors.log` — processing and translation errors.

A sample run uses filenames with the `_sampleN` suffix. Do not use sample outputs as full-dataset inputs to the final merge.

### 3. Merge the translation passes

`src/merge.py` validates row alignment and combines the first- and second-pass outputs. It preserves the source dataset's column order and metadata, replacing `comment_text` with `comment_text_translated`. A valid second-pass translation takes priority, followed by the first-pass translation; the original comment is used as a fallback when no usable translation exists.

Check inputs without writing an output:

```bash
python src/merge.py --check-only
```

Create the merged dataset:

```bash
python src/merge.py
```

By default, the output is `youtube_finished.csv`. To choose another filename:

```bash
python src/merge.py --output my_finished_dataset.csv
```

The merge expects these files in the active data directory:

- `youtube_comments.csv` — authoritative source schema and row order.
- `youtube_comments_translated.csv` — first-pass result.
- `second_translation.csv` — second-pass result.

The merge validates `source_row_index`, `comment_id`, and `comment_text` before applying second-pass translations. A mismatch stops the merge rather than silently joining unrelated rows.

## Analysis notebook

Open `notebook/text_analysis.ipynb` in Jupyter or VS Code.

Start Jupyter from the repository root:

```bash
jupyter notebook
```

The notebook currently loads `cyberbullying.csv` and `youtube_comments.csv` by filename. Make sure its working directory and dataset paths match where the files are stored. If the datasets are in `data/`, update the notebook paths to include that directory, for example:

```python
import pandas as pd

cyberbullying = pd.read_csv("data/cyberbullying.csv")
youtube_comments = pd.read_csv("data/youtube_comments.csv")
```

## Setup

### Requirements

- Git
- Python version compatible with the pinned packages in `requirements.txt`
- Visual Studio Code or another Python IDE
- Jupyter support for running the notebook
- Internet access for downloading Hugging Face models (unless all required models are already cached)

Clone the repository:

```bash
git clone https://github.com/stagesoflife1903-cmd/textproject.git
cd textproject
```

Create and activate a virtual environment.

**Windows — Git Bash**

```bash
python -m venv .venv
source .venv/Scripts/activate
```

**Windows — PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Hugging Face access

The scripts use models hosted on Hugging Face. Most public model downloads do not require a token. Configure a read token only if Hugging Face reports that authentication or access approval is required.

**Git Bash**

```bash
export HF_TOKEN="your_read_token"
```

**PowerShell**

```powershell
$env:HF_TOKEN = "your_read_token"
```

Never hard-code a token in source files or commit it to the repository.

## Data and Git hygiene

Keep the following out of Git unless intentionally publishing a small, permitted sample:

- Raw or processed datasets, especially large CSV files.
- Translation checkpoints and intermediate outputs.
- Model caches and virtual environments.
- Logs, temporary files, and manual-review working files.
- API tokens, credentials, and other secrets.

GitHub blocks individual files larger than 100 MB. Use an appropriate external storage location or Git LFS when sharing large files is necessary.

Check what will be committed:

```bash
git status
git diff --stat
```

Stage only the files that should be version-controlled:

```bash
git add README.md src/ notebook/ requirements.txt
git commit -m "Update project documentation"
git pull --rebase origin main
git push origin main
```

## Notes

- Run commands from the repository root unless stated otherwise.
- Preserve the original `youtube_comments.csv`; it is the source of truth for row order and metadata.
- Keep checkpoint files until the corresponding processing stage has completed and its output has been validated.
- The second pass is a refinement step, not a guarantee that every comment is perfectly translated. Review ambiguous, romanized, code-switched, or low-confidence text before using the data for downstream modeling.
