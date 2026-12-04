# Multilingual YouTube Comment Analysis

A Python project for exploring multilingual YouTube comments and preparing English-translated text for downstream sentiment, toxicity, and spam analysis. The repository contains the original datasets, translation checkpoints and outputs, language-detection/refinement scripts, a merge utility, and an exploratory notebook.  (The project is conducted on Python v3.14.7)

## Repository structure

The repository currently uses a directory literally named `data,` (with a comma). There is **no `data/` directory**.

```text
textproject/
├── data,/
│   ├── cyberbullying.csv
│   ├── youtube_comments.csv
│   ├── last_result/
│   │   └── youtube_finished.csv
│   └── processed/
│       ├── flores101_dataset.tar.gz
│       ├── second_translation.csv
│       ├── second_translation_checkpoint.csv
│       ├── second_translation_errors.log
│       ├── second_translation_lid_checkpoint.csv
│       ├── second_translation_lid_checkpoint.json
│       ├── youtube_comments_checkpoint.csv
│       └── youtube_comments_translated.csv
├── notebook/
│   └── text_analysis.ipynb
├── src/
│   ├── merge.py
│   ├── translation.py
│   └── translation_second.py
├── huggingface.md
├── requirements.txt
└── README.md
```

This tree reflects the files and folders currently present on the repository's `main` branch. Generated files may change as translation and refinement work continues.

## Project workflow

### 1. First-pass translation

The first-pass script is `src/translation.py`. It uses `facebook/m2m100_418M` to translate YouTube comments into English, validates language labels against FLORES-101, handles already-English comments, and saves progress to a checkpoint.

Expected input filenames:

- `youtube_comments.csv`
- `flores101_dataset.tar.gz`

The source CSV must contain `comment_text` and `language`.

Run the preflight check:

```bash
python src/translation.py --check-only
```

Run the translation:

```bash
python src/translation.py
```

Expected outputs:

- `youtube_comments_checkpoint.csv` — resumable first-pass progress.
- `youtube_comments_translated.csv` — first-pass output with translation and status columns.

### 2. Second-pass detection and refinement

The second-pass script is `src/translation_second.py`. It examines the first-pass result for comments that may still contain untranslated, romanized, or mixed-language text.

It uses:

- MixLID for multilingual token-level language identification.
- Indic Chat LID models for additional language identification.
- Indic Chat MT for supported Indic-language translation.
- NLLB-200 by default for other supported languages, with M2M100 available as an alternative backend.

Run a preflight check:

```bash
python src/translation_second.py --check-only
```

Run detection only:

```bash
python src/translation_second.py --detect-only --sample-size 200
```

Run the second-pass translation:

```bash
python src/translation_second.py
```

Useful options:

- `--sample-size N` — process only the first N rows for a test run.
- `--batch-size N` — set the generation mini-batch size.
- `--num-beams N` — set the decoding beam count.
- `--non-indic-backend nllb|m2m100` — select the non-Indic translation backend.
- `--local-files-only` — load models only from the local Hugging Face cache.

Expected outputs:

- `second_translation_lid_checkpoint.csv` and `second_translation_lid_checkpoint.json` — language-identification checkpoint and manifest.
- `second_translation_checkpoint.csv` — resumable second-pass translation checkpoint.
- `second_translation.csv` — second-pass results.
- `second_translation_errors.log` — processing and translation error log.

### 3. Merge the translation results

The merge utility is `src/merge.py`. It combines the first- and second-pass outputs after validating row alignment.

Translation priority:

1. A valid second-pass translation.
2. The first-pass translation when the second pass has no usable result.
3. The original comment text as a fallback.

The output retains the source dataset's column order and metadata. The original `comment_text` column is renamed to `comment_text_translated`.

Validate the inputs without writing a file:

```bash
python src/merge.py --check-only
```

Create the merged output:

```bash
python src/merge.py
```

The default output filename is `youtube_finished.csv`. A different filename can be supplied:

```bash
python src/merge.py --output my_finished_dataset.csv
```

The merge requires:

- `youtube_comments.csv` — original source data and schema.
- `youtube_comments_translated.csv` — first-pass output.
- `second_translation.csv` — second-pass output.

Before merging, the script checks `source_row_index`, `comment_id`, and `comment_text` to prevent translations from being applied to the wrong source rows.

## Important: current data-path configuration

The directory shown in this repository is named `data,`, not `data/`.

At present, `src/translation.py` defines `find_data_file()` to search only these locations:

- `data/<filename>`
- `data,/<filename>`

It does not search inside `data,/processed/` or `data,/last_result/`.

Consequently, although the repository currently stores the FLORES archive and several generated CSV files inside `data,/processed/`, the scripts will not automatically discover those nested files by filename. The first-pass script also expects the FLORES archive to be discoverable by `find_data_file()`. The second-pass and merge scripts use the same helper to locate their inputs.

**Do not assume that the scripts can run against the current nested layout without adjusting their path resolution or placing the required inputs in a searched location.** The directory tree above documents the actual repository; it does not imply that every script's file lookup has already been adapted to it.

## Analysis notebook

The notebook is `notebook/text_analysis.ipynb`. It currently reads `cyberbullying.csv` and `youtube_comments.csv` by filename. Run it with the repository root as the working directory and ensure the notebook's paths point to the actual files under `data,/`.

For example:

```python
import pandas as pd

cyberbullying = pd.read_csv("data,/cyberbullying.csv")
youtube_comments = pd.read_csv("data,/youtube_comments.csv")
```

## Setup

Clone the repository:

```bash
git clone https://github.com/stagesoflife1903-cmd/textproject.git
cd textproject
```

Create a virtual environment.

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

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use a Python version compatible with the packages listed in `requirements.txt`.

## Hugging Face authentication

The project downloads models from Hugging Face. Public models generally do not require a token. If a model or download requires authentication, create a Hugging Face read token and set it as an environment variable.

**Git Bash**

```bash
export HF_TOKEN="your_read_token"
```

**PowerShell**

```powershell
$env:HF_TOKEN = "your_read_token"
```

Do not hard-code tokens or commit credentials to GitHub. See [huggingface.md](huggingface.md) for the repository's additional Hugging Face notes.

## Data and version control

The `data,/` directory contains source data and generated processing artifacts. Check file sizes and licensing before committing or sharing datasets. Avoid committing credentials, local model caches, virtual environments, and unnecessary temporary files.

Review changes before committing:

```bash
git status
git diff --stat
```

Example commit workflow:

```bash
git add README.md src/ notebook/ requirements.txt huggingface.md
git commit -m "Update project documentation"
git pull --rebase origin main
git push origin main
```

## Notes

- Run project commands from the repository root.
- Keep `data,/youtube_comments.csv` unchanged as the original source dataset.
- Retain checkpoints until the corresponding stage has completed and its output has been validated.
- A completed model translation is not necessarily a perfect translation. Review ambiguous, romanized, code-switched, or otherwise uncertain comments before downstream analysis.
                                                                                        
