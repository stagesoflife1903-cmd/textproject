# Hugging Face Setup and Translation Pipeline Guide

This document explains how to configure Hugging Face access, prepare the Python environment, and run the translation scripts in this repository.

The project uses public Hugging Face models. **A Hugging Face access token is usually not required** to download public models. Create and configure a token only when authentication is requested or a model requires permission.

## 1. Project files and data layout

The repository uses a directory named `data,` (including the comma). It does not contain a `data/` directory.

Relevant files currently tracked on GitHub:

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
├── src/
│   ├── merge.py
│   ├── translation.py
│   └── translation_second.py
├── requirements.txt
└── huggingface.md
```

## 2. Prerequisites

- Git
- Python compatible with the packages pinned in `requirements.txt`
- VS Code or another Python IDE
- Internet access for downloading Hugging Face models (unless the models are already cached locally)

Clone the repository and open its root directory:

```bash
git clone https://github.com/stagesoflife1903-cmd/textproject.git
cd textproject
```

## 3. Create the Python environment

Create a virtual environment from the repository root:

```bash
python -m venv .venv
```

Activate it using the command for your terminal.

**Windows — Git Bash**

```bash
source .venv/Scripts/activate
```

**Windows — PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check that Python and pip point to the active environment:

```bash
python --version
python -m pip --version
```

## 4. Configure Hugging Face authentication (only if needed)

### 4.1. Create a read token

1. Open the [Hugging Face token settings](https://huggingface.co/settings/tokens).
2. Sign in to your Hugging Face account.
3. Create a token with **Read** permission.
4. Copy the token and store it securely.

Do not commit the token, paste it into source code, or share it publicly.

### 4.2. Sign in with the Hugging Face CLI

With the virtual environment activated, run:

```bash
hf auth login
```

Paste the token when prompted. Verify the login:

```bash
hf auth whoami
```

If the `hf` command is unavailable, confirm that `huggingface_hub` is installed in the active environment. You can also configure the token through the `HF_TOKEN` environment variable instead.

**Git Bash**

```bash
export HF_TOKEN="your_read_token"
```

**PowerShell**

```powershell
$env:HF_TOKEN = "your_read_token"
```

The first-pass script checks the `HF_TOKEN` environment variable and then the token saved by the Hugging Face CLI. If neither exists, it can still access public models that do not require authentication.

## 5. Translation scripts

Run all commands from the repository root.

### 5.1. First pass — M2M100

The first-pass script is `src/translation.py`. It uses `facebook/m2m100_418M` to translate comments into English and saves resumable progress.

Run the preflight check first:

```bash
python src/translation.py --check-only
```

The preflight checks the input files and Hugging Face model access without downloading the translation model or changing CSV files.

Start translation:

```bash
python src/translation.py
```

Expected output filenames:

- `youtube_comments_checkpoint.csv`
- `youtube_comments_translated.csv`

The script uses the original `youtube_comments.csv` as its source. Keep that source file unchanged while a translation run is in progress.

### 5.2. Second pass — language identification and refinement

The second-pass script is `src/translation_second.py`. It identifies comments that may still contain untranslated, romanized, or mixed-language text. The pipeline uses MixLID and Indic Chat language-identification models, with Indic Chat MT and a configurable non-Indic translation backend. NLLB-200 is the default non-Indic backend; M2M100 can also be selected.

Check the required files and local model availability:

```bash
python src/translation_second.py --check-only
```

Optionally run detection on a small sample:

```bash
python src/translation_second.py --detect-only --sample-size 200
```

Run the second pass:

```bash
python src/translation_second.py
```

Useful options include:

- `--sample-size N` — limit a test run to the first N rows.
- `--batch-size N` — set the generation batch size.
- `--num-beams N` — set the decoding beam count.
- `--non-indic-backend nllb|m2m100` — choose the non-Indic translation model.
- `--local-files-only` — use only model files already present in the local Hugging Face cache.

Keep checkpoint and manifest files until the second pass has completed and its output has been validated.

### 5.3. Merge the translation passes

The merge script is `src/merge.py`. It validates row alignment and combines the original data, first-pass translations, and second-pass results.

Check the merge inputs:

```bash
python src/merge.py --check-only
```

Create the merged output:

```bash
python src/merge.py
```

The default output filename is `youtube_finished.csv`. You can specify another filename:

```bash
python src/merge.py --output my_finished_dataset.csv
```

## 6. Important data-path note

The current helper function in `src/translation.py` searches for input files only in these locations:

- `data/<filename>`
- `data,/<filename>`

It does **not** search recursively and does not look inside `data,/processed/` or `data,/last_result/`.

This matters because the repository currently stores:

- `youtube_comments.csv` directly in `data,/`.
- `flores101_dataset.tar.gz` in `data,/processed/`.
- Existing translation checkpoints and outputs in `data,/processed/`.

Therefore, the current first-pass preflight will not find the FLORES archive at its tracked nested location unless the file lookup is updated or the archive is made available at a location the helper searches. The second-pass and merge scripts also rely on the same file-discovery helper for their inputs.

**The repository's actual folder structure and the scripts' current file lookup behavior are not fully aligned.** Do not assume that the commands will run successfully against the nested `processed/` layout without resolving these paths first. Do not overwrite or delete existing checkpoints when reorganizing files.

## 7. Troubleshooting

| Error or symptom | What to check |
|---|---|
| `hf: command not found` or `hf is not recognized` | Activate the project virtual environment and verify that `huggingface_hub` is installed. |
| `401 Unauthorized` | Check the token and confirm that it has Read permission. |
| `403 Forbidden` | Check whether the model is gated and whether your account has accepted its access conditions. |
| `ModuleNotFoundError` | Install `requirements.txt` in the active virtual environment. |
| `FileNotFoundError` | Check the exact filename and the script's supported input paths, especially the `data,/` versus `data,/processed/` distinction. |
| Model download fails | Check internet access, Hugging Face availability, local disk space, and authentication requirements. |
| Translation is interrupted | Keep the checkpoint files and rerun the relevant script if its resume mechanism supports the existing checkpoint. |
| CUDA is unavailable | The first-pass script selects CUDA when available and otherwise runs on CPU; CPU translation may be slower. |

## 8. Security and project hygiene

- Never hard-code Hugging Face tokens in Python files or notebooks.
- Never commit `.env` files, credentials, or private access tokens.
- Keep the original dataset and checkpoints until the final merged output has been checked.
- Avoid committing large generated datasets and model caches unless they are intentionally part of the project.
- Do not delete or replace a checkpoint before confirming that the corresponding processing stage is complete.

For general project structure and workflow details, see [README.md](README.md).
