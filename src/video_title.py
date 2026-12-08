"""Translate unique YouTube video titles to English.

Input and output: ``data,/last_result/youtube_finished.csv``
Checkpoint: ``data,/processed/video_title_checkpoint.csv``

The output keeps the original column order, but replaces ``video_title`` with
``video_title_translated``. Translation metadata remains in the checkpoint.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from translation import MODEL_NAME as M2M_MODEL_NAME
from translation import TARGET_LANG, load_m2m100, supports_m2m_language
from translation_second import (
    INDIC_CHAT_MT_MODEL_NAME,
    NLLB_MODEL_NAME,
    clean_for_lid,
    count_letters,
    indic_mt_lang_code,
    mixlid_label_to_iso,
    release_model,
    resolve_nllb_code,
    resolve_source_language,
    run_indic_seq_lid_batch,
    run_indic_word_lid_batch,
    run_mixlid_batch,
    translate_with_indic_chat_mt,
    translate_with_nllb_or_m2m,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
INPUT_FILENAME = "youtube_finished.csv"
CHECKPOINT_FILENAME = "video_title_checkpoint.csv"

TITLE_RESULT_COLUMNS = [
    "video_title_translated",
    "video_title_translation_status",
    "video_title_source_lang",
    "video_title_translation_model",
]


def find_directory(name: str) -> Path:
    """Find a project directory in either data/ or the legacy data,/ tree."""
    for candidate in (PROJECT_DIR / "data" / name, PROJECT_DIR / "data," / name):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Cannot find '{name}' in data/ or data,/.")


def atomic_write_csv(dataframe: pd.DataFrame, target_path: Path) -> None:
    """Write a CSV safely, retrying brief Windows file locks."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    dataframe.to_csv(temp_path, index=False, encoding="utf-8-sig")

    for attempt in range(5):
        try:
            os.replace(temp_path, target_path)
            return
        except PermissionError:
            if attempt == 4:
                raise PermissionError(
                    f"Cannot replace {target_path}. Close it in Excel or another "
                    "program, then run the script again. The new temporary file is: "
                    f"{temp_path}"
                ) from None
            time.sleep(0.5 * (attempt + 1))


def prepare_title_checkpoint(
    source: pd.DataFrame,
    checkpoint_path: Path,
) -> pd.DataFrame:
    """Create one resumable record per unique non-empty source title."""
    titles = source[["video_title"]].copy()
    titles["video_title"] = titles["video_title"].astype("string").str.strip()
    titles = titles.loc[titles["video_title"].notna() & titles["video_title"].ne("")]
    titles = titles.drop_duplicates(subset="video_title", keep="first").reset_index(drop=True)

    if checkpoint_path.is_file():
        checkpoint = pd.read_csv(checkpoint_path, low_memory=False)
        if "video_title" not in checkpoint.columns:
            raise ValueError(f"Checkpoint is missing 'video_title': {checkpoint_path}")
        checkpoint["video_title"] = checkpoint["video_title"].astype("string").str.strip()
        progress = [column for column in TITLE_RESULT_COLUMNS if column in checkpoint.columns]
        titles = titles.merge(
            checkpoint[["video_title", *progress]],
            on="video_title",
            how="left",
            validate="one_to_one",
        )
        print(f"Loaded title checkpoint: {len(checkpoint)} unique titles.")

    for column in TITLE_RESULT_COLUMNS:
        if column not in titles:
            titles[column] = ""
        else:
            titles[column] = titles[column].fillna("")
    titles.loc[
        ~titles["video_title_translation_status"].isin(
            ["completed", "already_english", "non_linguistic", "unsupported"]
        ),
        "video_title_translation_status",
    ] = "pending"
    titles["_translation_engine"] = ""
    return titles


def detect_title_languages(titles: pd.DataFrame, device: torch.device, local_only: bool) -> None:
    """Detect a source language and route for pending titles using existing LID models."""
    pending = titles["video_title_translation_status"].eq("pending")
    if not pending.any():
        return

    clean_titles = [clean_for_lid(title) for title in titles.loc[pending, "video_title"]]
    unique_titles = sorted(set(clean_titles))
    print(f"Running language detection for {len(unique_titles)} unique video titles.")
    mix_map = run_mixlid_batch(unique_titles, device=device, local_only=local_only)
    seq_map = run_indic_seq_lid_batch(unique_titles, device=device, local_only=local_only)
    word_candidates = [
        title for title in unique_titles
        if title and count_letters(title) > 0
        and (mix_map[title]["non_en_tokens"] > 0 or seq_map[title][0] not in {"en", "other"})
    ]
    word_map = run_indic_word_lid_batch(
        word_candidates,
        device=device,
        local_only=local_only,
    )
    empty_word = {"indic_words": 0, "en_words": 0, "top_indic": "", "indic_ratio": 0.0, "mix": ""}

    for index in titles.index[pending]:
        clean_title = clean_for_lid(titles.at[index, "video_title"])
        if count_letters(clean_title) == 0:
            titles.at[index, "video_title_translated"] = titles.at[index, "video_title"]
            titles.at[index, "video_title_translation_status"] = "non_linguistic"
            titles.at[index, "video_title_translation_model"] = "passthrough"
            continue

        detected_lang, engine = resolve_source_language(
            "",
            mix_map[clean_title],
            seq_map[clean_title],
            word_map.get(clean_title, empty_word),
        )
        titles.at[index, "video_title_source_lang"] = detected_lang
        titles.at[index, "_translation_engine"] = engine

        if engine == "passthrough_english":
            titles.at[index, "video_title_translated"] = titles.at[index, "video_title"]
            titles.at[index, "video_title_translation_status"] = "already_english"
            titles.at[index, "video_title_translation_model"] = "passthrough_english"


def translate_titles(
    titles: pd.DataFrame,
    checkpoint_path: Path,
    device: torch.device,
    batch_size: int,
    num_beams: int,
    non_indic_backend: str,
    local_only: bool,
) -> None:
    """Translate pending titles with the same Indic, NLLB, and M2M100 models."""
    pending = titles["video_title_translation_status"].eq("pending")
    if not pending.any():
        return

    indic_indices = titles.index[pending & titles["_translation_engine"].eq("indic_chat_mt")].tolist()
    if indic_indices:
        options = {"local_files_only": local_only}
        tokenizer = AutoTokenizer.from_pretrained(INDIC_CHAT_MT_MODEL_NAME, **options)
        model = AutoModelForSeq2SeqLM.from_pretrained(INDIC_CHAT_MT_MODEL_NAME, **options).to(device).eval()
        print(f"Loaded {INDIC_CHAT_MT_MODEL_NAME} for {len(indic_indices)} titles.")
        for language, group in titles.loc[indic_indices].groupby(
            titles.loc[indic_indices, "video_title_source_lang"].map(indic_mt_lang_code)
        ):
            indices = group.index.tolist()
            for start in tqdm(range(0, len(indices), batch_size), desc=f"Indic titles [{language}]"):
                batch_indices = indices[start:start + batch_size]
                try:
                    outputs = translate_with_indic_chat_mt(
                        titles.loc[batch_indices, "video_title"].tolist(),
                        lang_code=language,
                        tokenizer=tokenizer,
                        model=model,
                        device=device,
                        batch_size=batch_size,
                        num_beams=num_beams,
                    )
                    titles.loc[batch_indices, "video_title_translated"] = outputs
                    titles.loc[batch_indices, "video_title_translation_status"] = "completed"
                    titles.loc[batch_indices, "video_title_translation_model"] = INDIC_CHAT_MT_MODEL_NAME
                except Exception as error:
                    print(f"Indic title translation error ({language}): {error}")
                    titles.loc[batch_indices, "video_title_translation_status"] = "failed"
                atomic_write_csv(titles.drop(columns="_translation_engine", errors="ignore"), checkpoint_path)
        del model, tokenizer
        release_model()

    pending = titles["video_title_translation_status"].eq("pending")
    other_indices = titles.index[pending & titles["_translation_engine"].eq("nllb")].tolist()
    if not other_indices:
        return

    use_nllb = non_indic_backend == "nllb"
    if use_nllb:
        options = {"local_files_only": local_only}
        tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL_NAME, **options)
        model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL_NAME, **options).to(device).eval()
        vocabulary = tokenizer.get_vocab()
        titles.loc[other_indices, "_model_language"] = [
            resolve_nllb_code(value, vocabulary)
            for value in titles.loc[other_indices, "video_title_source_lang"]
        ]
        model_label = NLLB_MODEL_NAME
    else:
        tokenizer, model, device = load_m2m100(os.getenv("HF_TOKEN"))
        titles.loc[other_indices, "_model_language"] = [
            mixlid_label_to_iso(value) if "_" in value else value
            for value in titles.loc[other_indices, "video_title_source_lang"]
        ]
        model_label = M2M_MODEL_NAME

    print(f"Loaded {model_label} for {len(other_indices)} titles.")
    for language, group in titles.loc[other_indices].groupby("_model_language"):
        indices = group.index.tolist()
        if not use_nllb and not supports_m2m_language(tokenizer, language):
            titles.loc[indices, "video_title_translation_status"] = "unsupported"
            continue
        for start in tqdm(range(0, len(indices), batch_size), desc=f"Other titles [{language}]"):
            batch_indices = indices[start:start + batch_size]
            try:
                outputs = translate_with_nllb_or_m2m(
                    titles.loc[batch_indices, "video_title"].tolist(),
                    nllb_or_iso_lang=language,
                    tokenizer=tokenizer,
                    model=model,
                    device=device,
                    use_nllb=use_nllb,
                    batch_size=batch_size,
                    num_beams=num_beams,
                )
                titles.loc[batch_indices, "video_title_translated"] = outputs
                titles.loc[batch_indices, "video_title_translation_status"] = "completed"
                titles.loc[batch_indices, "video_title_translation_model"] = model_label
            except Exception as error:
                print(f"Video-title translation error ({language}): {error}")
                titles.loc[batch_indices, "video_title_translation_status"] = "failed"
            atomic_write_csv(
                titles.drop(columns=["_translation_engine", "_model_language"], errors="ignore"),
                checkpoint_path,
            )
    del model, tokenizer
    release_model()


def apply_title_translations(source: pd.DataFrame, titles: pd.DataFrame) -> pd.DataFrame:
    """Replace source titles with translations while preserving the source schema."""
    source_titles = source["video_title"].astype("string").str.strip()
    title_mapping = titles.set_index("video_title")["video_title_translated"]
    translated_titles = source_titles.map(title_mapping)

    # The translated output has the same columns/order as youtube_finished,
    # except that video_title is renamed to video_title_translated. Metadata is
    # intentionally retained only in the checkpoint, not the final dataset.
    source_columns = [
        column for column in source.columns if column not in TITLE_RESULT_COLUMNS
    ]
    title_position = source_columns.index("video_title")
    output = source.loc[:, source_columns].drop(columns="video_title")
    output.insert(title_position, "video_title_translated", translated_titles)
    return output


def main() -> None:
    """Run resumable video-title translation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Validate files without loading models.")
    parser.add_argument("--batch-size", type=int, default=8, help="Translation batch size.")
    parser.add_argument("--num-beams", type=int, default=1, help="Beam count for title translation.")
    parser.add_argument(
        "--non-indic-backend",
        choices=["nllb", "m2m100"],
        default="nllb",
        help="Model for non-Indic titles (default: nllb).",
    )
    parser.add_argument("--local-files-only", action="store_true", help="Use cached models only.")
    args = parser.parse_args()

    last_result_dir = find_directory("last_result")
    processed_dir = find_directory("processed")
    input_path = last_result_dir / INPUT_FILENAME
    checkpoint_path = processed_dir / CHECKPOINT_FILENAME
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    source = pd.read_csv(input_path, low_memory=False)
    if "video_title" not in source.columns:
        if "video_title_translated" not in source.columns:
            raise ValueError(
                f"{input_path} is missing 'video_title' and 'video_title_translated'."
            )
        # The file was already finalized by this script. Remove any leftover
        # metadata from an earlier version without reloading translation models.
        output = source.drop(
            columns=[
                "video_title_translation_status",
                "video_title_source_lang",
                "video_title_translation_model",
            ],
            errors="ignore",
        )
        if not args.check_only:
            atomic_write_csv(output, input_path)
            print(f"Output is already finalized: {input_path}")
        return
    print(f"Loaded {len(source)} comment rows from {input_path}.")
    if args.check_only:
        print(f"Found {source['video_title'].nunique(dropna=True)} unique non-null video titles.")
        print(f"Checkpoint path: {checkpoint_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    titles = prepare_title_checkpoint(source, checkpoint_path)
    detect_title_languages(titles, device=device, local_only=args.local_files_only)
    atomic_write_csv(titles.drop(columns="_translation_engine", errors="ignore"), checkpoint_path)
    translate_titles(
        titles,
        checkpoint_path=checkpoint_path,
        device=device,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
        non_indic_backend=args.non_indic_backend,
        local_only=args.local_files_only,
    )
    atomic_write_csv(titles.drop(columns=["_translation_engine", "_model_language"], errors="ignore"), checkpoint_path)

    output = apply_title_translations(source, titles)
    atomic_write_csv(output, input_path)
    print("\nVideo-title translation summary:")
    print(titles["video_title_translation_status"].value_counts(dropna=False).to_string())
    print(f"Saved translated titles to: {input_path}")
    print(f"Saved checkpoint to: {checkpoint_path}")


if __name__ == "__main__":
    main()
