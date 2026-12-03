"""Merge first-pass and second-pass YouTube comment translations.

Combines `youtube_comments_translated.csv` and `second_translation.csv` into
`youtube_finished.csv`, matching the exact 14-column schema of
`youtube_comments.csv` with `comment_text` renamed to `comment_text_translated`
and populated with the latest available translation per row.

Usage:
    python src/merge.py --check-only
    python src/merge.py
    python src/merge.py --output youtube_finished.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from translation import find_data_file  # noqa: E402
from translation_second import atomic_write_csv  # noqa: E402


REQUIRED_SECOND_COLUMNS = {
    "source_row_index",
    "comment_id",
    "comment_text",
    "second_translated_comment",
    "second_translation_status",
}


def _normalize_text_series(series: pd.Series) -> pd.Series:
    """Fill nulls, cast to str, and normalize CRLF line endings for alignment checks."""
    return series.fillna("").astype(str).str.replace("\r\n", "\n", regex=False)


def _is_non_empty_text(series: pd.Series) -> pd.Series:
    """Return a boolean mask where values are non-null and not whitespace-only."""
    return series.notna() & series.astype(str).str.strip().ne("")


def validate_alignment(first_df: pd.DataFrame, second_df: pd.DataFrame) -> None:
    """Validate that second-pass rows align cleanly with first-pass rows by index.

    Raises:
        ValueError: If required columns are missing, row indices are invalid or
            duplicated, or any row mismatches `comment_id` / `comment_text`.
    """
    missing_second = REQUIRED_SECOND_COLUMNS.difference(second_df.columns)
    if missing_second:
        raise ValueError(
            f"Second-pass CSV is missing required columns: {sorted(missing_second)}"
        )

    if second_df.empty:
        return

    if second_df["source_row_index"].isna().any():
        raise ValueError("Second-pass CSV contains null values in 'source_row_index'.")

    try:
        row_indices = second_df["source_row_index"].astype(int)
    except (TypeError, ValueError) as error:
        raise ValueError("'source_row_index' must be convertible to int.") from error

    if row_indices.duplicated().any():
        dup_count = int(row_indices.duplicated().sum())
        raise ValueError(f"Second-pass CSV contains {dup_count} duplicate 'source_row_index' values.")

    if (row_indices < 0).any() or (row_indices >= len(first_df)).any():
        raise ValueError(
            f"'source_row_index' values must lie within [0, {len(first_df) - 1}]."
        )

    aligned_first = first_df.iloc[row_indices.to_numpy()]
    same_id = (
        aligned_first["comment_id"].astype(str).to_numpy()
        == second_df["comment_id"].astype(str).to_numpy()
    )
    same_text = (
        _normalize_text_series(aligned_first["comment_text"]).to_numpy()
        == _normalize_text_series(second_df["comment_text"]).to_numpy()
    )
    mismatch_mask = ~(same_id & same_text)
    if mismatch_mask.any():
        bad_indices = row_indices.to_numpy()[mismatch_mask][:5].tolist()
        raise ValueError(
            f"{int(mismatch_mask.sum())} rows in second_translation.csv do not match "
            f"youtube_comments_translated.csv on comment_id/comment_text "
            f"(sample row indices: {bad_indices})."
        )


def merge_translations(
    source_columns: list[str],
    first_df: pd.DataFrame,
    second_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build finished DataFrame matching source schema with latest translations.

    Priority per row:
      1. Valid second-pass translation (`second_translation_status != 'failed'` and
         non-empty `second_translated_comment`).
      2. First-pass `translated_comment` when non-null and non-empty.
      3. Original `comment_text` fallback (e.g. non-lexical/emoji-only unsupported rows).
    """
    if "comment_text" not in source_columns:
        raise ValueError("Source schema must contain 'comment_text'.")

    required_first = set(source_columns) | {"translated_comment"}
    missing_first = required_first.difference(first_df.columns)
    if missing_first:
        raise ValueError(
            f"First-pass CSV is missing required columns: {sorted(missing_first)}"
        )

    validate_alignment(first_df, second_df)

    first_valid_mask = _is_non_empty_text(first_df["translated_comment"])
    latest_translation = first_df["translated_comment"].copy()

    # Fallback to original comment_text when first-pass translation is null/whitespace
    # (preserves emoji/URL/number comments while keeping truly null comment_text as NaN).
    fallback_mask = ~first_valid_mask
    latest_translation.loc[fallback_mask] = first_df.loc[fallback_mask, "comment_text"]

    second_valid_mask = (
        second_df["second_translation_status"].fillna("").astype(str).ne("failed")
        & _is_non_empty_text(second_df["second_translated_comment"])
    )
    second_indices = second_df.loc[second_valid_mask, "source_row_index"].astype(int).to_numpy()
    second_values = second_df.loc[second_valid_mask, "second_translated_comment"].to_numpy()

    second_applied_mask = pd.Series(False, index=first_df.index)
    if len(second_indices) > 0:
        latest_translation.iloc[second_indices] = second_values
        second_applied_mask.iloc[second_indices] = True

    orig_non_empty = _is_non_empty_text(first_df["comment_text"])
    stats = {
        "total_rows": len(first_df),
        "from_second_pass": int(second_applied_mask.sum()),
        "from_first_pass": int((~second_applied_mask & first_valid_mask).sum()),
        "fallback_to_original": int((~second_applied_mask & ~first_valid_mask & orig_non_empty).sum()),
        "empty_source": int((~second_applied_mask & ~first_valid_mask & ~orig_non_empty).sum()),
    }

    output_data: dict[str, pd.Series] = {}
    for column in source_columns:
        if column == "comment_text":
            output_data["comment_text_translated"] = latest_translation
        else:
            output_data[column] = first_df[column]

    finished_df = pd.DataFrame(output_data)
    return finished_df, stats


def validate_output(
    source_columns: list[str],
    first_df: pd.DataFrame,
    second_df: pd.DataFrame,
    finished_df: pd.DataFrame,
) -> None:
    """Verify row count, column order, metadata integrity, and second-pass application."""
    expected_columns = [
        "comment_text_translated" if col == "comment_text" else col for col in source_columns
    ]
    if list(finished_df.columns) != expected_columns:
        raise RuntimeError(
            f"Output columns {list(finished_df.columns)} do not match expected {expected_columns}."
        )

    if len(finished_df) != len(first_df):
        raise RuntimeError(
            f"Output row count {len(finished_df)} != first-pass row count {len(first_df)}."
        )

    for column in source_columns:
        if column == "comment_text":
            continue
        lhs = finished_df[column].astype("string").fillna("<NA>").to_numpy()
        rhs = first_df[column].astype("string").fillna("<NA>").to_numpy()
        if not (lhs == rhs).all():
            raise RuntimeError(f"Non-text column '{column}' was modified during merge.")

    second_valid_mask = (
        second_df["second_translation_status"].fillna("").astype(str).ne("failed")
        & _is_non_empty_text(second_df["second_translated_comment"])
    )
    if second_valid_mask.any():
        second_indices = second_df.loc[second_valid_mask, "source_row_index"].astype(int).to_numpy()
        expected_vals = second_df.loc[second_valid_mask, "second_translated_comment"].astype(str).to_numpy()
        actual_vals = finished_df.iloc[second_indices]["comment_text_translated"].astype(str).to_numpy()
        if not (expected_vals == actual_vals).all():
            raise RuntimeError("Second-pass translations were not applied accurately to output rows.")

    orig_non_empty = _is_non_empty_text(first_df["comment_text"])
    missing_translations = orig_non_empty & ~_is_non_empty_text(finished_df["comment_text_translated"])
    if missing_translations.any():
        raise RuntimeError(
            f"{int(missing_translations.sum())} rows with non-empty source text have empty translations."
        )


def main() -> None:
    """CLI entry point to validate and merge translation outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate input files, schemas, and row alignment without writing output.",
    )
    parser.add_argument(
        "--output",
        default="youtube_finished.csv",
        help="Output CSV filename inside the data directory (default: youtube_finished.csv).",
    )
    args = parser.parse_args()

    source_path = find_data_file("youtube_comments.csv")
    first_path = find_data_file("youtube_comments_translated.csv")
    second_path = find_data_file("second_translation.csv")

    source_columns = list(pd.read_csv(source_path, nrows=0).columns)
    first_df = pd.read_csv(first_path, low_memory=False)
    second_df = pd.read_csv(second_path, low_memory=False)

    validate_alignment(first_df, second_df)
    print(
        f"Validated alignment: {len(second_df)} second-pass rows match "
        f"{len(first_df)} first-pass rows."
    )

    if args.check_only:
        print("Preflight check passed; no output file was written.")
        return

    finished_df, stats = merge_translations(source_columns, first_df, second_df)
    validate_output(source_columns, first_df, second_df, finished_df)

    output_path = first_path.parent / args.output
    atomic_write_csv(finished_df, output_path)

    print("\nMerge summary:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
