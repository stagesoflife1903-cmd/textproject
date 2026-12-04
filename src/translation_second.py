"""Second-pass language detection and translation for YouTube comments.

Uses token-level multilingual MixLID (`nlpai-lab/MixLID`) together with
Indic Chat LID (`altslate/indic-chat-lid-small` and
`altslate/indic-chat-wordlid-small`) to detect three categories of rows in
`youtube_comments_translated.csv`:

1. `already_english_mixed`: rows marked `already_english` that contain mixed,
   foreign-script, or romanized/transliterated expressions.
2. `completed_still_original`: rows marked `completed` whose translation is
   still in the original or romanized language, mixed-language, or empty/`<unk>`.
3. `unsupported_translatable`: rows marked `unsupported` that contain actual
   linguistic text rather than only emojis, numbers, punctuation, or URLs.

Detected rows are translated to English in batches with atomic checkpointing
and saved to `second_translation.csv` in the same data directory.

Usage:
    python src/translation_second.py --check-only
    python src/translation_second.py --detect-only --sample-size 200
    python src/translation_second.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
import unicodedata

import pandas as pd
import torch
from tqdm import tqdm
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from translation import (  # noqa: E402
    LANGUAGE_TO_M2M,
    M2M_TO_FLORES,
    MODEL_NAME as M2M_MODEL_NAME,
    TARGET_LANG,
    find_data_file,
    load_m2m100,
    supports_m2m_language,
)

MIXLID_MODEL_NAME = "nlpai-lab/MixLID"
INDIC_SEQ_LID_MODEL_NAME = "altslate/indic-chat-lid-small"
INDIC_WORD_LID_MODEL_NAME = "altslate/indic-chat-wordlid-small"
INDIC_CHAT_MT_MODEL_NAME = "altslate/indic-chat-mt-small"
NLLB_MODEL_NAME = "facebook/nllb-200-distilled-600M"

MIXLID_AUX_LABELS = {"NUM", "PUNCT", "SYM"}
INDIC_CHAT_MT_LANGS = {"hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "pa", "ur"}

# Invert existing M2M_TO_FLORES mapping and extend with MixLID ISO-639-3 prefixes.
FLORES_TO_ISO = {flores: iso for iso, flores in M2M_TO_FLORES.items()}
MIXLID_PREFIX_TO_ISO = {
    **FLORES_TO_ISO,
    "als": "sq",
    "amh": "am",
    "asm": "as",
    "azj": "az",
    "bod": "bo",
    "ceb": "ceb",
    "ckb": "ku",
    "cmn": "zh",
    "ekk": "et",
    "eus": "eu",
    "fil": "tl",
    "gaz": "om",
    "hat": "ht",
    "hau": "ha",
    "hye": "hy",
    "ibo": "ig",
    "ilo": "ilo",
    "isl": "is",
    "jav": "jv",
    "kat": "ka",
    "kaz": "kk",
    "khk": "mn",
    "khm": "km",
    "kin": "rw",
    "kir": "ky",
    "lao": "lo",
    "lin": "ln",
    "lug": "lg",
    "lvs": "lv",
    "mlt": "mt",
    "mri": "mi",
    "mya": "my",
    "nob": "no",
    "nso": "nso",
    "nya": "ny",
    "ory": "or",
    "pbt": "ps",
    "plt": "mg",
    "sin": "si",
    "sna": "sn",
    "snd": "sd",
    "sot": "st",
    "srp": "sr",
    "ssw": "ss",
    "sun": "su",
    "tgk": "tg",
    "tir": "ti",
    "tsn": "tn",
    "tso": "ts",
    "uzn": "uz",
    "war": "war",
    "wol": "wo",
    "xho": "xh",
    "yor": "yo",
    "zsm": "ms",
    "zul": "zu",
}

# Mapping from resolved ISO/MixLID code to NLLB-200 language tags.
ISO_TO_NLLB = {
    "af": "afr_Latn",
    "am": "amh_Ethi",
    "ar": "arb_Arab",
    "as": "asm_Beng",
    "az": "azj_Latn",
    "bg": "bul_Cyrl",
    "bn": "ben_Beng",
    "ca": "cat_Latn",
    "ceb": "ceb_Latn",
    "cs": "ces_Latn",
    "cy": "cym_Latn",
    "da": "dan_Latn",
    "de": "deu_Latn",
    "el": "ell_Grek",
    "en": "eng_Latn",
    "es": "spa_Latn",
    "et": "est_Latn",
    "eu": "eus_Latn",
    "fa": "pes_Arab",
    "fi": "fin_Latn",
    "fr": "fra_Latn",
    "gu": "guj_Gujr",
    "ha": "hau_Latn",
    "he": "heb_Hebr",
    "hi": "hin_Deva",
    "hr": "hrv_Latn",
    "ht": "hat_Latn",
    "hu": "hun_Latn",
    "hy": "hye_Armn",
    "id": "ind_Latn",
    "ig": "ibo_Latn",
    "ilo": "ilo_Latn",
    "is": "isl_Latn",
    "it": "ita_Latn",
    "ja": "jpn_Jpan",
    "jv": "jav_Latn",
    "ka": "kat_Geor",
    "kk": "kaz_Cyrl",
    "km": "khm_Khmr",
    "kn": "kan_Knda",
    "ko": "kor_Hang",
    "ku": "ckb_Arab",
    "ky": "kir_Cyrl",
    "lg": "lug_Latn",
    "ln": "lin_Latn",
    "lo": "lao_Laoo",
    "lt": "lit_Latn",
    "lv": "lvs_Latn",
    "mg": "plt_Latn",
    "mi": "mri_Latn",
    "mk": "mkd_Cyrl",
    "ml": "mal_Mlym",
    "mn": "khk_Cyrl",
    "mr": "mar_Deva",
    "ms": "zsm_Latn",
    "mt": "mlt_Latn",
    "my": "mya_Mymr",
    "ne": "npi_Deva",
    "nl": "nld_Latn",
    "no": "nob_Latn",
    "nso": "nso_Latn",
    "ny": "nya_Latn",
    "om": "gaz_Latn",
    "or": "ory_Orya",
    "pa": "pan_Guru",
    "pl": "pol_Latn",
    "ps": "pbt_Arab",
    "pt": "por_Latn",
    "ro": "ron_Latn",
    "ru": "rus_Cyrl",
    "rw": "kin_Latn",
    "sd": "snd_Arab",
    "si": "sin_Sinh",
    "sk": "slk_Latn",
    "sl": "slv_Latn",
    "sn": "sna_Latn",
    "so": "som_Latn",
    "sq": "als_Latn",
    "sr": "srp_Cyrl",
    "ss": "ssw_Latn",
    "st": "sot_Latn",
    "su": "sun_Latn",
    "sv": "swe_Latn",
    "sw": "swh_Latn",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "tg": "tgk_Cyrl",
    "th": "tha_Thai",
    "ti": "tir_Ethi",
    "tl": "tgl_Latn",
    "tn": "tsn_Latn",
    "tr": "tur_Latn",
    "ts": "tso_Latn",
    "uk": "ukr_Cyrl",
    "ur": "urd_Arab",
    "uz": "uzn_Latn",
    "vi": "vie_Latn",
    "war": "war_Latn",
    "wo": "wol_Latn",
    "xh": "xho_Latn",
    "yo": "yor_Latn",
    "zh": "zho_Hans",
    "zu": "zul_Latn",
}

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[\w.\-]+", re.UNICODE)
EMOJI_RE = re.compile(
    "(?:[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u2300-\u23FF]"
    "[\uFE0F\u200D\U0001F3FB-\U0001F3FF]*)+"
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥؟。！？])\s+|\r?\n+")
WORD_TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
MAX_CHUNK_CHARS = 240

logger = logging.getLogger("translation_second")
LID_CACHE_VERSION = 2
LID_FINGERPRINT_COLUMNS = [
    "comment_id",
    "comment_text",
    "language",
    "translated_comment",
    "translation_status",
]


def configure_logging(log_path: Path) -> None:
    """Configure file logging for LID and translation errors."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if logger.handlers:
        return
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(handler)


def atomic_write_csv(dataframe: pd.DataFrame, target_path: Path) -> None:
    """Write CSV atomically via a temporary sibling file and os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_name(target_path.name + ".tmp")
    dataframe.to_csv(temp_path, index=False, encoding="utf-8-sig")
    os.replace(temp_path, target_path)


def atomic_write_json(payload: dict, target_path: Path) -> None:
    """Write small checkpoint metadata atomically."""
    temp_path = target_path.with_name(target_path.name + ".tmp")
    temp_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    os.replace(temp_path, target_path)


def input_fingerprint(comments: pd.DataFrame) -> dict[str, object]:
    """Fingerprint the fields that affect second-pass detection decisions."""
    missing = set(LID_FINGERPRINT_COLUMNS).difference(comments.columns)
    if missing:
        raise ValueError(f"Cannot fingerprint input; missing columns: {sorted(missing)}")

    normalized = comments.loc[:, LID_FINGERPRINT_COLUMNS].copy()
    for column in LID_FINGERPRINT_COLUMNS:
        normalized[column] = normalized[column].astype("string").fillna("<NA>")
    row_hashes = pd.util.hash_pandas_object(normalized, index=True).to_numpy()
    digest = hashlib.sha256(row_hashes.tobytes()).hexdigest()
    return {
        "cache_version": LID_CACHE_VERSION,
        "row_count": len(comments),
        "input_hash": digest,
    }


def load_current_lid_cache(
    lid_checkpoint_path: Path,
    lid_manifest_path: Path,
    fingerprint: dict[str, object],
) -> pd.DataFrame | None:
    """Load LID results only when they were generated from this exact input."""
    if not lid_checkpoint_path.is_file() or not lid_manifest_path.is_file():
        return None
    try:
        manifest = json.loads(lid_manifest_path.read_text(encoding="utf-8"))
        cached = pd.read_csv(lid_checkpoint_path, low_memory=False)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Ignoring unreadable LID cache: {error}")
        return None

    required = {"source_row_index", "detection_category", "detected_source_lang", "engine"}
    if manifest != fingerprint or not required.issubset(cached.columns):
        print("Existing LID cache does not match the current first-pass input; rescanning.")
        return None

    print(f"Loaded current LID detection cache: {lid_checkpoint_path} ({len(cached)} rows)")
    return cached


def release_model(*objects) -> None:
    """Release references and run garbage collection before loading another model."""
    del objects
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clean_for_lid(raw_text: object) -> str:
    """Normalize compatibility fonts and strip URLs/@mentions for clean LID."""
    if raw_text is None or pd.isna(raw_text):
        return ""
    normalized = unicodedata.normalize("NFKC", str(raw_text))
    without_urls = URL_RE.sub(" ", normalized)
    without_mentions = MENTION_RE.sub(" ", without_urls)
    return re.sub(r"\s+", " ", without_mentions).strip()


def count_letters(text: str) -> int:
    """Count alphabetic characters in a string."""
    return sum(1 for char in text if char.isalpha())


def extract_protected_affixes(raw_text: str) -> tuple[str, list[str], list[str]]:
    """Separate leading/trailing URLs, @mentions, and emojis while normalizing fonts."""
    normalized = unicodedata.normalize("NFKC", str(raw_text))
    pattern = re.compile(
        f"{URL_RE.pattern}|{MENTION_RE.pattern}|{EMOJI_RE.pattern}",
        re.IGNORECASE,
    )
    first_alpha = next(
        (idx for idx, ch in enumerate(normalized) if ch.isalpha() and not pattern.match(normalized, idx)),
        len(normalized),
    )
    leading: list[str] = []
    trailing: list[str] = []
    body_parts: list[str] = []
    cursor = 0
    for match in pattern.finditer(normalized):
        body_parts.append(normalized[cursor:match.start()])
        if match.start() < first_alpha:
            leading.append(match.group(0))
        else:
            trailing.append(match.group(0))
        cursor = match.end()
    body_parts.append(normalized[cursor:])
    body = re.sub(r"[ \t]+", " ", "".join(body_parts)).strip()
    return body, leading, trailing


def split_into_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split long comments into sentence-sized chunks suitable for 128-token chat MT."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars and "\n" not in text and "\r" not in text:
        return [text]
    chunks: list[str] = []
    current = ""
    for piece in SENTENCE_SPLIT_RE.split(text):
        piece = piece.strip()
        if not piece:
            continue
        if current and len(current) + len(piece) + 1 > max_chars:
            chunks.append(current)
            current = piece
        else:
            current = f"{current} {piece}".strip()
    if current:
        chunks.append(current)

    final_chunks: list[str] = []
    for chunk in chunks:
        while len(chunk) > max_chars * 2:
            split_at = chunk.rfind(" ", 0, max_chars)
            if split_at <= 0:
                split_at = max_chars
            final_chunks.append(chunk[:split_at].strip())
            chunk = chunk[split_at:].strip()
        if chunk:
            final_chunks.append(chunk)
    return final_chunks


def normalized_similarity(first_text: str, second_text: str) -> float:
    """Compute case/punctuation-insensitive similarity ratio between two strings."""
    norm_a = " ".join(WORD_TOKEN_RE.findall(unicodedata.normalize("NFKC", first_text).lower()))
    norm_b = " ".join(WORD_TOKEN_RE.findall(unicodedata.normalize("NFKC", second_text).lower()))
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0
    return SequenceMatcher(None, norm_a, norm_b).ratio()


def mixlid_label_to_iso(mixlid_label: str) -> str:
    """Convert a MixLID `xxx_Script` label into an ISO code compatible with M2M/NLLB."""
    if not mixlid_label or mixlid_label == "und" or mixlid_label in MIXLID_AUX_LABELS:
        return "und"
    prefix = mixlid_label.split("_")[0]
    return MIXLID_PREFIX_TO_ISO.get(prefix, prefix)


@torch.inference_mode()
def run_mixlid_batch(
    unique_texts: list[str],
    device: torch.device,
    batch_size: int = 64,
    local_only: bool = False,
) -> dict[str, dict]:
    """Run `nlpai-lab/MixLID` on unique strings sorted by length for minimal padding."""
    results: dict[str, dict] = {
        "": {
            "lang": "und",
            "score": 0.0,
            "lang_tokens": 0,
            "non_en_tokens": 0,
            "non_latin_langs": [],
            "foreign_latn_langs": [],
            "span_summary": "",
        }
    }
    lexical = [text for text in unique_texts if text and count_letters(text) > 0]
    for text in unique_texts:
        if text not in results and count_letters(text) == 0:
            results[text] = dict(results[""])

    if not lexical:
        return results

    common = {"local_files_only": local_only, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(MIXLID_MODEL_NAME, use_fast=True, **common)
    model = AutoModelForTokenClassification.from_pretrained(MIXLID_MODEL_NAME, **common).to(device).eval()
    id2label = model.config.id2label

    sorted_texts = sorted(lexical, key=len)
    for start in tqdm(range(0, len(sorted_texts), batch_size), desc="MixLID token scan"):
        batch_texts = sorted_texts[start:start + batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        offsets_batch = encoded.pop("offset_mapping").tolist()
        special_batch = encoded.pop("special_tokens_mask").tolist()
        encoded = {key: tensor.to(device) for key, tensor in encoded.items()}

        probs = model(**encoded).logits.float().softmax(dim=-1)
        max_scores, pred_ids = probs.max(dim=-1)
        scores_list = max_scores.cpu().tolist()
        preds_list = pred_ids.cpu().tolist()

        for row_idx, text in enumerate(batch_texts):
            votes: Counter = Counter()
            non_latin: Counter = Counter()
            foreign_latn: Counter = Counter()
            spans: list[tuple[str, float]] = []

            for tok_idx, ((char_start, char_end), is_special) in enumerate(
                zip(offsets_batch[row_idx], special_batch[row_idx])
            ):
                if is_special or char_end <= char_start:
                    continue
                piece = text[char_start:char_end]
                if not piece.strip() or not any(ch.isalpha() for ch in piece):
                    continue
                label = id2label[preds_list[row_idx][tok_idx]]
                score = scores_list[row_idx][tok_idx]
                if label in MIXLID_AUX_LABELS:
                    continue
                votes[label] += 1
                if spans and spans[-1][0] == label:
                    spans[-1] = (label, max(spans[-1][1], score))
                else:
                    spans.append((label, score))

                if not label.endswith("_Latn"):
                    if score >= 0.55:
                        non_latin[label] += 1
                elif label != "eng_Latn" and score >= 0.75:
                    foreign_latn[label] += 1

            total_lang_tokens = sum(votes.values())
            if total_lang_tokens == 0:
                results[text] = dict(results[""])
                continue

            dominant_lang = min(votes, key=lambda lbl: (-votes[lbl], lbl))
            non_en_tokens = total_lang_tokens - votes.get("eng_Latn", 0)
            top_langs = [f"{lbl}:{cnt}" for lbl, cnt in votes.most_common(3)]
            results[text] = {
                "lang": dominant_lang,
                "score": round(votes[dominant_lang] / total_lang_tokens, 4),
                "lang_tokens": total_lang_tokens,
                "non_en_tokens": non_en_tokens,
                "non_latin_langs": [lbl for lbl, _ in non_latin.most_common()],
                "foreign_latn_langs": [lbl for lbl, cnt in foreign_latn.most_common() if cnt >= 2],
                "span_summary": ";".join(top_langs),
            }

    del model, tokenizer
    release_model()
    return results


@torch.inference_mode()
def run_indic_seq_lid_batch(
    unique_texts: list[str],
    device: torch.device,
    batch_size: int = 64,
    local_only: bool = False,
) -> dict[str, tuple[str, float]]:
    """Run `altslate/indic-chat-lid-small` (26 native & romanized `-Latn` classes)."""
    results: dict[str, tuple[str, float]] = {"": ("other", 0.0)}
    lexical = []
    for text in unique_texts:
        stripped = EMOJI_RE.sub(" ", text).strip()
        if stripped and count_letters(stripped) > 0:
            lexical.append((text, stripped))
        else:
            results[text] = ("other", 0.0)

    if not lexical:
        return results

    common = {"local_files_only": local_only}
    tokenizer = AutoTokenizer.from_pretrained(INDIC_SEQ_LID_MODEL_NAME, use_fast=True, **common)
    model = AutoModelForSequenceClassification.from_pretrained(
        INDIC_SEQ_LID_MODEL_NAME, **common
    ).to(device).eval()
    id2label = model.config.id2label

    lexical.sort(key=lambda pair: len(pair[1]))
    for start in tqdm(range(0, len(lexical), batch_size), desc="Indic-Chat sequence LID"):
        batch = lexical[start:start + batch_size]
        encoded = tokenizer(
            [pair[1] for pair in batch],
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
        ).to(device)
        probs = model(**encoded).logits.float().softmax(dim=-1)
        scores, pred_ids = probs.max(dim=-1)
        for (orig_text, _), score, pred_id in zip(batch, scores.cpu().tolist(), pred_ids.cpu().tolist()):
            results[orig_text] = (id2label[pred_id], round(score, 4))

    del model, tokenizer
    release_model()
    return results


@torch.inference_mode()
def run_indic_word_lid_batch(
    candidate_texts: list[str],
    device: torch.device,
    batch_size: int = 64,
    local_only: bool = False,
) -> dict[str, dict]:
    """Run `altslate/indic-chat-wordlid-small` on candidate code-mixed/romanized strings."""
    empty_info = {"indic_words": 0, "en_words": 0, "top_indic": "", "indic_ratio": 0.0, "mix": ""}
    results: dict[str, dict] = {"": dict(empty_info)}
    prepared: list[tuple[str, list[str]]] = []

    for text in candidate_texts:
        words = WORD_TOKEN_RE.findall(EMOJI_RE.sub(" ", text))[:100]
        if not words:
            results[text] = dict(empty_info)
        else:
            prepared.append((text, words))

    if not prepared:
        return results

    common = {"local_files_only": local_only}
    tokenizer = AutoTokenizer.from_pretrained(INDIC_WORD_LID_MODEL_NAME, use_fast=True, **common)
    model = AutoModelForTokenClassification.from_pretrained(
        INDIC_WORD_LID_MODEL_NAME, **common
    ).to(device).eval()
    id2label = model.config.id2label

    prepared.sort(key=lambda item: len(item[1]))
    for start in tqdm(range(0, len(prepared), batch_size), desc="Indic-Chat word LID"):
        batch = prepared[start:start + batch_size]
        encoded = tokenizer(
            [item[1] for item in batch],
            is_split_into_words=True,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        word_id_lists = [encoded.word_ids(batch_index=i) for i in range(len(batch))]
        tensors = {key: val.to(device) for key, val in encoded.items()}
        probs = model(**tensors).logits.float().softmax(dim=-1)
        scores_batch, preds_batch = probs.max(dim=-1)
        scores_cpu = scores_batch.cpu().tolist()
        preds_cpu = preds_batch.cpu().tolist()

        for idx, (orig_text, words) in enumerate(batch):
            indic_counts: Counter = Counter()
            en_count = 0
            prev_wid = None
            for pos, wid in enumerate(word_id_lists[idx]):
                if wid is None or wid == prev_wid:
                    continue
                prev_wid = wid
                label = id2label[preds_cpu[idx][pos]]
                score = scores_cpu[idx][pos]
                if label == "en":
                    en_count += 1
                elif label != "other" and score >= 0.65:
                    indic_counts[label] += 1

            indic_total = sum(indic_counts.values())
            denom = max(1, indic_total + en_count)
            top_indic = indic_counts.most_common(1)[0][0] if indic_counts else ""
            mix_parts = [f"{k}:{v}" for k, v in indic_counts.most_common(2)]
            if en_count:
                mix_parts.append(f"en:{en_count}")
            results[orig_text] = {
                "indic_words": indic_total,
                "en_words": en_count,
                "top_indic": top_indic,
                "indic_ratio": round(indic_total / denom, 4),
                "mix": ";".join(mix_parts),
            }

    del model, tokenizer
    release_model()
    return results


def has_foreign_or_mixed_content(mix: dict, seq_lid: tuple[str, float], word_lid: dict) -> tuple[bool, str]:
    """Return (is_non_english_or_mixed, reason) for a text using MixLID + Indic Chat LID."""
    seq_lang, seq_score = seq_lid
    indic_words = word_lid.get("indic_words", 0)
    indic_ratio = word_lid.get("indic_ratio", 0.0)
    total_words = indic_words + word_lid.get("en_words", 0)

    if mix["non_latin_langs"]:
        return True, f"non_latin_script({','.join(mix['non_latin_langs'][:2])})"

    # Guard against English slang when both MixLID (100% eng_Latn) and Indic-Seq-LID (en >= 0.85) agree
    both_say_english = (
        mix["lang"] == "eng_Latn"
        and mix["non_en_tokens"] == 0
        and seq_lang == "en"
        and seq_score >= 0.85
    )
    if both_say_english and indic_words < 3:
        return False, ""

    if indic_words >= 2 and (indic_ratio >= 0.20 or seq_lang not in {"en", "other"}):
        return True, f"romanized_or_codemixed_indic({seq_lang}:{seq_score:.2f},words={indic_words})"

    if (
        indic_words >= 1
        and seq_lang not in {"en", "other"}
        and seq_score >= 0.80
        and (mix["non_en_tokens"] >= 1 or indic_ratio >= 0.50)
    ):
        return True, f"indic_chat_lid({seq_lang}:{seq_score:.2f},words={indic_words})"

    if (
        mix["lang"] not in {"eng_Latn", "und"}
        and mix["score"] >= 0.80
        and mix["non_en_tokens"] >= 2
        and total_words >= 2
        and seq_lang != "en"
    ):
        return True, f"mixlid_foreign({mix['lang']}:{mix['score']:.2f})"

    if mix["foreign_latn_langs"] and mix["non_en_tokens"] >= 3 and total_words >= 3 and seq_lang != "en":
        return True, f"mixlid_mixed_span({','.join(mix['foreign_latn_langs'][:2])})"

    return False, ""


def resolve_source_language(
    raw_label: object,
    src_mix: dict,
    src_seq_lid: tuple[str, float],
    src_word_lid: dict,
) -> tuple[str, str]:
    """Choose `(detected_source_lang, engine)` for translating `comment_text` to English.

    Engines:
      - `passthrough_english`: text is already pure English
      - `indic_chat_mt`: `altslate/indic-chat-mt-small` (romanized/code-mixed Indic & Telugu)
      - `nllb`: `facebook/nllb-200-distilled-600M` (Odia, European/Asian/African, native scripts)
      - `m2m100`: `facebook/m2m100_418M` (optional fallback)
    """
    seq_lang, seq_score = src_seq_lid
    top_word_indic = src_word_lid.get("top_indic", "")
    indic_words = src_word_lid.get("indic_words", 0)

    # 1. Non-Latin scripts identified by MixLID (most reliable for native scripts incl. Odia)
    if src_mix["non_latin_langs"]:
        primary_script_tag = src_mix["non_latin_langs"][0]
        iso = mixlid_label_to_iso(primary_script_tag)
        # If mixed Devanagari/Telugu/etc. + English chat, or Telugu, Indic-Chat-MT or NLLB works;
        # NLLB covers all native scripts including Odia (`or`) and scored higher on native scripts.
        if iso in ISO_TO_NLLB and iso != "en":
            return primary_script_tag, "nllb"
        if iso in INDIC_CHAT_MT_LANGS:
            return iso, "indic_chat_mt"

    # 2. Romanized / code-mixed Indic detected by Indic Chat LID + WordLID
    if seq_lang.endswith("-Latn"):
        base_lang = seq_lang.split("-")[0]
        if base_lang in {"ur", "hi", "sd"}:
            # Romanized Hindi/Urdu share vocabulary; Indic-Chat-MT uses `hi` for Hinglish
            return seq_lang, "indic_chat_mt"
        if base_lang in INDIC_CHAT_MT_LANGS:
            return seq_lang, "indic_chat_mt"
        if top_word_indic in INDIC_CHAT_MT_LANGS:
            return f"{top_word_indic}-Latn", "indic_chat_mt"
        return seq_lang, "indic_chat_mt"

    if indic_words >= 1 and top_word_indic:
        lang_code = "hi" if top_word_indic in {"hi", "ur", "sd"} else top_word_indic
        if lang_code in INDIC_CHAT_MT_LANGS:
            return f"{lang_code}-Latn", "indic_chat_mt"

    if seq_lang in INDIC_CHAT_MT_LANGS and seq_score >= 0.70:
        return seq_lang, "indic_chat_mt"

    # 3. Pure English source (e.g. `unsupported` rows mislabeled `no` or `sq`)
    if src_mix["lang"] == "eng_Latn" and src_mix["non_en_tokens"] == 0 and indic_words == 0:
        return "en", "passthrough_english"

    # 4. Non-Indic Latin/other languages via MixLID or original metadata label
    mix_iso = mixlid_label_to_iso(src_mix["lang"])
    if mix_iso not in {"en", "und"} and mix_iso in ISO_TO_NLLB:
        return src_mix["lang"], "nllb"

    norm_meta = LANGUAGE_TO_M2M.get(str(raw_label).strip().lower(), str(raw_label).strip().lower())
    if norm_meta in ISO_TO_NLLB and norm_meta != "en":
        return norm_meta, "nllb"

    return "hi-Latn", "indic_chat_mt"


def detect_target_rows(
    comments: pd.DataFrame,
    device: torch.device,
    lid_checkpoint_path: Path,
    lid_manifest_path: Path,
    local_only: bool = False,
) -> pd.DataFrame:
    """Detect all rows matching the three second-translation categories."""
    fingerprint = input_fingerprint(comments)
    cached = load_current_lid_cache(
        lid_checkpoint_path,
        lid_manifest_path,
        fingerprint,
    )
    if cached is not None:
        return cached

    src_clean = [clean_for_lid(val) for val in comments["comment_text"].tolist()]
    mt_clean = [clean_for_lid(val) for val in comments["translated_comment"].tolist()]
    unique_texts = sorted(set(src_clean) | set(mt_clean))
    print(f"Running LID across {len(unique_texts)} unique normalized strings...")

    mix_map = run_mixlid_batch(unique_texts, device=device, local_only=local_only)
    seq_map = run_indic_seq_lid_batch(unique_texts, device=device, local_only=local_only)

    word_candidates = [
        txt
        for txt in unique_texts
        if txt
        and count_letters(txt) > 0
        and (
            mix_map[txt]["non_en_tokens"] > 0
            or seq_map[txt][0] not in {"en", "other"}
        )
    ]
    print(f"Running word-level Indic LID on {len(word_candidates)} candidate strings...")
    word_map = run_indic_word_lid_batch(word_candidates, device=device, local_only=local_only)
    empty_word = {"indic_words": 0, "en_words": 0, "top_indic": "", "indic_ratio": 0.0, "mix": ""}

    selected_records: list[dict] = []
    statuses = comments["translation_status"].fillna("").astype(str).tolist()
    raw_langs = comments["language"].tolist()
    raw_src_list = comments["comment_text"].fillna("").astype(str).tolist()
    raw_mt_list = comments["translated_comment"].fillna("").astype(str).tolist()

    for idx in range(len(comments)):
        status = statuses[idx]
        s_clean = src_clean[idx]
        t_clean = mt_clean[idx]
        if count_letters(s_clean) == 0:
            continue
        unique_src_words = {w.lower() for w in WORD_TOKEN_RE.findall(s_clean)}
        is_single_word_repeat = (
            len(unique_src_words) == 1
            and len(WORD_TOKEN_RE.findall(s_clean)) >= 4
            and s_clean.isascii()
        )
        if is_single_word_repeat and status != "unsupported":
            continue

        s_mix = mix_map[s_clean]
        s_seq = seq_map[s_clean]
        s_word = word_map.get(s_clean, empty_word)

        category = ""
        reason = ""

        if status == "already_english":
            flagged, why = has_foreign_or_mixed_content(s_mix, s_seq, s_word)
            if flagged:
                category = "already_english_mixed"
                reason = why

        elif status == "completed":
            t_mix = mix_map[t_clean]
            t_seq = seq_map[t_clean]
            t_word = word_map.get(t_clean, empty_word)

            if not t_clean or count_letters(t_clean) == 0 or "<unk>" in raw_mt_list[idx]:
                src_non_en, src_why = has_foreign_or_mixed_content(s_mix, s_seq, s_word)
                if src_non_en or s_mix["lang"] not in {"eng_Latn", "und"}:
                    category = "completed_still_original"
                    reason = "empty_or_unk_translation"
            else:
                mt_foreign, mt_why = has_foreign_or_mixed_content(t_mix, t_seq, t_word)
                if mt_foreign:
                    category = "completed_still_original"
                    reason = f"mt_{mt_why}"
                else:
                    sim = normalized_similarity(s_clean, t_clean)
                    src_foreign, src_why = has_foreign_or_mixed_content(s_mix, s_seq, s_word)
                    if sim >= 0.80 and src_foreign:
                        category = "completed_still_original"
                        reason = f"unchanged_copy({sim:.2f})_{src_why}"

        elif status == "unsupported":
            if s_mix["lang"] != "und":
                category = "unsupported_translatable"
                reason = f"unsupported_with_text(mixlid={s_mix['lang']},indic={s_seq[0]})"

        if not category:
            continue

        det_lang, engine = resolve_source_language(raw_langs[idx], s_mix, s_seq, s_word)
        # Guard: if already_english_mixed somehow resolved to passthrough_english, route to MT
        if category == "already_english_mixed" and engine == "passthrough_english":
            det_lang, engine = "hi-Latn", "indic_chat_mt"

        indic_summary = f"{s_seq[0]}({s_seq[1]:.2f})"
        if s_word["mix"]:
            indic_summary += f"[{s_word['mix']}]"

        selected_records.append(
            {
                "source_row_index": idx,
                "detection_category": category,
                "detection_reason": reason,
                "mixlid_result": f"{s_mix['lang']}({s_mix['score']:.2f})[{s_mix['span_summary']}]",
                "indic_lid_result": indic_summary,
                "detected_source_lang": det_lang,
                "engine": engine,
            }
        )

    detected_df = pd.DataFrame(selected_records)
    merged = comments.iloc[detected_df["source_row_index"].to_numpy()].copy().reset_index(drop=True)
    merged.insert(0, "source_row_index", detected_df["source_row_index"].to_numpy())
    for col in [
        "detection_category",
        "detection_reason",
        "mixlid_result",
        "indic_lid_result",
        "detected_source_lang",
        "engine",
    ]:
        merged[col] = detected_df[col].to_numpy()

    atomic_write_csv(merged, lid_checkpoint_path)
    atomic_write_json(fingerprint, lid_manifest_path)
    print(f"Saved LID detection checkpoint: {lid_checkpoint_path} ({len(merged)} detected rows)")
    return merged


def indic_mt_lang_code(detected_lang: str) -> str:
    """Map a detected Indic language tag (`hi-Latn`, `ur-Latn`, `te`, etc.) to Indic-Chat-MT code."""
    base = detected_lang.split("-")[0].split("_")[0].lower()
    base = MIXLID_PREFIX_TO_ISO.get(base, base)
    if base in {"hi", "ur", "sd"} and "-latn" in detected_lang.lower():
        return "hi"
    if base in INDIC_CHAT_MT_LANGS:
        return base
    return "hi"


@torch.inference_mode()
def translate_with_indic_chat_mt(
    texts: list[str],
    lang_code: str,
    tokenizer,
    model,
    device: torch.device,
    batch_size: int = 8,
    num_beams: int = 1,
) -> list[str]:
    """Translate chat/romanized/code-mixed Indic strings into English while preserving emojis/URLs."""
    plans: list[tuple[list[str], list[str], int, int]] = []
    flat_chunks: list[str] = []

    for raw in texts:
        body, leading, trailing = extract_protected_affixes(raw)
        # Map Telugu Unicode block (0x0C00..0x0C7F) to Kannada (+0x80) per Indic-Chat-MT spec
        mapped_body = "".join(
            chr(ord(ch) + 0x80) if 0x0C00 <= ord(ch) <= 0x0C7F else ch for ch in body
        )
        chunks = split_into_chunks(mapped_body)
        plans.append((leading, trailing, len(flat_chunks), len(chunks)))
        flat_chunks.extend(chunks)

    if flat_chunks:
        tokenizer.src_lang = "kn" if lang_code == "te" else lang_code
        forced_bos = tokenizer.get_lang_id(TARGET_LANG)
        order = sorted(range(len(flat_chunks)), key=lambda i: len(flat_chunks[i]))
        translated_chunks = [""] * len(flat_chunks)

        for start in range(0, len(order), batch_size):
            batch_ids = order[start:start + batch_size]
            batch_strs = [flat_chunks[i] for i in batch_ids]
            encoded = tokenizer(
                batch_strs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(device)
            max_in = int(encoded["attention_mask"].sum(dim=1).max())
            generated = model.generate(
                **encoded,
                forced_bos_token_id=forced_bos,
                num_beams=num_beams,
                no_repeat_ngram_size=3,
                max_new_tokens=min(192, int(max_in * 2.2) + 16),
                max_length=None,
            )
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            for chunk_idx, out_str in zip(batch_ids, decoded):
                translated_chunks[chunk_idx] = out_str.strip()
    else:
        translated_chunks = []

    outputs: list[str] = []
    for leading, trailing, offset, count in plans:
        core = " ".join(part for part in translated_chunks[offset:offset + count] if part)
        pieces = [" ".join(leading), core, " ".join(trailing)]
        outputs.append(" ".join(p for p in pieces if p).strip())
    return outputs


@torch.inference_mode()
def translate_with_nllb_or_m2m(
    texts: list[str],
    nllb_or_iso_lang: str,
    tokenizer,
    model,
    device: torch.device,
    use_nllb: bool = True,
    batch_size: int = 8,
    num_beams: int = 1,
) -> list[str]:
    """Translate non-Indic or native-script strings via NLLB-200 or M2M100."""
    plans: list[tuple[list[str], list[str], int, int]] = []
    flat_chunks: list[str] = []
    for raw in texts:
        body, leading, trailing = extract_protected_affixes(raw)
        chunks = split_into_chunks(body)
        plans.append((leading, trailing, len(flat_chunks), len(chunks)))
        flat_chunks.extend(chunks)

    if flat_chunks:
        if use_nllb:
            tokenizer.src_lang = nllb_or_iso_lang
            forced_bos = tokenizer.convert_tokens_to_ids("eng_Latn")
        else:
            tokenizer.src_lang = nllb_or_iso_lang
            forced_bos = tokenizer.get_lang_id(TARGET_LANG)

        order = sorted(range(len(flat_chunks)), key=lambda i: len(flat_chunks[i]))
        translated_chunks = [""] * len(flat_chunks)

        for start in range(0, len(order), batch_size):
            batch_ids = order[start:start + batch_size]
            batch_strs = [flat_chunks[i] for i in batch_ids]
            encoded = tokenizer(
                batch_strs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=384,
            ).to(device)
            max_in = int(encoded["attention_mask"].sum(dim=1).max())
            generated = model.generate(
                **encoded,
                forced_bos_token_id=forced_bos,
                num_beams=num_beams,
                no_repeat_ngram_size=3,
                max_new_tokens=min(224, int(max_in * 2.2) + 16),
                max_length=None,
            )
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            for chunk_idx, out_str in zip(batch_ids, decoded):
                translated_chunks[chunk_idx] = out_str.strip()
    else:
        translated_chunks = []

    outputs: list[str] = []
    for leading, trailing, offset, count in plans:
        core = " ".join(part for part in translated_chunks[offset:offset + count] if part)
        pieces = [" ".join(leading), core, " ".join(trailing)]
        outputs.append(" ".join(p for p in pieces if p).strip())
    return outputs


def resolve_nllb_code(detected_lang: str, vocab: dict[str, int]) -> str:
    """Resolve a MixLID tag (`ory_Orya`) or ISO code (`no`) to a valid NLLB-200 tag."""
    if detected_lang in vocab:
        return detected_lang
    iso = mixlid_label_to_iso(detected_lang) if "_" in detected_lang else detected_lang.lower()
    nllb_code = ISO_TO_NLLB.get(iso, "hin_Deva")
    return nllb_code if nllb_code in vocab else "hin_Deva"


def second_translation_resume_keys(dataframe: pd.DataFrame) -> pd.Series:
    """Key second-pass rows by source index and the first-pass values they use."""
    columns = [
        "source_row_index",
        "comment_id",
        "comment_text",
        "translated_comment",
        "translation_status",
    ]
    missing = set(columns).difference(dataframe.columns)
    if missing:
        raise ValueError(
            "Cannot resume second-pass checkpoint; missing columns: "
            f"{sorted(missing)}"
        )
    normalized = dataframe.loc[:, columns].copy()
    for column in columns:
        normalized[column] = normalized[column].astype("string").fillna("<NA>")
    return pd.util.hash_pandas_object(normalized, index=False).astype("string")


def run_second_translation(
    detected_df: pd.DataFrame,
    checkpoint_path: Path,
    device: torch.device,
    batch_size: int = 8,
    num_beams: int = 1,
    checkpoint_every_seconds: int = 60,
    non_indic_backend: str = "nllb",
    local_only: bool = False,
) -> pd.DataFrame:
    """Translate all detected rows with checkpointing, error isolation, and single-model loading."""
    result = detected_df.copy()
    result["translation_model"] = ""
    result["second_translated_comment"] = ""
    result["second_translation_status"] = "pending"

    if checkpoint_path.is_file():
        prev = pd.read_csv(checkpoint_path, low_memory=False)
        if {"source_row_index", "second_translated_comment", "second_translation_status"} <= set(
            prev.columns
        ):
            done_mask = prev["second_translation_status"].isin(["completed", "already_english"])
            previous_done = prev.loc[done_mask].copy()
            previous_done["_resume_key"] = second_translation_resume_keys(previous_done)
            if previous_done["_resume_key"].duplicated().any():
                raise ValueError("Second-pass checkpoint has duplicate resume keys.")

            result["_resume_key"] = second_translation_resume_keys(result)
            done_map = previous_done.set_index("_resume_key")
            matched = result["_resume_key"].isin(done_map.index)
            for col in ["translation_model", "second_translated_comment", "second_translation_status"]:
                if col in done_map.columns:
                    result.loc[matched, col] = (
                        result.loc[matched, "_resume_key"].map(done_map[col]).fillna("").to_numpy()
                    )
            print(f"Resumed {int(matched.sum())} completed rows from {checkpoint_path}")
            result.drop(columns="_resume_key", inplace=True)

    # 1. Pure-English unsupported rows recovered without MT distortion
    passthrough_mask = (result["engine"] == "passthrough_english") & (
        result["second_translation_status"] == "pending"
    )
    if passthrough_mask.any():
        result.loc[passthrough_mask, "second_translated_comment"] = result.loc[
            passthrough_mask, "comment_text"
        ]
        result.loc[passthrough_mask, "translation_model"] = "passthrough_english"
        result.loc[passthrough_mask, "second_translation_status"] = "already_english"
        atomic_write_csv(result, checkpoint_path)

    # 2. Romanized / code-mixed Indic & Telugu via `altslate/indic-chat-mt-small`
    indic_todo = result.index[
        (result["engine"] == "indic_chat_mt") & (result["second_translation_status"] == "pending")
    ].tolist()
    if indic_todo:
        common = {"local_files_only": local_only}
        tok = AutoTokenizer.from_pretrained(INDIC_CHAT_MT_MODEL_NAME, **common)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(INDIC_CHAT_MT_MODEL_NAME, **common).to(device).eval()
        print(f"Loaded {INDIC_CHAT_MT_MODEL_NAME} on {device} for {len(indic_todo)} rows.")

        result.loc[indic_todo, "_mt_lang"] = [
            indic_mt_lang_code(val) for val in result.loc[indic_todo, "detected_source_lang"]
        ]
        last_ckpt = time.monotonic()
        step_size = batch_size * 4

        for lang_code, group in result.loc[indic_todo].groupby("_mt_lang"):
            ordered_indices = (
                group["comment_text"].fillna("").astype(str).str.len().sort_values().index.tolist()
            )
            for start in tqdm(
                range(0, len(ordered_indices), step_size),
                desc=f"IndicChatMT [{lang_code}]",
            ):
                sub_indices = ordered_indices[start:start + step_size]
                texts = result.loc[sub_indices, "comment_text"].fillna("").astype(str).tolist()
                try:
                    preds = translate_with_indic_chat_mt(
                        texts,
                        lang_code=lang_code,
                        tokenizer=tok,
                        model=mdl,
                        device=device,
                        batch_size=batch_size,
                        num_beams=num_beams,
                    )
                    result.loc[sub_indices, "second_translated_comment"] = preds
                    result.loc[sub_indices, "translation_model"] = INDIC_CHAT_MT_MODEL_NAME
                    result.loc[sub_indices, "second_translation_status"] = "completed"
                except Exception as batch_error:
                    logger.warning("IndicChatMT batch error (%s): %s", lang_code, batch_error)
                    for row_i, single_txt in zip(sub_indices, texts):
                        try:
                            pred = translate_with_indic_chat_mt(
                                [single_txt],
                                lang_code=lang_code,
                                tokenizer=tok,
                                model=mdl,
                                device=device,
                                batch_size=1,
                                num_beams=num_beams,
                            )[0]
                            result.at[row_i, "second_translated_comment"] = pred
                            result.at[row_i, "translation_model"] = INDIC_CHAT_MT_MODEL_NAME
                            result.at[row_i, "second_translation_status"] = "completed"
                        except Exception as row_error:
                            logger.error("IndicChatMT row %s failed: %s", row_i, row_error)
                            result.at[row_i, "second_translation_status"] = "failed"

                if time.monotonic() - last_ckpt >= checkpoint_every_seconds:
                    atomic_write_csv(result.drop(columns=["_mt_lang"], errors="ignore"), checkpoint_path)
                    last_ckpt = time.monotonic()

        result = result.drop(columns=["_mt_lang"], errors="ignore")
        atomic_write_csv(result, checkpoint_path)
        del mdl, tok
        release_model()

    # 3. Non-Indic & native scripts (incl. Odia, Norwegian, Albanian) via NLLB-200 or M2M100
    other_todo = result.index[
        (result["engine"] == "nllb") & (result["second_translation_status"] == "pending")
    ].tolist()
    if other_todo:
        use_nllb = non_indic_backend == "nllb"
        if use_nllb:
            common = {"local_files_only": local_only}
            tok = AutoTokenizer.from_pretrained(NLLB_MODEL_NAME, **common)
            mdl = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL_NAME, **common).to(device).eval()
            vocab = tok.get_vocab()
            model_label = NLLB_MODEL_NAME
            print(f"Loaded {NLLB_MODEL_NAME} on {device} for {len(other_todo)} rows.")
            result.loc[other_todo, "_mt_lang"] = [
                resolve_nllb_code(val, vocab)
                for val in result.loc[other_todo, "detected_source_lang"]
            ]
        else:
            tok, mdl, device = load_m2m100(os.getenv("HF_TOKEN"))
            model_label = M2M_MODEL_NAME
            result.loc[other_todo, "_mt_lang"] = [
                mixlid_label_to_iso(val) if "_" in val else val
                for val in result.loc[other_todo, "detected_source_lang"]
            ]

        last_ckpt = time.monotonic()
        step_size = batch_size * 4
        for lang_code, group in result.loc[other_todo].groupby("_mt_lang"):
            if not use_nllb and not supports_m2m_language(tok, lang_code):
                logger.warning("M2M100 does not support %s; marking unsupported.", lang_code)
                result.loc[group.index, "second_translation_status"] = "unsupported"
                continue
            ordered_indices = (
                group["comment_text"].fillna("").astype(str).str.len().sort_values().index.tolist()
            )
            for start in tqdm(
                range(0, len(ordered_indices), step_size),
                desc=f"OtherMT [{lang_code}]",
            ):
                sub_indices = ordered_indices[start:start + step_size]
                texts = result.loc[sub_indices, "comment_text"].fillna("").astype(str).tolist()
                try:
                    preds = translate_with_nllb_or_m2m(
                        texts,
                        nllb_or_iso_lang=lang_code,
                        tokenizer=tok,
                        model=mdl,
                        device=device,
                        use_nllb=use_nllb,
                        batch_size=batch_size,
                        num_beams=num_beams,
                    )
                    result.loc[sub_indices, "second_translated_comment"] = preds
                    result.loc[sub_indices, "translation_model"] = model_label
                    result.loc[sub_indices, "second_translation_status"] = "completed"
                except Exception as batch_error:
                    logger.warning("OtherMT batch error (%s): %s", lang_code, batch_error)
                    for row_i, single_txt in zip(sub_indices, texts):
                        try:
                            pred = translate_with_nllb_or_m2m(
                                [single_txt],
                                nllb_or_iso_lang=lang_code,
                                tokenizer=tok,
                                model=mdl,
                                device=device,
                                use_nllb=use_nllb,
                                batch_size=1,
                                num_beams=num_beams,
                            )[0]
                            result.at[row_i, "second_translated_comment"] = pred
                            result.at[row_i, "translation_model"] = model_label
                            result.at[row_i, "second_translation_status"] = "completed"
                        except Exception as row_error:
                            logger.error("OtherMT row %s failed: %s", row_i, row_error)
                            result.at[row_i, "second_translation_status"] = "failed"

                if time.monotonic() - last_ckpt >= checkpoint_every_seconds:
                    atomic_write_csv(result.drop(columns=["_mt_lang"], errors="ignore"), checkpoint_path)
                    last_ckpt = time.monotonic()

        result = result.drop(columns=["_mt_lang"], errors="ignore")
        atomic_write_csv(result, checkpoint_path)
        del mdl, tok
        release_model()

    return result


def validate_second_translation(
    input_df: pd.DataFrame,
    output_df: pd.DataFrame,
) -> None:
    """Validate source alignment, non-modification of original columns, and completeness."""
    if output_df["source_row_index"].duplicated().any():
        raise RuntimeError("Duplicate source_row_index detected in second_translation output.")
    if not output_df["source_row_index"].is_monotonic_increasing:
        raise RuntimeError("Row order in second_translation output is not monotonic.")

    aligned_input = input_df.iloc[output_df["source_row_index"].to_numpy()]
    for column in ["comment_id", "comment_text", "language", "translated_comment", "translation_status"]:
        if column in input_df.columns:
            lhs = output_df[column].astype("string").fillna("<NA>").to_numpy()
            rhs = aligned_input[column].astype("string").fillna("<NA>").to_numpy()
            if not (lhs == rhs).all():
                raise RuntimeError(f"Original column '{column}' was altered during processing.")


def main() -> None:
    """CLI entry point for second-pass detection and translation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify input CSV and cached models without writing outputs.",
    )
    parser.add_argument(
        "--detect-only",
        action="store_true",
        help="Run MixLID + Indic Chat LID detection only, without running translation.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional number of input rows to inspect/translate for quick testing.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Generation mini-batch size (default: 8).",
    )
    parser.add_argument(
        "--num-beams",
        type=int,
        default=1,
        help="Beam count for seq2seq decoding on CPU (default: 1 greedy; set 2-4 for beam search).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="CPU threads for PyTorch inference.",
    )
    parser.add_argument(
        "--non-indic-backend",
        choices=["nllb", "m2m100"],
        default="nllb",
        help="Translation model for non-Indic and native-script rows (default: nllb).",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load Hugging Face models strictly from local cache.",
    )
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_path = find_data_file("youtube_comments_translated.csv")
    output_dir = input_path.parent
    suffix = f"_sample{args.sample_size}" if args.sample_size else ""
    lid_checkpoint_path = output_dir / f"second_translation_lid_checkpoint{suffix}.csv"
    lid_manifest_path = output_dir / f"second_translation_lid_checkpoint{suffix}.json"
    checkpoint_path = output_dir / f"second_translation_checkpoint{suffix}.csv"
    output_path = output_dir / (
        f"second_translation{suffix}.csv" if args.sample_size else "second_translation.csv"
    )
    log_path = output_dir / "second_translation_errors.log"
    configure_logging(log_path)

    comments = pd.read_csv(input_path, low_memory=False)
    required_cols = {"comment_text", "language", "translated_comment", "translation_status"}
    missing_cols = required_cols.difference(comments.columns)
    if missing_cols:
        raise ValueError(f"{input_path} is missing required columns: {sorted(missing_cols)}")

    if args.sample_size:
        comments = comments.head(args.sample_size).copy()

    print(f"Loaded {len(comments)} rows from {input_path}")
    print("First-pass status breakdown:")
    print(comments["translation_status"].value_counts(dropna=False).to_string())

    if args.check_only:
        for repo in [
            MIXLID_MODEL_NAME,
            INDIC_SEQ_LID_MODEL_NAME,
            INDIC_WORD_LID_MODEL_NAME,
            INDIC_CHAT_MT_MODEL_NAME,
            NLLB_MODEL_NAME if args.non_indic_backend == "nllb" else M2M_MODEL_NAME,
        ]:
            AutoTokenizer.from_pretrained(repo, local_files_only=args.local_files_only)
            print(f"  Verified tokenizer cached: {repo}")
        print("Preflight check passed; no files written.")
        return

    detected_df = detect_target_rows(
        comments,
        device=device,
        lid_checkpoint_path=lid_checkpoint_path,
        lid_manifest_path=lid_manifest_path,
        local_only=args.local_files_only,
    )
    print("\nDetected rows by category:")
    print(detected_df["detection_category"].value_counts(dropna=False).to_string())
    print("\nDetected rows by engine:")
    print(detected_df["engine"].value_counts(dropna=False).to_string())

    if args.detect_only:
        print("Detection-only mode complete.")
        return

    final_df = run_second_translation(
        detected_df,
        checkpoint_path=checkpoint_path,
        device=device,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
        non_indic_backend=args.non_indic_backend,
        local_only=args.local_files_only,
    )
    validate_second_translation(comments, final_df)
    atomic_write_csv(final_df, output_path)

    print("\nSecond-pass translation status summary:")
    print(final_df["second_translation_status"].value_counts(dropna=False).to_string())
    print(f"Saved {len(final_df)} rows to: {output_path}")


if __name__ == "__main__":
    main()
