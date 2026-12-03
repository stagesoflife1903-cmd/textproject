# Translation Refinement – Text Project

## 1. Objective

Improve the existing English translations of the multilingual YouTube comments dataset (~45,000 rows).

The first-pass translation has already been completed using Hugging Face (`facebook/m2m100_418M`).

The goal is to refine only translations that are incomplete, incorrect, or contain untranslated expressions.

Prioritize **large LLMs such as Google Gemini** for difficult translation cases instead of introducing multiple additional local translation models.

## 2. Repository Inspection

Before implementation, inspect:

- `AGENTS.md` (if available)
- `README.md`
- `src/translation.py`
- Relevant notebooks
- `requirements.txt`
- Existing datasets and checkpoints

Identify the original dataset, first-pass output, actual column names, row counts, language distribution, and translation statuses.

Do not assume file names or schemas without checking.

Do not overwrite original data or modify `src/translation.py` unless technically necessary.

First provide an inspection report and implementation proposal. Do not start full-scale processing.

## 3. Cases Requiring Refinement

Pay particular attention to:

1. Untranslated foreign-language words or phrases embedded in English translations.
2. Code-switching and mixed-language comments.
3. Romanized or transliterated expressions, including Japanese Romaji, Korean romanization, and Chinese Pinyin.
4. Informal phonetic spelling, slang, and Internet expressions.
5. Incorrect, incomplete, or contextually inaccurate translations.

**Important:** Some records have `language = English` but may still contain foreign-language expressions or romanization.

Do not rely exclusively on the language metadata or Unicode/script detection.

Distinguish between:

- Correct English: Leave unchanged.
- Foreign-language fragments: Translate into natural English.
- Romanization: Recover the intended meaning using the original language and context.
- Ambiguous expressions: Do not invent meanings. Keep them unresolved until they can be reliably processed.

Preserve proper nouns, usernames, brand names, and intentional foreign expressions.

## 4. Refinement Architecture

Use a lightweight hybrid approach:

1. Load the original comments and first-pass translations.
2. Detect potentially problematic records using lightweight checks.
3. Skip translations that are already correct.
4. Send selected records to Google Gemini for contextual analysis and refinement.
5. Provide both `comment_text` and `translated_comment` to Gemini.
6. Use the original comment as the primary source of meaning.
7. Use M2M100 or NLLB only when they provide a clear advantage for specific cases.
8. Retry unresolved cases within configured limits.

Gemini should handle:

- Mixed-language expressions.
- Untranslated foreign-language fragments.
- Romanization and transliteration.
- Slang and informal expressions.
- Semantic and contextual translation errors.

### Gemini Instructions

The translation prompt must require Gemini to:

- Produce natural English translations.
- Preserve the meaning and tone of the original comment.
- Translate meaningful foreign-language fragments, including romanized expressions.
- Preserve English expressions that are already correct.
- Preserve negation, emotions, slang, and contextual meaning.
- Avoid translating proper nouns incorrectly.
- Never invent missing context or uncertain meanings.
- Return structured JSON that can be validated before saving.

## 5. Gemini API Configuration

- Use the official Gemini API.
- Store `GEMINI_API_KEY` in environment variables.
- Never hardcode API keys or commit them to GitHub.
- Check currently available models, quotas, rate limits, and pricing.
- Prioritize free-tier availability where applicable.
- Estimate API costs before processing the full dataset.
- Support batching, retries, timeouts, and rate-limit handling.
- Do not automatically switch to paid models without approval.

## 6. Output Dataset

Generate:

`youtube_comments_refined.csv`

Preserve all original columns and metadata.

Add only the necessary fields:

| Column | Description |
|---|---|
| `translation_refined` | Final English translation |
| `refinement_status` | `unchanged`, `refined`, or `restored_original` |
| `refinement_reason` | Short explanation when applicable |

Do not modify:

- `comment_text`
- `translated_comment`
- Original sentiment, toxicity, and spam labels.

### Important Finalization Rules

- Do not include `needs_review` records in the final dataset.
- If machine translation incorrectly modifies an originally correct English comment, restore the original `comment_text`.
- Do not silently discard records.
- Never fabricate translations for ambiguous expressions.
- Keep unresolved records in the checkpoint for further processing.
- Do not declare the dataset complete until all records have valid, verified processing outcomes.

## 7. Checkpoint and Data Integrity

Keep the file structure minimal.

Use one refinement checkpoint that supports:

- Periodic saving.
- Resume after interruption.
- Skipping completed records.
- Retrying failed records.
- Safe file writing.
- Avoiding unnecessary model reloads.

Match records using stable row identifiers. If unavailable, validate row order and row counts before merging. Do not match using comment text alone because duplicate comments may exist.

Before exporting, verify:

1. Original row count and order are preserved.
2. No records are missing or duplicated.
3. Original comments remain unchanged.
4. First-pass translations remain unchanged.
5. Final translations are non-empty for valid comments.
6. Correct English comments are preserved.
7. No unresolved records remain in the final output.

## 8. Code Organization

Prefer a single new module:

`src/translation_refinement.py`

Reuse existing functions and configurations whenever practical.

Avoid unnecessary modules, duplicated functionality, and excessive intermediate files.

Keep the original first-pass pipeline independent.

## 9. Environment and Performance

- Windows 11
- Python virtual environment: `.venv`
- CPU-based execution
- 32 GB RAM
- No NVIDIA GPU

Optimize memory usage and API request efficiency.

Benchmark a representative sample before full-scale execution.

## 10. Execution Phases

**Phase 1 – Inspection**
- Inspect the repository and datasets.
- Understand the existing first-pass pipeline.
- Identify potential refinement issues.
- Provide an inspection report.

**Phase 2 – Sample Analysis**
- Select representative multilingual samples.
- Include English, code-switching, romanization, and untranslated fragments.
- Evaluate Gemini's translation quality.
- Estimate API usage and costs.

**Phase 3 – Implementation**
- Implement the refinement pipeline.
- Integrate Gemini API.
- Add checkpointing and validation.

**Phase 4 – Testing**
- Test on a small representative sample.
- Compare original, first-pass, and refined translations.
- Verify translation quality and data integrity.

**Phase 5 – Full Execution**
- Only proceed after successful testing and approval.
- Process the complete dataset.
- Generate `youtube_comments_refined.csv`.

## Core Principles

- Semantic accuracy is more important than translation coverage.
- The original comment is the primary source of truth.
- First-pass translations are references, not ground truth.
- Do not unnecessarily modify correct English translations.
- Use Gemini for difficult multilingual and contextual cases.
- Avoid unnecessary local models and excessive files.
- Never hallucinate ambiguous meanings.
- Preserve all original data.
- Never declare completion while unresolved records remain.
