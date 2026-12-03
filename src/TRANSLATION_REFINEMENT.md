# Translation Refinement – Second-pass Translation Pipeline

**Project:** Text Project  
**Primary language:** English  
**Framework:** Hugging Face Transformers  
**Existing translation model:** `facebook/m2m100_418M`

---

## 1. Project Context

This project processes multilingual YouTube comments for subsequent text analysis, including sentiment, toxicity, spam, and cyberbullying-related exploration.

The dataset has already undergone a first-pass translation using Hugging Face.

The existing implementation is located at:

`src/translation.py`

The current translation pipeline uses:

- Model: `facebook/m2m100_418M`
- Source text column: `comment_text`
- Language metadata: `language`
- First-pass translation column: `translated_comment`
- Translation status column: `translation_status`
- Checkpoint: `youtube_comments_checkpoint.csv`
- Final output: `youtube_comments_translated.csv`

The existing pipeline also uses FLORES-101 for language validation.

The second-pass pipeline must build upon this existing implementation without disrupting it.

## 2. Main Objective

Develop a second-pass translation and refinement pipeline to improve the semantic accuracy of the existing English translations.

The primary focus is to identify and correct:

1. Foreign-language words or phrases embedded in English translations.
2. Untranslated text fragments remaining after the first translation.
3. Code-switching and mixed-language expressions.
4. Transliteration-only expressions that have not been semantically translated.
5. Incorrect or incomplete translations.
6. Contextually inaccurate expressions.
7. Translation errors involving informal language, slang, and internet expressions.

This task is not intended to blindly translate all comments again.

Only comments requiring additional refinement should undergo further processing.

The final output must be a separate refined dataset.

## 3. Mandatory Project Inspection

Before implementing anything, inspect the actual repository.

Read:
- `AGENTS.md`, if present.
- `README.md`.
- `src/translation.py`.
- Existing notebooks under `notebook/`.
- `requirements.txt`.

Inspect the actual files available under `data/` and any existing alternative data directory.

Identify:

- The original dataset.
- The first-pass checkpoint.
- The completed first-pass translation output.
- Actual CSV column names and data types.
- Dataset size.
- Language distribution.
- Existing translation statuses.
- Existing row identifiers or unique keys.

Do not assume that all files or columns exist.

Do not overwrite existing data.

Do not modify `src/translation.py` unless there is a demonstrated technical requirement.

First deliver an inspection report and implementation proposal.

## 4. Refinement Categories

### 4.1 Residual Foreign-language Expressions

Identify non-English expressions that remain in `translated_comment`.

Examples:

Original:
"I really like this product nhưng giá hơi đắt."

First-pass:
"I really like this product nhưng giá hơi đắt."

Expected:
"I really like this product, but the price is a little expensive."

The system should detect and translate the untranslated Vietnamese fragment while preserving the meaning of the original sentence.

Apply the same principle to other supported languages.

### 4.2 Code-switching

Identify comments that combine multiple languages within the same sentence.

Examples include:

- English mixed with Vietnamese.
- English mixed with Indonesian.
- English mixed with Japanese.
- English mixed with Korean.
- English mixed with other languages supported by the existing language mapping.

Do not assume that a comment belongs entirely to one language simply because its `language` column contains one language code.

Use both the original comment and first-pass translation to identify potential language inconsistencies.

### 4.3 Transliteration and Romanization

This is a particularly important refinement category.

Identify expressions represented phonetically rather than semantically.

Examples include:

- Japanese written in Romaji.
- Korean written in Latin characters.
- Chinese represented through Pinyin.
- Other romanized or phonetic expressions.
- Informal phonetic spellings and internet expressions.

The system must distinguish between:

**A. Semantic translation**

The expression has already been translated into English.

No additional processing is necessary.

**B. Transliteration**

The expression represents the pronunciation of a foreign-language expression rather than its meaning.

Attempt to identify the intended original expression using the original comment, language metadata, and surrounding context.

If the intended meaning can be reliably recovered, translate it into natural English.

**C. Ambiguous transliteration**

The phonetic expression has multiple possible meanings or cannot be reliably recovered.

Do not invent a translation.

Preserve the expression and mark it for manual review.

Important: Latin-script languages cannot reliably be identified through character or Unicode-script detection alone. Use contextual language identification and source-language information where available.

### 4.4 Contextual and Semantic Errors

Identify first-pass translations that:

- Lose the original meaning.
- Misinterpret slang or idioms.
- Produce unnatural or incorrect English.
- Fail to preserve negation.
- Lose emotional tone.
- Misinterpret sarcasm when sufficient context exists.
- Translate proper nouns or named entities incorrectly.

Use the complete original comment as the primary semantic reference.

The first-pass translation should be used for comparison, not treated as ground truth.

## 5. Detection and Refinement Architecture

Implement a separate second-pass pipeline.

Suggested processing architecture:

**Stage 1 – Data Loading**

Load:
- Original `youtube_comments.csv`.
- First-pass `youtube_comments_translated.csv`.
- Existing checkpoint when applicable.

**Stage 2 – Record Matching**

Match original comments and translated comments using stable row identifiers.

If no unique identifier exists:
- Inspect whether the row order is preserved.
- Use a deterministic row index or generated identifier.
- Validate row counts and matching before proceeding.
- Do not rely on comment text alone because duplicate comments may exist.

**Stage 3 – Translation Quality Inspection**

Inspect each record using:

- Original `comment_text`.
- First-pass `translated_comment`.
- Original `language`.
- Existing `translation_status`.

Identify potential refinement cases.

**Stage 4 – Classification**

Classify each record into one or more categories:

- `untranslated_fragment`
- `code_switching`
- `transliteration`
- `semantic_error`
- `contextual_error`
- `already_correct`
- `ambiguous`
- `unsupported_language`

A record may belong to multiple categories.

**Stage 5 – Refinement Decision**

Determine whether the record requires additional translation.

Do not modify already-correct translations unnecessarily.

**Stage 6 – Translation Refinement**

For records requiring refinement:

1. Refer to the complete original comment.
2. Examine the first-pass translation.
3. Identify the problematic expression.
4. Recover its meaning using context where possible.
5. Generate a corrected English translation.
6. Preserve the original intent and tone.

**Stage 7 – Validation**

Compare the refined translation with the original and first-pass versions.

Validate completeness, semantic consistency, and data integrity.

**Stage 8 – Output**

Save the refined dataset separately.

## 6. Model Selection and Translation Strategy

The existing Hugging Face model is:

`facebook/m2m100_418M`

Do not automatically replace this model.

First investigate whether it can be reused effectively for the identified refinement cases.

Evaluate the following approaches:

### Approach A – Reuse M2M100

Use the existing model for targeted retranslation.

Advantages:
- Existing dependencies.
- Existing language mapping.
- No need to download another large model.
- No additional model architecture.

Limitations:
- Mixed-language comments may remain partially untranslated.
- Transliteration recovery may be unreliable.
- Semantic correction is not guaranteed.

### Approach B – Additional Multilingual Model

Investigate alternative multilingual translation models when M2M100 cannot handle specific cases.

Priorities:
- Free and locally executable.
- Multilingual support.
- Suitable for CPU execution.
- Reasonable RAM consumption.
- Compatible with the existing Python environment.

Do not introduce a second large model without demonstrating its benefits.

### Approach C – Hybrid Refinement

Consider a hybrid workflow:

1. Use lightweight detection to identify suspicious translations.
2. Use M2M100 for supported translation cases.
3. Use a more suitable multilingual model only for unresolved cases.
4. Flag ambiguous expressions for manual review.

Prefer this approach if it improves accuracy without excessive computational overhead.

No paid API or external paid service should be introduced without explicit approval.

## 7. Output Dataset Specification

Create a new dataset:

`youtube_comments_refined.csv`

Keep the existing first-pass dataset unchanged.

Preserve all original columns and relevant metadata.

Add the following fields:

| Column | Description |
|---|---|
| `translated_comment` | Original first-pass translation |
| `translation_refined` | Final refined English translation |
| `refinement_status` | Refinement processing status |
| `refinement_reason` | Reason for refinement |
| `detected_languages` | Identified residual languages |
| `needs_manual_review` | Whether human verification is required |

Suggested refinement statuses:

- `unchanged`
- `refined`
- `partially_refined`
- `needs_review`
- `failed`

Do not overwrite `translated_comment`.

Do not remove original labels or metadata.

Do not silently discard records.

Avoid introducing redundant columns if equivalent fields already exist.

## 8. Checkpointing and Recovery

The dataset contains approximately 45,000 multilingual comments.

The second-pass pipeline must support:

- Batch processing.
- Periodic checkpoint saving.
- Resuming interrupted execution.
- Skipping successfully completed records.
- Retrying failed records.
- Avoiding unnecessary model reloading.
- Logging processing errors.
- Recovering from partial execution.

Use a separate checkpoint:

`youtube_comments_refinement_checkpoint.csv`

Never reuse the first-pass checkpoint.

Ensure that a failed batch does not corrupt previously completed records.

Use atomic checkpoint writes where practical.

## 9. Hardware and Performance Constraints

Development environment:

- Windows 11.
- Python virtual environment: `.venv`.
- CPU-based execution.
- 32 GB RAM.
- No NVIDIA GPU.

Optimize for CPU inference and memory efficiency.

Requirements:

- Avoid loading multiple large models simultaneously unless necessary.
- Use appropriate batch sizes.
- Avoid unnecessary full-dataset copies in memory.
- Release model resources when switching models.
- Monitor memory consumption and processing speed.
- Support resumable execution.

Benchmark a representative sample before selecting final model configurations.

## 10. Quality Assurance

The refinement pipeline must include data integrity checks.

Verify:

1. Original row count is preserved.
2. Original row order is preserved.
3. No duplicate or missing records are introduced.
4. Original `comment_text` remains unchanged.
5. First-pass `translated_comment` remains unchanged.
6. Refined translations are non-empty for valid comments.
7. Correct English translations remain unchanged where possible.
8. Unresolved transliterations are flagged.
9. Unsupported languages are reported.
10. Checkpoint recovery works correctly.

Create a comparison sample with:

| Field | Description |
|---|---|
| Original | Original comment |
| First pass | Hugging Face translation |
| Refined | Second-pass translation |
| Category | Detected error category |
| Status | Refinement result |

Manually inspect representative samples from different languages and refinement categories.

Do not use model-generated confidence scores as proof of translation accuracy. If confidence is implemented, document how it is calculated and calibrated.

## 11. Code Organization

Follow the existing repository structure.

Suggested modules:

```text
src/
├── translation.py
├── translation_refinement.py
├── translation_detection.py
└── translation_validation.py
```

These modules are suggestions, not mandatory requirements.

Inspect existing architecture before deciding whether additional modules are necessary.

Keep the original first-pass translation pipeline independent and functional.

Do not duplicate existing functionality unnecessarily.

## 12. Agent Execution Protocol

Work in separate phases.

### Phase 1 – Inspection

- Inspect the repository.
- Inspect the original and translated datasets.
- Understand the existing M2M100 implementation.
- Analyze residual translation problems.
- Identify limitations of the current translation model.

Deliverable: Inspection report.

Do not modify files or start translation.

### Phase 2 – Sample Analysis

Select a representative sample covering:

- Different source languages.
- Latin-script languages.
- Non-Latin-script languages.
- Code-switching.
- Transliteration.
- Already-correct English translations.
- Incorrect or incomplete translations.

Estimate the frequency of each error category.

Deliverable: Sample analysis and proposed refinement strategy.

### Phase 3 – Architecture Proposal

Propose:
- Detection methods.
- Model selection.
- Translation workflow.
- Checkpoint design.
- Output schema.
- Expected RAM usage.
- Estimated processing time.

Do not start full-scale processing.

### Phase 4 – Implementation

After the approach is approved:

- Implement the second-pass pipeline.
- Implement error detection.
- Implement targeted refinement.
- Add checkpointing.
- Add validation.
- Preserve existing files and outputs.

### Phase 5 – Testing

Test on a small representative sample first.

Compare first-pass and refined translations.

Verify data integrity and translation quality.

Report limitations and unresolved cases.

### Phase 6 – Full Execution

Only after successful testing and approval:

- Process the full dataset.
- Generate `youtube_comments_refined.csv`.
- Generate a processing report.
- Preserve checkpoints for recovery.

## 13. Final Deliverables

The completed implementation must provide:

1. A separate second-pass translation pipeline.
2. A translation error detection component.
3. A refined translation dataset.
4. A separate checkpoint.
5. A refinement log.
6. A first-pass versus second-pass comparison sample.
7. A quality assessment report.
8. Processing statistics and unresolved cases.

## 14. Core Principles

- Semantic accuracy is more important than translation coverage.
- The original comment is the primary source of truth.
- The first-pass translation is a reference, not ground truth.
- Do not translate already-correct text unnecessarily.
- Do not mistake proper nouns or intentional foreign expressions for translation errors.
- Do not treat transliteration as semantic translation.
- Do not hallucinate meanings for ambiguous expressions.
- Preserve all original data.
- Prioritize free and resource-efficient solutions.
- Never start full-scale processing without sample validation.

**The ultimate goal is to produce a more accurate English dataset while maintaining complete traceability between the original comments, first-pass translations, and refined translations.**
