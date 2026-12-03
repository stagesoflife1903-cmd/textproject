
# AGENTS.md

## 1. Project Overview
- Understand the project before making changes.
- This project focuses on multilingual text processing,
  translation, and data analysis.
- Main language: Python.
- Read README.md before modifying the code.

## 2. Working Principles
- Inspect the existing codebase before making changes.
- Do not rewrite existing code unnecessarily.
- Preserve existing functionality.
- Avoid duplicating functions or modules.
- Explain the purpose of significant changes.
- Ask before deleting important files or data.

## 3. Code Standards
- Use clear and descriptive variable names.
- Follow PEP 8 conventions.
- Write reusable functions.
- Add docstrings where appropriate.
- Handle exceptions explicitly.
- Avoid hardcoding file paths.

## 4. Data Management
- Never overwrite original datasets.
- Keep raw data separate from processed data.
- Use checkpointing for long-running processes.
- Support resuming interrupted tasks.
- Validate data before processing.
- Do not commit large datasets or sensitive files.

## 5. Translation Pipeline
- Inspect translation.py before modifying it.
- Preserve language mapping logic.
- Support batch processing.
- Implement checkpoint and resume mechanisms.
- Log translation errors.
- Avoid unnecessary model reloading.

## 6. Performance
- Consider CPU and RAM limitations.
- Avoid loading unnecessary models or datasets.
- Optimize batch size based on available resources.
- Prefer memory-efficient data processing.

## 7. Git Workflow
- Check git status before making changes.
- Never use git reset --hard without permission.
- Never force push without permission.
- Do not commit .env, virtual environments,
  raw datasets, or sensitive information.
- Provide a summary of modified files.

## 8. Agent Workflow
Before implementation:
1. Inspect relevant files.
2. Understand dependencies.
3. Identify potential risks.
4. Propose an implementation plan.

After implementation:
1. Run relevant tests.
2. Check for regressions.
3. Explain what changed.
4. List remaining issues.
