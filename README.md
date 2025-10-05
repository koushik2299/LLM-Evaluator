
# LLM Output Evaluator — Content Generation (v1)

This Streamlit app lets you paste multiple LLM outputs for the **same prompt** and compares them on:
- **Readability** (Flesch Reading Ease, FK Grade)
- **Simplicity** (grade-level target mapping)
- **Engagement** (storytelling & audience cues)
- **Structure** (bullets, lists, paragraphs)
- **Keyword Coverage** (optional checklist of key ideas)

## Quick start
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Suggested universal prompt (example)
```
Explain climate change to a 10-year-old in a clear and engaging way.
```

## Notes
- Metrics are **heuristics**; use this for **content generation** comparisons.
- For factual tasks (RAG, citations), add v2 evaluators (entailment/claim checks).
- Tune metric **weights** in the sidebar to match your priorities.

Generated on 2025-10-04T19:34:46.275858.
