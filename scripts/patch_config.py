"""
Adds the new settings to your existing src/config.py (safe to run twice; keeps your TITLE_OVERRIDES etc.).

    python scripts/patch_config.py
"""
from pathlib import Path

MARKER = "# --- Phase 4 settings ---"
BLOCK = f'''
{MARKER}
# (appended by scripts/patch_config.py)
TOOL_TEXT_WORDS = 100           # words per chunk shown to the LLM in search results (smaller = fewer tokens)
MAX_PAGE_WORDS = 800            # cap for get_page output (page 1 = abstract + intro fits; fewer tokens re-sent each step)
ALLOW_PARTIAL_ANSWERS = True    # keep verified claims when the full answer fails verification

# Evaluation
EVAL_DIR = ROOT / "eval"
DATASET_FILE = EVAL_DIR / "dataset.json"
RESULTS_DIR = EVAL_DIR / "results"
# USD per 1M tokens, used for the "cost per question" column. EDIT to your provider's current price.
PRICE_INPUT_PER_M = 0.15
PRICE_OUTPUT_PER_M = 0.60
'''

path = Path(__file__).resolve().parent.parent / "src" / "config.py"
text = path.read_text(encoding="utf-8")
if MARKER in text:
    print("config.py already patched. Nothing to do.")
else:
    path.write_text(text.rstrip() + "\n" + BLOCK, encoding="utf-8")
    print("config.py patched. Added: ALLOW_PARTIAL_ANSWERS, EVAL_DIR, DATASET_FILE, RESULTS_DIR, prices.")
