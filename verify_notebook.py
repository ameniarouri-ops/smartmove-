import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK_DIR = ROOT / "notebooks"

print("=" * 65)
print("SMARTMOVE - NOTEBOOK VERIFICATION")
print("=" * 65)

if not NOTEBOOK_DIR.exists():
    print(f"[FAIL] Notebook directory not found: {NOTEBOOK_DIR}")
    sys.exit(1)

notebooks = sorted(NOTEBOOK_DIR.glob("*.ipynb"))

if not notebooks:
    print("[FAIL] No .ipynb files found in notebooks/")
    sys.exit(1)

print(f"\nFound {len(notebooks)} notebook(s).\n")

has_failure = False

for path in notebooks:
    print("-" * 65)
    print(f"NOTEBOOK: {path.name}")

    try:
        with path.open("r", encoding="utf-8") as file:
            notebook = json.load(file)
    except Exception as error:
        print(f"[FAIL] Cannot read notebook: {error}")
        has_failure = True
        continue

    if "cells" not in notebook or not isinstance(notebook["cells"], list):
        print("[FAIL] Invalid notebook structure: missing cells")
        has_failure = True
        continue

    cells = notebook["cells"]
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    markdown_cells = [c for c in cells if c.get("cell_type") == "markdown"]

    executed = [
        c for c in code_cells
        if c.get("execution_count") is not None
    ]

    unexecuted = len(code_cells) - len(executed)

    outputs = [
        output
        for cell in code_cells
        for output in cell.get("outputs", [])
    ]

    errors = [
        output
        for output in outputs
        if output.get("output_type") == "error"
    ]

    output_count = len(outputs)

    print(f"Code cells       : {len(code_cells)}")
    print(f"Markdown cells   : {len(markdown_cells)}")
    print(f"Executed cells   : {len(executed)}")
    print(f"Unexecuted cells : {unexecuted}")
    print(f"Saved outputs    : {output_count}")
    print(f"Execution errors : {len(errors)}")

    if not code_cells:
        print("[FAIL] No code cells found.")
        has_failure = True
    elif not executed:
        print("[FAIL] No executed code cells found.")
        has_failure = True
    elif errors:
        print("[FAIL] Notebook contains execution errors.")
        has_failure = True
    else:
        print("[PASS] Notebook is valid and has executed cells.")

    if unexecuted:
        print(f"[WARNING] {unexecuted} code cell(s) have not been executed.")

    for error in errors:
        print("\nError details:")
        print("".join(error.get("traceback", []))[-1500:])

    print()

print("=" * 65)

if has_failure:
    print("RESULT: VERIFICATION FAILED")
    sys.exit(1)

print("RESULT: BASIC NOTEBOOK VERIFICATION PASSED")
print("Note: This does not prove that results are academically correct.")
