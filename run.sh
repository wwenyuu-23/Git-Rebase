#!/usr/bin/env bash
# Run the end-to-end training pipeline from any directory.
#
#   ./run.sh                          use config/modelling.yaml, write to outputs/
#   ./run.sh --output-dir my_run      options are passed to src.run_pipeline
#   PYTHON=/path/to/python ./run.sh   choose the Python interpreter
#
# Relative paths in options are resolved against the repository root.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# A command can exist without working (e.g. the Windows Store "python" shortcut).
is_usable() {
    "$1" -c 'import sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1
}

if [[ -n "${PYTHON:-}" ]]; then
    candidates=("$PYTHON")
else
    candidates=(.venv/bin/python .venv/Scripts/python.exe python python3 py)
fi

python_cmd=""
for candidate in "${candidates[@]}"; do
    if is_usable "$candidate"; then
        python_cmd="$candidate"
        break
    fi
done
if [[ -z "$python_cmd" ]]; then
    echo "[run.sh] ERROR: Python 3.11 or newer not found (tried: ${candidates[*]})." >&2
    exit 1
fi

echo "[run.sh] Project folder: $PWD"
echo "[run.sh] Using $("$python_cmd" --version)"
"$python_cmd" -m src.run_pipeline "$@"
echo "[run.sh] Pipeline finished successfully."
