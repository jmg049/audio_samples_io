#!/usr/bin/env bash
# Run the NumPy tests in src/python.rs.
#
# These tests need a Python with NumPy embedded in the test binary. Plain `cargo test` lists
# them as ignored. This script points PyO3 at a Python that has NumPy and runs them.
#
#   ./numpy_tests.sh                 # uses .venv/bin/python
#   PYTHON=/path/to/python ./numpy_tests.sh
#   ./numpy_tests.sh array_reads     # extra arguments go to `cargo test` as a filter
#
# Make the default environment with: uv venv && uv pip install numpy
set -euo pipefail
cd "$(dirname "$0")"

python="${PYTHON:-.venv/bin/python}"
if [ ! -x "$python" ]; then
    echo "numpy_tests.sh: no Python at $python. Run 'uv venv && uv pip install numpy', or set PYTHON." >&2
    exit 1
fi
if ! "$python" -c 'import numpy' 2>/dev/null; then
    echo "numpy_tests.sh: $python has no NumPy. Install it, or set PYTHON." >&2
    exit 1
fi

# A virtual environment has no libpython of its own: the embedded interpreter loads the base
# Python's library and standard library, and finds NumPy through the environment's site-packages.
base="$("$python" -c 'import sys; print(sys.base_prefix)')"
site="$("$python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"

# PyO3's build script runs in its own folder, so the path has to be absolute. The link itself is
# kept: resolving it would leave the virtual environment.
PYO3_PYTHON="$(cd "$(dirname "$python")" && pwd)/$(basename "$python")"
export PYO3_PYTHON
export PYTHONHOME="$base"
export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$base/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cargo test --lib --features full,numpy "${@:-python::}" -- --include-ignored
