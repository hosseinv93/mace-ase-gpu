#!/bin/bash
# Create a fresh Python 3.12 virtual environment in ./env with the tested MACE runtime stack.
#
#   usage: bash install.sh                 (or PYTHON=/path/to/python3.12 bash install.sh)
#
# Variables (optional):
#   PYTHON          base interpreter, Python 3.12 (default: python3.12 from PATH)
#   MACE_ASE_ENV    environment directory (default: <this dir>/env)
# The alchemiops GPU neighbour-list dependency is always installed and checked.
#
# Linux x86_64 only. Needs network access to PyPI and download.pytorch.org.
set -euo pipefail
BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python3.12}
ENV=${MACE_ASE_ENV:-$BASE/env}
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

die() { echo "install.sh: $*" >&2; exit 1; }
[[ $# == 0 ]] || die "usage: bash install.sh (configure with environment variables)"
command -v "$PYTHON" >/dev/null || die "PYTHON=$PYTHON not found; install Python 3.12 (python3.12 python3.12-venv) or set PYTHON"
"$PYTHON" - <<'PY' || exit 1
import platform, sys
if sys.version_info[:2] != (3, 12):
    sys.exit(f"install.sh: need Python 3.12 (tested stack), found {sys.version.split()[0]}")
if platform.system() != "Linux" or platform.machine() != "x86_64":
    sys.exit(f"install.sh: tested only on Linux x86_64, found {platform.system()} {platform.machine()}")
print(f"install.sh: using {sys.executable} ({sys.version.split()[0]})")
PY

if [[ ! -x $ENV/bin/python ]]; then
  "$PYTHON" -m venv "$ENV"
fi
ENV_VERSION=$("$ENV/bin/python" -c 'import sys;print("%d.%d"%sys.version_info[:2])')
[[ $ENV_VERSION == 3.12 ]] || die "$ENV/bin/python is Python $ENV_VERSION, not 3.12; remove $ENV (or set MACE_ASE_ENV) and rerun"
PIP=("$ENV/bin/python" -m pip)
"${PIP[@]}" install --upgrade pip
"${PIP[@]}" install -r "$BASE/requirements.txt"
"${PIP[@]}" check
PYTHONPATH="$BASE" "$ENV/bin/python" -c 'import torch, mace, fastmace_ase; from nvalchemiops.torch.neighbors import batch_cell_list; print("install.sh: torch", torch.__version__, "cuda", torch.version.cuda, "| mace", mace.__version__, "| fastmace_ase and alchemiops imports OK")'
"${PIP[@]}" freeze > "$BASE/environment.local.txt"
echo "install.sh: environment ready at $ENV (package list in environment.local.txt)"
