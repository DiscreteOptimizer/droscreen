#!/bin/bash
# Clones the authors' code and data (github.com/INFORMSJoC/2021.0129, MIT license) at the commit used in the
# paper into external/liu/upstream, and installs the Python environment of the adapters.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${LIU_REPO:-$HERE/upstream}
COMMIT=028143e
if [ ! -d "$REPO/.git" ]; then
    git clone -q https://github.com/INFORMSJoC/2021.0129.git "$REPO"
fi
git -C "$REPO" checkout -q "$COMMIT"
git -C "$REPO" log --oneline -1
uv sync --project "$HERE"
