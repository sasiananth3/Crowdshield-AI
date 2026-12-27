#!/bin/sh
set -eu
cd "$(dirname "$0")"
test -x .venv/bin/python || python3.12 scripts/bootstrap.py
exec .venv/bin/python start.py
