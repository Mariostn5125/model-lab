#!/bin/sh
set -e
cd "$(dirname "$0")"
python3 -m unittest discover -v
python3 -m compileall -q modellab tests bin/modellab
