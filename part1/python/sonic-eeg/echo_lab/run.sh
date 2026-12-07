#!/bin/zsh
# Usage (from anywhere): echo_lab/run.sh script.py [args]   -- runs inside echo_lab with the k-Wave libs, 2 threads per sim
cd "$(dirname "$0")"
export SSL_CERT_FILE="$(../.venv/bin/python -c 'import certifi;print(certifi.where())')"
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/../tools/kwave-libs/lib"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export PYTHONPATH="$PWD"
exec ../.venv/bin/python "$@"
