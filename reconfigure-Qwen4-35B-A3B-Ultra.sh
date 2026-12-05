#!/usr/bin/bash

# Use reconfigure-Qwen4-35B-A3B-UD-Q8_K_XL.sh for Vision and 1M context on CUDA.
exec "$(dirname -- "$0")/setup.sh" \
  --setup \
  --yes \
  --host 127.0.0.1 \
  --port 19090 \
  --family qwen4-35b-a3b \
  --model Ultra \
  --context 524288 \
  --kv int8 \
  --kv-streaming off \
  --no-browser \
  --data-dir /media/T710_Data_ntfs/Strata-data \
  --models-dir /media/T710_Data_ntfs/models/strata-engine \
  "$@"
