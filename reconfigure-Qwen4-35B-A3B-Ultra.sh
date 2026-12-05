#!/usr/bin/bash

exec "$(dirname -- "$0")/setup.sh" \
  --setup \
  --yes \
  --host 127.0.0.1 \
  --port 19090 \
  --family qwen4-35b-a3b \
  --model Ultra \
  --no-browser \
  --data-dir /media/T710_Data_ntfs/Strata-data \
  --models-dir /media/T710_Data_ntfs/models/strata-engine \
  "$@"
