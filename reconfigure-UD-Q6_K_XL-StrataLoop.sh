#!/usr/bin/env bash
# Repository: https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp
# Checkout: ~/workspace/StrataLoop
set -euo pipefail

reconfigure_script=$(realpath -e -- "${BASH_SOURCE[0]}")
launcher_dir=$(dirname -- "$reconfigure_script")
prepare_script="$launcher_dir/prepare-strataloop.sh"
if [[ ! . -ef "$HOME/workspace/StrataLoop" ]]; then
  exec bash "$prepare_script" "$reconfigure_script" "$@"
fi

cd -- terminal

config_name=strata-unsloth-ud-q6_k_xl.json
run_name=run-unsloth-ud-q6_k_xl.sh
stored_config="$launcher_dir/${config_name%.json}-StrataLoop.json"
stored_run="$launcher_dir/${run_name%.sh}-StrataLoop.sh"
if [[ -f "$stored_config" && ! -e "$config_name" ]]; then
  bash "$prepare_script" --store "terminal/$config_name" "$stored_config"
fi

data_dir=/media/T710_Data_ntfs/StrataLoop-data
export STRATA_SETTINGS_FILE="$data_dir/settings.json"

model_repo=alesha-pro/Looped-Qwen3.8-Flash-Next
adapter_dir="/media/T710_Data_ntfs/models/$model_repo"
adapter="$adapter_dir/ckpt_final.safetensors"
if [[ ! -s "$adapter" || ! -s "$adapter_dir/ckpt_final.json" ]]; then
  hf download "$model_repo" ckpt_final.safetensors ckpt_final.json \
    --revision 6dd1db3e9e66ae80e29cfc816f604cc0960e0cec --local-dir "$adapter_dir"
fi

../setup.sh \
  --setup \
  --yes \
  --build \
  --no-start \
  --host 0.0.0.0 \
  --port 19090 \
  --family unsloth \
  --model UD-Q6_K_XL \
  --context 256000 \
  --kv int8 \
  --vision yes \
  --experimental-speed-projection off \
  --no-browser \
  --data-dir "$data_dir" \
  --gguf-dir /media/T710_Data_ntfs/models/unsloth/Qwen3.8-Flash-Next-GGUF \
  --api-key 0908705265

.venv/bin/python - "$config_name" "$adapter" "$model_repo" <<'PY'
import json
import sys
from pathlib import Path

from strata_control import atomic, user_args

config_path = Path(sys.argv[1])
config = json.loads(config_path.read_text(encoding="utf-8"))
loop_args = ["--loop-adapter", sys.argv[2], "--loop-passes", "2"]
config["model_name"] = sys.argv[3]
config["user_args"] = user_args.merge(user_args.capture(config), loop_args)
user_args.apply(config)
user_args.stamp(config)
atomic.write_text(config_path, json.dumps(config, indent=1) + "\n")
PY

bash "$prepare_script" --store "terminal/$config_name" "$stored_config"
bash "$prepare_script" --store "terminal/$run_name" "$stored_run"
exec "./$run_name"
