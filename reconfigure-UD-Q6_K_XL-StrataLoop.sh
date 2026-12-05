#!/usr/bin/env bash
# Repository: https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp
# Submodule: ./Strata-alesha-pro-looped-qwen4exp
set -euo pipefail

# Step 0: Ensure submodule is initialized and ready.
launcher_dir=$(dirname -- "$(realpath -e -- "${BASH_SOURCE[0]}")")
submodule_path=Strata-alesha-pro-looped-qwen4exp
submodule_url=https://github.com/alesha-pro/Strata.git
submodule_branch=feat/looped-qwen4exp
checkout_dir="$launcher_dir/$submodule_path"

if git -C "$launcher_dir" config --file .gitmodules --get "submodule.${submodule_path}.path" >/dev/null 2>&1; then
  if [[ ! -e "$checkout_dir/.git" || ! -x "$checkout_dir/setup.sh" || ! -d "$checkout_dir/terminal" ]]; then
    git -C "$launcher_dir" submodule sync -- "$submodule_path"
    git -C "$launcher_dir" submodule update --init -- "$submodule_path"
  fi
else
  git -C "$launcher_dir" submodule add -b "$submodule_branch" "$submodule_url" "$submodule_path"
  git -C "$launcher_dir" submodule absorbgitdirs "$submodule_path"
fi

if [[ ! -e "$checkout_dir/.git" || ! -x "$checkout_dir/setup.sh" || ! -d "$checkout_dir/terminal" ]]; then
  printf 'Submodule checkout is incomplete at %s\n' "$checkout_dir" >&2
  exit 1
fi

store_checkout_file() {
  local checkout_file="$checkout_dir/$1"
  local stored_file
  stored_file=$(realpath -m -- "$2")
  if [[ -f "$checkout_file" && ! -L "$checkout_file" && ! "$checkout_file" -ef "$stored_file" ]]; then
    mkdir -p -- "$(dirname -- "$stored_file")"
    mv -T -- "$checkout_file" "$stored_file"
  fi
  stored_file=$(realpath -e -- "$stored_file")
  if [[ ! "$stored_file" -ef "$checkout_file" ]]; then
    mkdir -p -- "$(dirname -- "$checkout_file")"
    ln -sfnT -- "$stored_file" "$checkout_file"
  fi
}

cd -- "$checkout_dir/terminal"

config_name=strata-unsloth-ud-q6_k_xl.json
run_name=run-unsloth-ud-q6_k_xl.sh
stored_config="$launcher_dir/${config_name%.json}-StrataLoop.json"
stored_run="$launcher_dir/${run_name%.sh}-StrataLoop.sh"
if [[ -f "$stored_config" && ! -e "$config_name" ]]; then
  store_checkout_file "terminal/$config_name" "$stored_config"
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
# setup.sh backs up the previous config; drop it to keep the submodule clean.
rm -f -- "$config_name.bak"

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

store_checkout_file "terminal/$config_name" "$stored_config"
store_checkout_file "terminal/$run_name" "$stored_run"
exec "./$run_name"
