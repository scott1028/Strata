#!/usr/bin/env bash
# Repository: https://github.com/alesha-pro/Strata/tree/qwen4-opt
# Submodule: ./Strata-alesha-pro-qwen4-35b-a3b
# Model: https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF (single file, PLE table inside)
set -euo pipefail

no_start=0
force_build=0
port=19090

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-start)
      no_start=1
      shift
      ;;
    --build)
      force_build=1
      shift
      ;;
    --port)
      if [[ $# -lt 2 || -z "$2" ]]; then
        printf 'Missing value for --port\n' >&2
        exit 1
      fi
      port="$2"
      shift 2
      ;;
    --port=*)
      port="${1#--port=}"
      shift
      ;;
    -h|--help)
      printf 'Usage: %s [--no-start] [--build] [--port PORT]\n' "${0##*/}"
      exit 0
      ;;
    *)
      printf 'Unknown argument: %s\n' "$1" >&2
      exit 1
      ;;
  esac
done

if [[ ! "$port" =~ ^[0-9]+$ ]] || (( port < 1 || port > 65535 )); then
  printf 'Invalid --port value: %s\n' "$port" >&2
  exit 1
fi

# Step 0: Ensure submodule is initialized and ready.
launcher_dir=$(dirname -- "$(realpath -e -- "${BASH_SOURCE[0]}")")
submodule_path=Strata-alesha-pro-qwen4-35b-a3b
submodule_url=https://github.com/alesha-pro/Strata.git
submodule_branch=qwen4-opt
checkout_dir="$launcher_dir/$submodule_path"

if git -C "$launcher_dir" config --file .gitmodules --get "submodule.${submodule_path}.path" >/dev/null 2>&1; then
  if [[ ! -e "$checkout_dir/.git" || ! -x "$checkout_dir/setup.sh" || ! -d "$checkout_dir/terminal" || ! -d "$checkout_dir/engine" ]]; then
    git -C "$launcher_dir" submodule sync -- "$submodule_path"
    git -C "$launcher_dir" submodule update --init -- "$submodule_path"
  fi
else
  git -C "$launcher_dir" submodule add -b "$submodule_branch" "$submodule_url" "$submodule_path"
  git -C "$launcher_dir" submodule absorbgitdirs "$submodule_path"
fi

if [[ ! -e "$checkout_dir/.git" || ! -x "$checkout_dir/setup.sh" || ! -d "$checkout_dir/terminal" || ! -d "$checkout_dir/engine" ]]; then
  printf 'Submodule checkout is incomplete at %s\n' "$checkout_dir" >&2
  exit 1
fi

cd -- "$checkout_dir"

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

model_dir=/media/T710_Data_ntfs/models/orcarouter
# One file holds the trunk, the PLE table and the MTP layer.
model_gguf="$model_dir/Qwen4-35B-A3B-abliterated-Mix-33G.gguf"
# Symlink to Unsloth's base-model mmproj; the orcarouter build is text-only.
mmproj="$model_dir/mmproj-Qwen4-35B-A3B-F32.gguf"

for required_file in "$model_gguf" "$mmproj"; do
  if [[ ! -s "$required_file" ]]; then
    printf 'Missing or empty model file: %s\n' "$required_file" >&2
    exit 1
  fi
done

data_dir=/media/T710_Data_ntfs/StrataQwen4-data
trunk_gguf="$data_dir/qwen4-35b-a3b-abliterated-mix-33g-trunk40.gguf"
pack_dir="$data_dir/packs/qwen4-35b-a3b-abliterated-mix-33g"
profile_bin="$data_dir/expert-profile-40x256.bin"
mtp_rt_dir="$data_dir/mtp/qwen4-35b-a3b-abliterated-mix-33g/rt"

config_name=strata-qwen4-35b-a3b-abliterated-mix-33g.json
run_name=run-qwen4-35b-a3b-abliterated-mix-33g.sh
stored_config="$launcher_dir/${config_name%.json}-Qwen4Opt.json"
stored_run="$launcher_dir/${run_name%.sh}-Qwen4Opt.sh"

if [[ -f "$stored_config" && ! -e "terminal/$config_name" ]]; then
  store_checkout_file "terminal/$config_name" "$stored_config"
fi

# Step 1: Ensure Python venv and required packages.
py="terminal/.venv/bin/python"
if [[ ! -x "$py" ]]; then
  python3 -m venv terminal/.venv
fi
if ! "$py" -c 'import numpy, regex, jinja2, PIL' >/dev/null 2>&1; then
  if [[ -f terminal/requirements.txt ]]; then
    "$py" -m pip install -r terminal/requirements.txt
  fi
  if ! "$py" -c 'import numpy, regex, jinja2, PIL' >/dev/null 2>&1; then
    "$py" -m pip install numpy regex jinja2 pillow
  fi
  "$py" -c 'import numpy, regex, jinja2, PIL'
fi

# Step 2: Detect CUDA toolkit and build strata + strata-vision.
cuda_root=""
for candidate in "${CUDA_HOME:-}" /usr/local/cuda-13.3 /usr/local/cuda; do
  if [[ -n "$candidate" && -x "$candidate/bin/nvcc" ]]; then
    cuda_root="${candidate%/}"
    break
  fi
done
if [[ -z "$cuda_root" ]]; then
  nvcc_path=$(command -v nvcc || true)
  if [[ -n "$nvcc_path" ]]; then
    cuda_root=$(dirname -- "$(dirname -- "$(realpath -e -- "$nvcc_path")")")
  fi
fi
if [[ -z "$cuda_root" || ! -x "$cuda_root/bin/nvcc" ]]; then
  printf 'CUDA toolkit not found (checked CUDA_HOME, /usr/local/cuda-13.3, /usr/local/cuda, PATH)\n' >&2
  exit 1
fi

jobs=$(nproc)

need_strata_build=0
if (( force_build )) || [[ ! -x terminal/engine/strata ]]; then
  need_strata_build=1
fi
need_vision_build=0
if (( force_build )) || [[ ! -x terminal/engine/strata-vision ]] || ! grep -q '^STRATA_VISION_CUDA:BOOL=ON$' build-vision/CMakeCache.txt 2>/dev/null; then
  need_vision_build=1
fi
if (( need_strata_build || need_vision_build )); then
  cuda_arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:].')
  if [[ ! "$cuda_arch" =~ ^[0-9]+$ ]]; then
    printf 'Failed to detect GPU compute capability via nvidia-smi\n' >&2
    exit 1
  fi
fi

if (( need_strata_build )); then
  # Build strata only; strata-device fails to link on qwen4-opt.
  cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES="$cuda_arch" \
    -DCUDAToolkit_ROOT="$cuda_root" -DCMAKE_CUDA_COMPILER="$cuda_root/bin/nvcc"
  cmake --build build-q4lite --target strata -j "$jobs"
  mkdir -p -- terminal/engine
  install -m 755 build-q4lite/strata terminal/engine/strata
fi

if (( need_vision_build )); then
  cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_PORTABLE=OFF -DSTRATA_VISION_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$cuda_arch" \
    -DCUDAToolkit_ROOT="$cuda_root" -DCMAKE_CUDA_COMPILER="$cuda_root/bin/nvcc"
  cmake --build build-vision --target strata-vision -j "$jobs"
  mkdir -p -- terminal/engine
  install -m 755 build-vision/bin/strata-vision terminal/engine/strata-vision
fi

# Step 3: Convert model assets idempotently.
mkdir -p -- "$data_dir"

# 3a: Split the model file into trunk40 (drops the PLE table and blk.40).
if [[ ! -s "$trunk_gguf" ]]; then
  rm -f -- "$trunk_gguf.tmp"
  "$py" terminal/tools/qwen4_split_gguf.py --gguf "$model_gguf" --out "$trunk_gguf.tmp"
  mv -f -- "$trunk_gguf.tmp" "$trunk_gguf"
fi
if [[ ! -s "$trunk_gguf" ]]; then
  printf 'Missing or empty trunk GGUF: %s\n' "$trunk_gguf" >&2
  exit 1
fi

# 3b: Pack trunk40.
if [[ ! -s "$pack_dir/native_experts.txt" || ! -s "$pack_dir/tokenizer/vocab.json" || ! -s "$pack_dir/tokenizer/chat_template.jinja" ]]; then
  mkdir -p -- "$pack_dir"
  "$py" terminal/tools/iq_pack.py --gguf "$trunk_gguf" --out "$pack_dir" --compat-bf16
fi
for required_file in \
  "$pack_dir/native_experts.txt" \
  "$pack_dir/tokenizer/vocab.json" \
  "$pack_dir/tokenizer/chat_template.jinja"; do
  if [[ ! -s "$required_file" ]]; then
    printf 'Missing or empty pack file: %s\n' "$required_file" >&2
    exit 1
  fi
done

# 3c: Generate 40x256 STRP v1 expert profile (make_profile.py hardcodes 48x512).
"$py" - "$profile_bin" <<'PY'
import os
import struct
import sys
from pathlib import Path

profile_path = Path(sys.argv[1])
nl, ne = 40, 256
n_pairs = nl * ne
expected_header = (1, nl, ne, n_pairs, n_pairs)
expected_size = 24 + 4 * n_pairs + 4 * nl * ne

if profile_path.is_file() and profile_path.stat().st_size == expected_size:
    with profile_path.open("rb") as f:
        head = f.read(24)
    if head[:4] == b"STRP" and struct.unpack_from("<5I", head, 4) == expected_header:
        sys.exit(0)

profile_path.parent.mkdir(parents=True, exist_ok=True)
ranked = [(layer, expert) for expert in range(ne) for layer in range(nl)]
table = [[-1] * ne for _ in range(nl)]
for slot, (layer, expert) in enumerate(ranked):
    table[layer][expert] = slot

tmp_path = profile_path.with_name(profile_path.name + ".tmp")
with tmp_path.open("wb") as f:
    f.write(b"STRP" + struct.pack("<5I", *expected_header))
    for layer, expert in ranked:
        f.write(struct.pack("<HH", layer, expert))
    for layer in range(nl):
        f.write(struct.pack(f"<{ne}i", *table[layer]))

actual_size = tmp_path.stat().st_size
assert actual_size == 81944, f"Expected 81944 bytes, got {actual_size}"
os.replace(tmp_path, profile_path)
PY

# 3d: Build the MTP runtime from the in-file blk.40 (native experts, Q8_0 dense).
if [[ ! -s "$mtp_rt_dir/experts.bin" || ! -s "$mtp_rt_dir/experts.txt" || ! -s "$mtp_rt_dir/dense.bin" || ! -s "$mtp_rt_dir/dense.txt" ]]; then
  mkdir -p -- "$mtp_rt_dir"
  "$py" terminal/tools/qwen4_mtp_rt.py --gguf "$model_gguf" --out "$mtp_rt_dir" --experts native
fi
for required_file in \
  "$mtp_rt_dir/experts.bin" \
  "$mtp_rt_dir/experts.txt" \
  "$mtp_rt_dir/dense.bin" \
  "$mtp_rt_dir/dense.txt"; do
  if [[ ! -s "$required_file" ]]; then
    printf 'Missing or empty MTP runtime file: %s\n' "$required_file" >&2
    exit 1
  fi
done

# Step 4: Generate config JSON and run script, then store both.
engine_bin="$checkout_dir/terminal/engine/strata"
# Probe --vram-reserve-mib directly; strata --help omits it and crashes on an unescaped % in usage().
vram_probe=$(LD_LIBRARY_PATH="$cuda_root/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$engine_bin" --vram-reserve-mib 2>&1 || true)
supports_vram_reserve=0
if [[ "$vram_probe" == *"--vram-reserve-mib needs a value"* ]]; then
  supports_vram_reserve=1
fi

"$py" - \
  "terminal/$config_name" \
  "$checkout_dir" \
  "$cuda_root" \
  "$pack_dir" \
  "$trunk_gguf" \
  "$model_gguf" \
  "$profile_bin" \
  "$mtp_rt_dir" \
  "$mmproj" \
  "$port" \
  "$supports_vram_reserve" <<'PY'
import json
import os
import sys
from pathlib import Path

(
    config_arg,
    checkout_dir,
    cuda_root,
    pack_dir,
    trunk_gguf,
    model_gguf,
    profile_bin,
    mtp_rt_dir,
    mmproj,
    port_arg,
    vram_reserve_arg,
) = sys.argv[1:]

args = [
    "--pack", pack_dir,
    "--native", trunk_gguf,
    "--native-dense-gguf", trunk_gguf,
    "--ple-gguf", model_gguf,
    "--ple-io", "ram",
    "--expert-profile", profile_bin,
    "--expert-cache", "auto",
    "--prefill", "32768",
    "--no-prefill-borrow",
    "--spec", "4",
    "--spec-min-p", "0.5",
    "--mtp", mtp_rt_dir,
    "--max-context", "1048576",
    "--rope-scaling", "yarn",
    "--rope-scale", "4",
    "--kv", "fp16",
    "--conversation-cache-mib", "28672",
    "--conversation-cache-slots", "12",
    "--conversation-cache-min-tokens", "1024",
    "--vision",
]
if vram_reserve_arg == "1":
    args.extend(["--vram-reserve-mib", "2560"])

lib_dirs = [
    path for path in (f"{cuda_root}/bin", f"{cuda_root}/lib64")
    if os.path.isdir(path)
]

config = {
    "exe": f"{checkout_dir}/terminal/engine/strata",
    "args": args,
    "cwd": f"{checkout_dir}/terminal",
    "backend": "cuda",
    "arch": "qwen4exp",
    "tokenizer": f"{pack_dir}/tokenizer",
    "model_name": "orcarouter/Qwen4-35B-A3B-abliterated-Mix-33G",
    "log": f"{checkout_dir}/terminal/strata-qwen4-35b-a3b-abliterated-mix-33g.log",
    "lib_dirs": lib_dirs,
    "gpu": 0,
    "gpus_asked": True,
    "host": "0.0.0.0",
    "port": int(port_arg),
    "api_key": "0908705265",
    "open_browser": False,
    "env": {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "STRATA_NO_ARENA_THP": "1",
        "STRATA_Q8_PACKED": "1",
        "STRATA_PF_MXFP8_MOE": "1",
        "STRATA_SMALL_UNR": "3",
        "STRATA_SPEC_COST": "1",
    },
    "vision": {
        "exe": f"{checkout_dir}/terminal/engine/strata-vision",
        "mmproj": mmproj,
        "model": trunk_gguf,
        "gpu": True,
        "max_tokens": 1024,
    },
}

config_path = Path(config_arg)
config_path.parent.mkdir(parents=True, exist_ok=True)
tmp_path = config_path.with_name(config_path.name + ".tmp")
tmp_path.write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
os.replace(tmp_path, config_path)
PY

run_tmp="terminal/$run_name.tmp"
cat > "$run_tmp" <<EOF
#!/bin/sh
cd "$checkout_dir/terminal"
exec "$checkout_dir/terminal/.venv/bin/python" "$checkout_dir/terminal/serve/server.py" "--engine" "strata" "--config" "$checkout_dir/terminal/$config_name" "--port" "$port"
EOF
chmod 755 "$run_tmp"
mv -f -- "$run_tmp" "terminal/$run_name"

store_checkout_file "terminal/$config_name" "$stored_config"
store_checkout_file "terminal/$run_name" "$stored_run"

if (( no_start )); then
  printf 'Config: %s\nRun script: %s\n' "$stored_config" "$stored_run"
  exit 0
fi

cd -- terminal
exec "./$run_name"
