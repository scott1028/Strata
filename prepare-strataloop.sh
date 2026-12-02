#!/usr/bin/env bash
set -euo pipefail

request=${1:?Pass a reconfigure script or --store CHECKOUT_FILE STORED_FILE}
repo_dir="$HOME/workspace/StrataLoop"

link_checkout_file() {
  local stored_file="$1" checkout_file="$2"
  if [[ ! "$stored_file" -ef "$checkout_file" ]]; then
    mkdir -p -- "$(dirname -- "$checkout_file")"
    ln -sT -- "$stored_file" "$checkout_file"
  fi
}

if [[ ! -e "$repo_dir/.git" ]]; then
  mkdir -p -- "$HOME/workspace"
  git clone --single-branch --branch feat/looped-qwen4exp -- https://github.com/alesha-pro/Strata.git "$repo_dir"
fi

if [[ ! -x "$repo_dir/setup.sh" || ! -d "$repo_dir/terminal" ]]; then
  printf 'StrataLoop checkout is incomplete at %s\n' "$repo_dir" >&2
  exit 1
fi

if [[ "$request" == --store ]]; then
  checkout_file="$repo_dir/${2:?Pass the file path relative to the checkout}"
  stored_file=$(realpath -m -- "${3:?Pass the path to the stored file}")
  if [[ -f "$checkout_file" && ! -L "$checkout_file" && ! "$checkout_file" -ef "$stored_file" ]]; then
    mkdir -p -- "$(dirname -- "$stored_file")"
    mv -T -- "$checkout_file" "$stored_file"
  fi
  stored_file=$(realpath -e -- "$stored_file")
  link_checkout_file "$stored_file" "$checkout_file"
  exit 0
fi

reconfigure_script=$(realpath -e -- "$request")
shift
linked_script="$repo_dir/${reconfigure_script##*/}"
link_checkout_file "$reconfigure_script" "$linked_script"
cd -- "$repo_dir"
exec bash "$linked_script" "$@"
