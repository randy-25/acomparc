#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build_dir="$root/build"
mkdir -p "$build_dir"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror \
  -fsanitize=undefined -fno-sanitize-recover=undefined \
  "$root/model/driver.cpp" -o "$build_dir/xrequant_model"
python3 "$root/tests/test_model.py" "$build_dir/xrequant_model" "$build_dir/test_report.json"
