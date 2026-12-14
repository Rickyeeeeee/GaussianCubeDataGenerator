#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python gen_data_shapenet.py \
  --gin_file=configs/paths.example.gin \
  --gin_file=configs/pilot.gin \
  --gpu-ids 6 --stage all "$@"
