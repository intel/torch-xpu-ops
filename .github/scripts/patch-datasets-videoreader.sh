#!/usr/bin/env bash
# torchvision >= 0.30 removes torchvision.io.VideoReader, which the datasets formatters
# isinstance-check; bind the name to () so those checks are simply false.
set -euo pipefail

ds_dir="$(cd /tmp && python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("datasets").origin).parent)')"
(grep -rlF --include='*.py' 'from torchvision.io import VideoReader' "${ds_dir}/formatting" || true) | xargs -r sed -i \
  's/from torchvision\.io import VideoReader/VideoReader = getattr(__import__("torchvision.io", fromlist=["io"]), "VideoReader", ())/'
