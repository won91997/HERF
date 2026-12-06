#!/usr/bin/env bash
# Fetch the released code of the five experts at the versions used in the paper.
# Their code is not redistributed here; please also cite the original papers.
set -euo pipefail
cd "$(dirname "$0")"

fetch() {  # url dir commit
  [[ -d "$2" ]] || git clone -q "$1" "$2"
  git -C "$2" checkout -q "$3"
}
fetch https://github.com/lanl/OpenFWI.git        OpenFWI   48754806b7b4c5877259c6b958a87f4513fcdc0b  # InversionNet
fetch https://github.com/palemoons/fute-fwi.git  fute-fwi  ba7be59f082953a1865c150ad7ae43b9a36d3d77  # FuTE-FWI
fetch https://github.com/FanSmale/TDMF-FWI.git   TDMF-FWI  0738929ceec44dc09f1cbcd2a09a0bc5dacf864e  # TDMF-FWI
fetch https://github.com/FanSmale/ABA-FWI.git    ABA-FWI   7055259ab4d2780c1bbb953f0302446b5df9d646  # ABA-FWI, DDNet70

# ABA-FWI 2.0 (which also contains DDNet70) is distributed as an archive inside the repository.
if [[ ! -d ABA-FWI_2.0 ]]; then
  if command -v 7z >/dev/null; then 7z x -y -o. ABA-FWI/ABA-FWI_2.0.rar >/dev/null
  elif command -v unrar >/dev/null; then unrar x -o+ ABA-FWI/ABA-FWI_2.0.rar ./ >/dev/null
  elif command -v bsdtar >/dev/null; then bsdtar -xf ABA-FWI/ABA-FWI_2.0.rar
  else echo "Install 7z, unrar or bsdtar to extract ABA-FWI/ABA-FWI_2.0.rar" >&2; exit 1; fi
fi
test -f ABA-FWI_2.0/net/ABA_FWI.py && test -f ABA-FWI_2.0/net/DDNet70.py
echo "third-party code ready in $(pwd)"
