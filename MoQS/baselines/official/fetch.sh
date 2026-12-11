#!/usr/bin/env bash
# Re-create baselines/official/ from the pinned official commits listed in README.md.
set -euo pipefail
cd "$(dirname "$0")"
fetch() { # dir url commit
  rm -rf "$1"; git clone -q "$2" "$1"; git -C "$1" checkout -q "$3"; rm -rf "$1/.git"; echo "fetched $1 @ ${3:0:8}"
}
fetch TimeAlign https://github.com/TROUBADOUR000/TimeAlign.git ab2dff5bde250f82e29d8755f87a494921857d71
fetch Dynamic-TMoE https://github.com/andone-07/Dynamic-TMoE.git 3e4123530d40c8463cb9487992da49cd967fd9d7
fetch interPDN https://github.com/leonardokong486/interPDN.git 7918983539d3d135a395dcccb3d66be29d2b02d2
fetch any-quantile https://github.com/boreshkinai/any-quantile.git d2840c05e66ce52b461b53fdf413173aa54eb47d
fetch CDF-Forecasts-with-DLNs https://github.com/Coopez/CDF-Forecasts-with-DLNs.git fa889534b15a762ef3b36031cd364ca14c27d03f
fetch MMPD https://github.com/Thinklab-SJTU/MMPD.git 8e42bfe0c4156eea920c4dd86eee4f1b8658143e
fetch K2VAE https://github.com/decisionintelligence/K2VAE.git 19c602a8bcec87d2420ddf294c2ced0e7a82cb9b
fetch TimePrism https://github.com/Fifthky/TimePrism.git dc386a8e320cacf5d0aaee5f129c058169d95582
fetch LatentTSF https://github.com/Muyiiiii/LatentTSF.git 7c8ae947ee1220bf4e788ace6bc2f0f122cb26c2
fetch PPM https://github.com/ljl8336/PPM.git 6b4206a8c6bd3d298d8bdc58ebc88e5f5f6c13f9
fetch DiffPTS https://github.com/wwy155/DiffPTS.git e9a7d1d56bd40b4bcfced29b430f6c5be6f2a424
fetch TFPS https://github.com/syrGitHub/TFPS.git 83a11827e27e6617e8c8a8771f0a1dd7e10976a5
fetch DUET https://github.com/decisionintelligence/DUET.git dcc6e6780a9138731b64b9b5398a94a1d97033f0
fetch Time-MoE https://github.com/Time-MoE/Time-MoE.git 915bfda4c78a544d62a2bec6ab22948423059236
