#!/usr/bin/env bash
# Rebuilds submissions/sub_v5.csv from the competition files in the repo root.
# Install first: uv sync --extra gpu --extra figures. The neural networks need a CUDA GPU with 4 GB (fp32).
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. features (one pass over the 4,439 chips each)
python -P src/extract.py          # work/chip_feats.pkl, work/chips96.npy, work/ids.csv
python -P src/flare.py            # work/flare_feats.pkl
python -P src/embed2.py vits_dino vits_mae r50_satlas   # frozen pretrained embeddings (GPU)

# 2. out-of-fold predictions (repeated site-grouped CV) for every blend component
python -P src/gbm2.py t_no2   tab_nx  ridge300
python -P src/gbm2.py t_no2   all     et
python -P src/gbm2.py t_co    table   small
python -P src/gbm2.py t_firms hot_tab ridge
python -P src/emb_eval.py t_aai   vits_dino  ridge30
python -P src/emb_eval.py t_aai   vits_mae   pca16_all_big
python -P src/emb_eval.py t_firms r50_satlas pca16_hot_tab_xgb
python -P src/cnn.py  mlp3  50 3  # multi-task MLP, all five targets
python -P src/cnn.py  cnn18 12 1  # SSL4EO-S12 ResNet18 + tabular head

# 3. fit every component on all training rows and predict test
python -P src/final2.py gbm t_no2   tab_nx  ridge300
python -P src/final2.py gbm t_no2   all     et
python -P src/final2.py gbm t_co    table   small
python -P src/final2.py gbm t_firms hot_tab ridge
python -P src/emb_eval.py fit t_aai   vits_dino  ridge30
python -P src/emb_eval.py fit t_aai   vits_mae   pca16_all_big
python -P src/emb_eval.py fit t_firms r50_satlas pca16_hot_tab_xgb
python -P src/final2.py mlp3
python -P src/final.py  fit cnn18

mkdir -p submissions

# 4. blend (non-negative weights fitted on OOF) and write the submission
python -P src/blend2.py "$(cat config/blend_v5.json)"
python -P src/final2.py blend submissions/sub_v5.csv "$(cat config/blend_v5.json)"
python -P src/oracle.py           # results/oracle.json
python -P src/report_figs.py      # docs/images
