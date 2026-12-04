#!/bin/bash
# 시드를 바꿔 finetune_v2.py를 반복 실행하고 앙상블 val 점수를 낸다.
cd "$(dirname "$0")"
for seed in 2 3; do
  .venv/bin/python finetune_v2.py --name kcelectra_v2_s$seed --init models/KcELECTRA-base-v2022 --seed $seed > labeling/judge/run_kcelectra_v2_s$seed.out 2>&1
  .venv/bin/python finetune_v2.py --name kote_init_s$seed --init models/kote_for_easygoing_people --seed $seed > labeling/judge/run_kote_init_s$seed.out 2>&1
done
.venv/bin/python ensemble_eval.py --names kcelectra_v2 kote_init kcelectra_v2_s2 kote_init_s2 kcelectra_v2_s3 kote_init_s3 --out ens6 --group val
