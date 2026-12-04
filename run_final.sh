#!/bin/bash
# 앙상블 6개를 같은 설정으로 다시 학습하면서 전체 분석 대상 댓글 69,209개도 예측한다.
cd "$(dirname "$0")"
C=labeling/judge/corpus_items.jsonl
for seed in 1 2 3; do
  for kind in kcelectra kote; do
    if [ "$kind" = kcelectra ]; then name=kcelectra_v2; init=models/KcELECTRA-base-v2022; else name=kote_init; init=models/kote_for_easygoing_people; fi
    [ "$seed" != 1 ] && name=${name}_s$seed
    .venv/bin/python finetune_v2.py --name $name --init $init --seed $seed --corpus $C > labeling/judge/run_final_$name.out 2>&1
  done
done
echo DONE
