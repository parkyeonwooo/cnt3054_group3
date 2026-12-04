# -*- coding: utf-8 -*-
"""
전체 댓글 라벨 만들기 (앙상블 평균)
===================================
finetune_v2.py --corpus 로 저장한 corpus_probs_<이름>.npy 여러 개를 평균해 댓글별 라벨을 만든다.

입력 : labeling/judge/corpus_items.jsonl, corpus_probs_<이름>.npy (모델 6개)
출력 : labeling/judge/corpus_labels.csv   문항키, 기수, 가명, 가명출처, 라벨, 확신도(최대 확률), 4개 라벨 확률

실행 : .venv/bin/python make_corpus_labels.py --names kcelectra_v2 kote_init kcelectra_v2_s2 kote_init_s2 kcelectra_v2_s3 kote_init_s3
"""
import argparse, csv, json, os
import numpy as np
J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "labeling", "judge")
LABELS = ["긍정", "부정", "중립", "해당없음"]
ap = argparse.ArgumentParser()
ap.add_argument("--names", nargs="+", required=True)
a = ap.parse_args()
items = [json.loads(l) for l in open(os.path.join(J, "corpus_items.jsonl"), encoding="utf-8")]
p = np.mean([np.load(os.path.join(J, f"corpus_probs_{n}.npy")) for n in a.names], 0)
assert len(p) == len(items)
with open(os.path.join(J, "corpus_labels.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["문항키", "기수", "가명", "가명출처", "라벨", "확신도"] + [f"확률_{l}" for l in LABELS])
    for it, row in zip(items, p):
        k = int(row.argmax())
        w.writerow([it["id"], it["season"], it["alias"], it["source"], LABELS[k], f"{row[k]:.4f}"] + [f"{x:.4f}" for x in row])
print(f"{len(items)}개 -> corpus_labels.csv, 모델 {len(a.names)}개 평균")
