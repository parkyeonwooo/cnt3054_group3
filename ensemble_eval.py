# -*- coding: utf-8 -*-
"""probs_*.csv 여러 개를 평균해 앙상블 예측을 만들고 val(또는 지정 구분)의 macro-F1을 보고한다.
실행: .venv/bin/python ensemble_eval.py --names kcelectra_v2 kote_init --out ens2 [--group val]
"""
import argparse, csv, os
import numpy as np
from sklearn.metrics import f1_score
J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "labeling", "judge")
LABELS = ["긍정", "부정", "중립", "해당없음"]
ap = argparse.ArgumentParser()
ap.add_argument("--names", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--group", default="val")
a = ap.parse_args()
def rd(p):
    with open(p, encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))
ids, mats = None, []
for n in a.names:
    rows = rd(os.path.join(J, f"probs_{n}.csv"))
    if ids is None: ids = [r["문항ID"] for r in rows]
    assert ids == [r["문항ID"] for r in rows]
    mats.append(np.array([[float(r[l]) for l in LABELS] for r in rows]))
p = np.mean(mats, 0)
with open(os.path.join(J, f"probs_{a.out}.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["문항ID"] + LABELS)
    for i, r in zip(ids, p): w.writerow([i] + [f"{x:.5f}" for x in r])
with open(os.path.join(J, f"pred_{a.out}.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["문항ID", "LLM라벨"])
    for i, r in zip(ids, p.argmax(1)): w.writerow([i, LABELS[r]])
gold = {r["문항ID"]: r["최종라벨"] for r in rd(os.path.join(J, "..", "goldset_final.csv"))}
split = {r["문항ID"]: r["구분"] for r in rd(os.path.join(J, "split_v2.csv"))}
idx = [k for k, i in enumerate(ids) if split.get(i) == a.group]
y = [LABELS.index(gold[ids[k]]) for k in idx]
for n, m in zip(a.names, mats):
    print(f"{n}: {a.group} macro-F1 {f1_score(y, m[idx].argmax(1), average='macro'):.4f}")
print(f"앙상블({len(a.names)}개) {a.group} macro-F1 {f1_score(y, p[idx].argmax(1), average='macro'):.4f}")
