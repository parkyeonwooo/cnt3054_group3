# -*- coding: utf-8 -*-
"""
본라벨링 시트 만들기
====================

정답 세트 본라벨링 문항을 라벨러 6명에게 배정된 대로 나눠 시트를 만든다.
1·2·3차 파일럿 문항은 이미 라벨이 있으므로 제외한다.

입력 : labeling/goldset_master.csv  (세트, 단계, 이중라벨, 라벨러1, 라벨러2 열)
        labeling/pilot2/pilot2_assignment.csv, labeling/pilot3/pilot3_items.csv (제외할 문항)
출력 : labeling/main/labeler_1_v1.1.csv ~ labeler_6_v1.1.csv   라벨러에게 배포 (각자 자기 문항만)
        labeling/main/main_assignment.csv                       배정표 (배포하지 않음, compute_kappa.py가 읽음)

실행 : python build_main.py

설계
  - 배정은 goldset_master.csv의 라벨러1/라벨러2를 그대로 쓴다. 이중 라벨링 300개(test)는 두 명에게 모두 간다.
  - 각 시트는 문항 순서를 섞어서 시트 순서로 짝이나 유형을 추측하지 못하게 한다.
  - 시드가 같으면 항상 같은 결과가 나온다.
"""

import csv
import os
import random
from collections import Counter

csv.field_size_limit(10 ** 9)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LABEL_DIR = os.path.join(BASE_DIR, "labeling")
OUT_DIR = os.path.join(LABEL_DIR, "main")
SEED = 20261108 + 4
N_LABELERS = 6
STAGE = "본라벨링"
LABELER_COLUMNS = ["문항ID", "단계", "댓글", "원댓글(답글인 경우)", "감성", "속성태그", "메모"]


def read_ids(path, col="문항ID"):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r[col] for r in csv.DictReader(f)}


def main():
    rng = random.Random(SEED)
    with open(os.path.join(LABEL_DIR, "goldset_master.csv"), encoding="utf-8-sig", newline="") as f:
        master = list(csv.DictReader(f))
    pilot_done = read_ids(os.path.join(LABEL_DIR, "pilot2", "pilot2_assignment.csv")) | read_ids(
        os.path.join(LABEL_DIR, "pilot3", "pilot3_items.csv")
    )
    items = [r for r in master if r["단계"] == STAGE and r["문항ID"] not in pilot_done]
    assert len(items) == 2450, len(items)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "main_assignment.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID", "단계", "세트", "이중라벨", "라벨러1", "라벨러2"])
        for r in sorted(items, key=lambda r: r["문항ID"]):
            w.writerow([r["문항ID"], STAGE, r["세트"], r["이중라벨"], r["라벨러1"], r["라벨러2"]])

    load = Counter()
    for l in range(1, N_LABELERS + 1):
        mine = [r for r in items if str(l) in (r["라벨러1"], r["라벨러2"])]
        rng.shuffle(mine)
        load[l] = len(mine)
        with open(os.path.join(OUT_DIR, f"labeler_{l}_v1.1.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(LABELER_COLUMNS)
            for r in mine:
                w.writerow([r["문항ID"], STAGE, r["텍스트_마스킹"], r["원댓글_마스킹"], "", "", ""])

    print(f"본라벨링 {len(items)}개 -> {OUT_DIR}")
    print("라벨러별 문항 수:", dict(sorted(load.items())))
    print("세트별:", dict(Counter(r["세트"] for r in items)))
    print("이중 라벨링:", sum(r["이중라벨"] == "1" for r in items))


if __name__ == "__main__":
    main()
