# -*- coding: utf-8 -*-
"""
본라벨링 시트 만들기 (2인 버전)
==============================

정답 세트 본라벨링 문항 2,450개를 라벨러 A, B 두 명이 나눠 라벨링하는 시트를 만든다.
1·2·3차 파일럿 문항은 이미 라벨이 있으므로 제외한다.

입력 : labeling/goldset_master.csv  (세트, 단계, 이중라벨, 가명, 기수 열)
        labeling/pilot2/pilot2_assignment.csv, labeling/pilot3/pilot3_items.csv (제외할 문항)
출력 : labeling/main2/labeler_A_v1.2.csv, labeler_B_v1.2.csv   라벨러에게 배포 (각자 자기 문항만)
        labeling/main2/main2_assignment.csv                     배정표 (배포하지 않음, compute_kappa.py가 읽음)

실행 : python build_main2.py

설계
  - 이중 라벨링 300개(master의 이중라벨=1, test)는 A와 B가 모두 라벨링한다.
  - 나머지 2,150개는 (세트, 가명, 기수) 층마다 섞어서 번갈아 배정해 두 사람에게 반씩 간다.
  - 1인당 약 1,375건(= 1,075 + 이중 300).
  - 각 시트는 문항 순서를 섞어서 시트 순서로 짝이나 유형을 추측하지 못하게 한다.
  - 시드가 같으면 항상 같은 결과가 나온다.
"""

import csv
import os
import random
from collections import Counter, defaultdict

csv.field_size_limit(10 ** 9)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LABEL_DIR = os.path.join(BASE_DIR, "labeling")
OUT_DIR = os.path.join(LABEL_DIR, "main2")
SEED = 20261108 + 5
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

    double = [r for r in items if r["이중라벨"] == "1"]
    single = [r for r in items if r["이중라벨"] != "1"]
    assert len(double) == 300 and len(single) == 2150

    # 층 안에서 섞고 번갈아 배정. 시작 라벨러도 층마다 무작위로 정해 반반이 되게 한다.
    strata = defaultdict(list)
    for r in single:
        strata[(r["세트"], r["가명"], r["기수"])].append(r)
    owner = {}
    load = Counter()
    for key in sorted(strata):
        rows = strata[key][:]
        rng.shuffle(rows)
        first = "A" if load["A"] <= load["B"] else "B"
        order = [first, "B" if first == "A" else "A"]
        for i, r in enumerate(rows):
            o = order[i % 2]
            owner[r["문항ID"]] = o
            load[o] += 1

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "main2_assignment.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID", "단계", "세트", "이중라벨", "라벨러A", "라벨러B"])
        for r in sorted(items, key=lambda r: r["문항ID"]):
            a = 1 if r["이중라벨"] == "1" or owner.get(r["문항ID"]) == "A" else 0
            b = 1 if r["이중라벨"] == "1" or owner.get(r["문항ID"]) == "B" else 0
            w.writerow([r["문항ID"], STAGE, r["세트"], r["이중라벨"], a, b])

    sizes = {}
    for name in ("A", "B"):
        mine = [r for r in items if r["이중라벨"] == "1" or owner.get(r["문항ID"]) == name]
        rng.shuffle(mine)
        sizes[name] = len(mine)
        with open(os.path.join(OUT_DIR, f"labeler_{name}_v1.2.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(LABELER_COLUMNS)
            for r in mine:
                w.writerow([r["문항ID"], STAGE, r["텍스트_마스킹"], r["원댓글_마스킹"], "", "", ""])

    print(f"본라벨링 {len(items)}개 -> {OUT_DIR}")
    print("라벨러별 문항 수:", sizes, "(이중 300 포함)")
    print("단독 배정:", dict(load))
    for name in ("A", "B"):
        mine = [r for r in single if owner[r["문항ID"]] == name]
        print(f"{name} 단독 세트별:", dict(Counter(r["세트"] for r in mine)), " 댓글유형:", dict(Counter(r["댓글유형"] for r in mine)))


if __name__ == "__main__":
    main()
