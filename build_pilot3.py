# -*- coding: utf-8 -*-
"""
3차 파일럿 시트 만들기 (2인 라벨링)
===================================

가이드라인 v1.1로 새 문항 150개를 팀원 2명이 모두 라벨링하는 3차 파일럿 시트를 만든다.
1차(300개)와 2차(100개) 파일럿 문항은 제외하고, 정답 세트 dev의 본라벨링 문항에서만 뽑는다.

입력 : labeling/goldset_master.csv, labeling/pilot2/pilot2_assignment.csv
출력 : labeling/pilot3/labeler_A_v1.1.csv, labeler_B_v1.1.csv   두 사람에게 하나씩 배포 (문항은 같고 순서만 다름)
        labeling/pilot3/pilot3_items.csv                          문항 목록 (배포하지 않음, compute_kappa.py가 읽음)

실행 : python build_pilot3.py

설계
  - 풀(dev 본라벨링에서 2차 파일럿 100개를 뺀 600개)에서 가명 12개 비율에 맞춰 150개를 뽑는다.
  - 같은 영상에서는 최대 3개까지.
  - 두 사람이 같은 150개를 각자 다른 순서로 라벨링한다. 파일 A/B 중 누가 어느 쪽을 맡을지는 팀이 정한다.
  - 시드가 같으면 항상 같은 결과가 나온다.
"""

import csv
import os
import random
from collections import Counter, defaultdict

csv.field_size_limit(10 ** 9)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LABEL_DIR = os.path.join(BASE_DIR, "labeling")
OUT_DIR = os.path.join(LABEL_DIR, "pilot3")
SEED = 20261108 + 3
N_ITEMS = 150
VIDEO_CAP = 3
STAGE = "파일럿3"
RATERS = ["A", "B"]
LABELER_COLUMNS = ["문항ID", "단계", "댓글", "원댓글(답글인 경우)", "감성", "속성태그", "메모"]


def largest_remainder(exact, total):
    base = {k: int(v) for k, v in exact.items()}
    left = total - sum(base.values())
    for k in sorted(exact, key=lambda k: exact[k] - base[k], reverse=True)[:left]:
        base[k] += 1
    return base


def main():
    rng = random.Random(SEED)
    with open(os.path.join(LABEL_DIR, "goldset_master.csv"), encoding="utf-8-sig", newline="") as f:
        master = list(csv.DictReader(f))
    with open(os.path.join(LABEL_DIR, "pilot2", "pilot2_assignment.csv"), encoding="utf-8-sig", newline="") as f:
        used = {r["문항ID"] for r in csv.DictReader(f)}
    pool = [r for r in master if r["세트"] == "dev" and r["단계"] == "본라벨링" and r["문항ID"] not in used]
    assert len(pool) == 600, len(pool)

    by_alias = defaultdict(list)
    for r in pool:
        by_alias[r["가명"]].append(r)
    exact = {a: N_ITEMS * len(v) / len(pool) for a, v in by_alias.items()}
    quota = largest_remainder(exact, N_ITEMS)

    chosen, video_count = [], Counter()
    for a in sorted(by_alias):
        rows = by_alias[a][:]
        rng.shuffle(rows)
        got = []
        for r in rows:
            if len(got) == quota[a]:
                break
            if video_count[r["영상ID"]] < VIDEO_CAP:
                got.append(r)
                video_count[r["영상ID"]] += 1
        for r in rows:
            if len(got) == quota[a]:
                break
            if r not in got:
                got.append(r)
                video_count[r["영상ID"]] += 1
        chosen += got
    assert len(chosen) == N_ITEMS
    chosen.sort(key=lambda r: r["문항ID"])

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "pilot3_items.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID", "단계"])
        for r in chosen:
            w.writerow([r["문항ID"], STAGE])

    for name in RATERS:
        order = chosen[:]
        rng.shuffle(order)
        with open(os.path.join(OUT_DIR, f"labeler_{name}_v1.1.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(LABELER_COLUMNS)
            for r in order:
                w.writerow([r["문항ID"], STAGE, r["텍스트_마스킹"], r["원댓글_마스킹"], "", "", ""])

    print(f"3차 파일럿 {len(chosen)}개 -> {OUT_DIR}")
    print("가명별:", dict(sorted(Counter(r["가명"] for r in chosen).items())))
    print("기수별:", dict(sorted(Counter(r["기수"] for r in chosen).items())))
    print("댓글유형:", dict(Counter(r["댓글유형"] for r in chosen)))
    print("한 영상 최대:", max(Counter(r["영상ID"] for r in chosen).values()))


if __name__ == "__main__":
    main()
