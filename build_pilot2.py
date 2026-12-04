# -*- coding: utf-8 -*-
"""
2차 파일럿 시트 만들기
======================

가이드라인 v1로 새 문항 100개를 서로 다른 라벨러 2명이 따로 라벨링하는 2차 파일럿용 시트를 만든다.
1차 파일럿 300개와 겹치지 않도록 정답 세트 dev의 본라벨링 문항(700개)에서만 뽑는다.

입력 : labeling/goldset_master.csv
출력 : labeling/pilot2/labeler_1_v1.csv ~ labeler_6_v1.csv   라벨러에게 배포하는 시트 (각자 자기 문항만)
        labeling/pilot2/pilot2_assignment.csv            배정표 (배포하지 않음, compute_kappa.py가 읽음)

실행 : python build_pilot2.py

설계
  - 700개 풀에서 가명 12개 비율에 맞춰 100개를 뽑는다. 같은 영상에서는 최대 3개까지.
  - 라벨러 쌍 15개(6명 중 2명)를 돌려가며 배정해 쌍마다 6~7문항, 라벨러마다 33~34문항이 되게 한다.
  - 각 라벨러 시트는 문항 순서를 섞어서, 시트 순서로 짝이나 유형을 추측하지 못하게 한다.
  - 시드가 같으면 항상 같은 결과가 나온다.
"""

import csv
import itertools
import os
import random
from collections import Counter, defaultdict

csv.field_size_limit(10 ** 9)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LABEL_DIR = os.path.join(BASE_DIR, "labeling")
OUT_DIR = os.path.join(LABEL_DIR, "pilot2")
SEED = 20261108 + 2
N_ITEMS = 100
N_LABELERS = 6
VIDEO_CAP = 3
STAGE = "파일럿2"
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
    pool = [r for r in master if r["세트"] == "dev" and r["단계"] == "본라벨링"]
    assert len(pool) == 700, len(pool)

    # 1) 가명별 비율대로 쿼터
    by_alias = defaultdict(list)
    for r in pool:
        by_alias[r["가명"]].append(r)
    exact = {a: N_ITEMS * len(v) / len(pool) for a, v in by_alias.items()}
    quota = largest_remainder(exact, N_ITEMS)

    # 2) 쿼터만큼 무작위로 뽑되 영상당 상한 적용
    chosen, video_count = [], Counter()
    for a in sorted(by_alias):
        rows = by_alias[a][:]
        rng.shuffle(rows)
        got = []
        for r in rows:                         # 상한을 지키는 문항 먼저
            if len(got) == quota[a]:
                break
            if video_count[r["영상ID"]] < VIDEO_CAP:
                got.append(r)
                video_count[r["영상ID"]] += 1
        for r in rows:                         # 모자라면 상한을 풀어서 채움
            if len(got) == quota[a]:
                break
            if r not in got:
                got.append(r)
                video_count[r["영상ID"]] += 1
        chosen += got
    assert len(chosen) == N_ITEMS

    # 3) 라벨러 쌍 배정: 15개 쌍을 돌리고, 남는 10개는 부하가 가장 적은 쌍으로
    rng.shuffle(chosen)
    pairs = list(itertools.combinations(range(1, N_LABELERS + 1), 2))
    assign, load = [], Counter()
    cycles, rest = divmod(N_ITEMS, len(pairs))
    for _ in range(cycles):
        order = pairs[:]
        rng.shuffle(order)
        assign += order
    left_pairs = pairs[:]
    rng.shuffle(left_pairs)
    for a, b in assign:
        load[a] += 1
        load[b] += 1
    for _ in range(rest):
        left_pairs.sort(key=lambda p: (load[p[0]] + load[p[1]], rng.random()))
        p = left_pairs.pop(0)
        assign.append(p)
        load[p[0]] += 1
        load[p[1]] += 1
    rng.shuffle(assign)

    items = []
    for r, (a, b) in zip(chosen, assign):
        if rng.random() < 0.5:
            a, b = b, a
        items.append((r, a, b))
    items.sort(key=lambda x: x[0]["문항ID"])

    # 4) 저장
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "pilot2_assignment.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID", "단계", "라벨러1", "라벨러2"])
        for r, a, b in items:
            w.writerow([r["문항ID"], STAGE, a, b])

    for l in range(1, N_LABELERS + 1):
        mine = [r for r, a, b in items if l in (a, b)]
        rng.shuffle(mine)
        with open(os.path.join(OUT_DIR, f"labeler_{l}_v1.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(LABELER_COLUMNS)
            for r in mine:
                w.writerow([r["문항ID"], STAGE, r["텍스트_마스킹"], r["원댓글_마스킹"], "", "", ""])

    # 5) 요약
    print(f"2차 파일럿 {len(items)}개 -> {OUT_DIR}")
    print("라벨러별 문항 수:", dict(sorted(load.items())))
    pair_count = Counter(tuple(sorted((a, b))) for _, a, b in items)
    print("쌍별 문항 수:", dict(sorted(pair_count.items())))
    print("가명별:", dict(sorted(Counter(r["가명"] for r, _, _ in items).items())))
    print("기수별:", dict(sorted(Counter(r["기수"] for r, _, _ in items).items())))
    print("댓글유형:", dict(Counter(r["댓글유형"] for r, _, _ in items)))
    print("한 영상 최대:", max(Counter(r["영상ID"] for r, _, _ in items).values()))


if __name__ == "__main__":
    main()
