# -*- coding: utf-8 -*-
"""
속성 태그 라벨링 시트 만들기 (6명)
==================================
계획서 3.2·4장과 속성 태그 가이드라인 v1.1(합친 분석용 8개 + 참고용 4개)로, 6명이 나눠 태그를 붙이는 시트를 만든다.

입력 : labeling/goldset_final.csv   (정답 감성 라벨)
        labeling/goldset_master.csv  (마스킹된 댓글·원댓글)
        labeling/tags/explore_300.csv (태그 후보를 뽑는 데 쓴 댓글. 교정 파일럿에서 뺀다)
출력 : labeling/tags/sheets/tag_main_1.csv ~ _6.csv    본 라벨링 (1인당 약 350개, v1.1 태그 12열)
        (교정 파일럿 시트 tag_calib_*.csv 는 v1 열로 이미 끝났으며 WRITE_CALIB=True 일 때만 다시 쓴다)
        labeling/tags/sheets/tag_assignment.csv         배정표 (배포하지 않음)

실행 : python build_tag_sheets.py

설계
  - 대상(본): test 세트에서 정답 감성이 긍정·부정·중립인 1,491개. 해당없음에는 태그를 붙이지 않는다.
  - 교정 60개: dev 세트에서 감성이 긍정·부정·중립인 댓글 중 explore_300에 없는 것에서 뽑는다 (test와 겹치지 않고 정답 수에 넣지 않음).
  - 이중 600개: test 문항 중 600개를 감성별로 층화해 뽑고, 6명 중 2명(15쌍)에 40개씩 배정한다. 1인당 이중 200개.
  - 단독 891개: 나머지를 감성별로 섞어 6명에게 번갈아 배정한다.
  - 라벨러에게는 정답 감성을 보여주지 않는다 (감성이 태그 판단에 영향을 주지 않도록).
  - 각 시트는 문항 순서를 섞는다. 시드가 같으면 같은 결과가 나온다.
"""

import csv
import itertools
import os
import random
from collections import Counter, defaultdict

csv.field_size_limit(10 ** 9)

BASE = os.path.dirname(os.path.abspath(__file__))
L = os.path.join(BASE, "labeling")
OUT = os.path.join(L, "tags", "sheets")
SEED = 20261206
N_LAB = 6
N_CALIB = 60
N_DOUBLE = 600
TAGS = ["솔직·털털", "당당·적극", "배려·순수", "똑똑·현명", "가식·계산적", "무례·이기적", "미숙·경박", "귀여움·유머",
        "소극·신중(참고)", "감정적·예민(참고)", "눈치·자기객관화부족(참고)", "생활력·가정적(참고)"]     # v1.1: 분석용 8 + 참고용 4
WRITE_CALIB = False          # 교정 파일럿은 v1 열(태그 15개)로 끝났다. 다시 만들지 않는다 (배정 난수는 그대로 유지)
COLUMNS = ["문항ID", "단계", "댓글", "원댓글(답글인 경우)"] + TAGS + ["완료", "메모"]


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_sheet(path, items, stage, rng):
    rows = items[:]
    rng.shuffle(rows)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r["문항ID"], stage, r["텍스트_마스킹"], r["원댓글_마스킹"]] + [""] * len(TAGS) + ["", ""])


def main():
    rng = random.Random(SEED)
    gold = {r["문항ID"]: r for r in read(os.path.join(L, "goldset_final.csv"))}
    master = {r["문항ID"]: r for r in read(os.path.join(L, "goldset_master.csv"))}
    explore = {r["문항ID"] for r in read(os.path.join(L, "tags", "explore_300.csv"))}
    ok = {"긍정", "부정", "중립"}

    test_pool = sorted(i for i, r in gold.items() if r["세트"] == "test" and r["최종라벨"] in ok)
    calib_pool = sorted(i for i, r in gold.items() if r["세트"] == "dev" and r["최종라벨"] in ok and i not in explore)
    assert not set(test_pool) & set(calib_pool)

    # 교정 60개: 감성 비율을 유지해 무작위 추출
    calib = rng.sample(calib_pool, N_CALIB)

    # 이중 600개: 감성별 층화 추출
    by_label = defaultdict(list)
    for i in test_pool:
        by_label[gold[i]["최종라벨"]].append(i)
    double = []
    for lab in sorted(by_label):
        k = round(N_DOUBLE * len(by_label[lab]) / len(test_pool))
        double += rng.sample(by_label[lab], k)
    # 반올림 오차를 맞춘다
    rest = [i for i in test_pool if i not in set(double)]
    while len(double) < N_DOUBLE:
        j = rng.choice(rest); rest.remove(j); double.append(j)
    while len(double) > N_DOUBLE:
        double.pop()
    double_set = set(double)
    single = [i for i in test_pool if i not in double_set]

    # 이중 배정: 15쌍에 40개씩
    pairs = list(itertools.combinations(range(1, N_LAB + 1), 2))
    rng.shuffle(double)
    owner = defaultdict(set)
    assign_double = {}
    for k, i in enumerate(double):
        pr = pairs[k % len(pairs)]
        assign_double[i] = pr
        owner[pr[0]].add(i); owner[pr[1]].add(i)

    # 단독 배정: 감성별로 섞어 번갈아 배정, 시작 라벨러는 돌려가며
    assign_single = {}
    load = Counter()
    for lab in sorted(by_label):
        items = [i for i in single if gold[i]["최종라벨"] == lab]
        rng.shuffle(items)
        order = sorted(range(1, N_LAB + 1), key=lambda l: (load[l], rng.random()))
        for k, i in enumerate(items):
            l = order[k % N_LAB]
            assign_single[i] = l
            owner[l].add(i)
            load[l] += 1

    os.makedirs(OUT, exist_ok=True)
    srng = random.Random(SEED + 1)
    for l in range(1, N_LAB + 1):
        if WRITE_CALIB:
            write_sheet(os.path.join(OUT, f"tag_calib_{l}.csv"), [master[i] for i in calib], "태그교정", srng)
        write_sheet(os.path.join(OUT, f"tag_main_{l}.csv"), [master[i] for i in sorted(owner[l])], "태그본", srng)

    with open(os.path.join(OUT, "tag_assignment.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID", "단계", "유형", "라벨러1", "라벨러2", "정답감성", "가명", "기수"])
        for i in sorted(calib):
            w.writerow([i, "태그교정", "교정", "전원", "", gold[i]["최종라벨"], gold[i]["가명"], gold[i]["기수"]])
        for i in sorted(owner_all := set(test_pool)):
            if i in assign_double:
                a, b = assign_double[i]
                w.writerow([i, "태그본", "이중", a, b, gold[i]["최종라벨"], gold[i]["가명"], gold[i]["기수"]])
            else:
                w.writerow([i, "태그본", "단독", assign_single[i], "", gold[i]["최종라벨"], gold[i]["가명"], gold[i]["기수"]])

    print(f"교정 {len(calib)}개 (dev, explore_300 제외 풀 {len(calib_pool)}개), 본 {len(test_pool)}개 = 이중 {len(double)} + 단독 {len(single)}")
    print("라벨러별 본 문항 수:", {l: len(owner[l]) for l in range(1, N_LAB + 1)},
          " (+ 교정 60개)")
    print("이중 쌍별 문항 수:", sorted(Counter(assign_double.values()).values())[:3], "...", sorted(Counter(assign_double.values()).values())[-3:])
    print("감성 분포(본):", dict(Counter(gold[i]["최종라벨"] for i in test_pool)),
          "이중:", dict(Counter(gold[i]["최종라벨"] for i in double)),
          "교정:", dict(Counter(gold[i]["최종라벨"] for i in calib)))


if __name__ == "__main__":
    main()
