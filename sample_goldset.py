# -*- coding: utf-8 -*-
"""
정답 세트(gold set) 샘플링 스크립트
==================================

입력 : processed/comments_clean.csv      (preprocess.py의 결과)
        config/pseudonyms.csv
출력 : labeling/goldset_master.csv        전체 메타데이터 (라벨러에게 보여 주지 않음)
        labeling/labeler_1.csv ~ _6.csv    라벨러별 작업 시트 (가명·기수·영상 정보 없음)
        labeling/sampling_report.csv       (가명, 기수) 셀별 풀 크기와 표본 수

실행 : python sample_goldset.py            (파이썬 기본 라이브러리만 사용)
        같은 SEED면 항상 같은 결과가 나옵니다.

샘플링 규칙 (계획서 4장)
  1. 풀: 가명이 특정된 댓글(댓글 내 언급 + 원댓글 상속)에서 '다른기수언급'을 뺀 것.
         MIN_SEASONS개 기수 이상에 등장하는 가명만 사용 (경수·정희는 참고용이라 제외).
         같은 내용(마스킹 텍스트 + 원댓글)의 중복은 하나만 남김.
  2. 가명 x 기수 셀마다 최소 MIN_PER_CELL개를 먼저 배정하고, 나머지는 셀 크기의
     제곱근에 비례해 배정 (큰 셀이 표본을 독차지하지 않도록).
  3. 셀 안에서는 무작위 추출. 한 영상이 MAX_PER_VIDEO개를 넘지 않도록 제한.
  4. 셀 단위로 dev 1/3, test 2/3로 나눔. dev 안에서 PILOT_SIZE개가 파일럿.
  5. 이중 라벨링: 파일럿 전체 + test에서 DOUBLE_TEST_SIZE개.
  6. 속성 태그 후보: test를 무작위 순서로 늘어놓고 앞쪽 TAG_CANDIDATES개를 후보로 표시.
     감성 라벨링이 끝난 뒤 '해당없음'이 아닌 후보 중 순번이 낮은 500개에 태그를 붙임.
"""

import csv
import math
import os
import random
import re
from collections import Counter, defaultdict

csv.field_size_limit(10 ** 9)

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_PATH = os.path.join(BASE_DIR, "processed", "comments_clean.csv")
PSEUDONYM_PATH = os.path.join(BASE_DIR, "config", "pseudonyms.csv")
OUT_DIR = os.path.join(BASE_DIR, "labeling")

SEED = 20261108
TOTAL = 3000               # 정답 세트 크기
DEV_SIZE = 1000            # 나머지(2,000)는 test
PILOT_SIZE = 300           # dev 중 파일럿 (전부 이중 라벨링)
DOUBLE_TEST_SIZE = 300     # test 중 이중 라벨링 (파일럿 300 + 300 = 전체 600)
TAG_CANDIDATES = 700       # 속성 태그 후보 수 (해당없음 제외하고 500개를 채우기 위한 여유분)
N_LABELERS = 6

MIN_SEASONS = 5            # 분석 대상 가명의 최소 등장 기수
MIN_PER_CELL = 15          # (가명, 기수) 셀마다 먼저 보장하는 표본 수
MAX_PER_VIDEO = 15         # 한 영상에서 뽑을 수 있는 최대 댓글 수

MASTER_COLUMNS = [
    "문항ID", "세트", "단계", "이중라벨", "라벨러1", "라벨러2", "태그순번", "태그후보",
    "기수", "가명", "가명출처", "영상ID", "댓글ID", "댓글유형", "좋아요수",
    "텍스트_마스킹", "원댓글_마스킹", "댓글내용",
]
LABELER_COLUMNS = ["문항ID", "단계", "댓글", "원댓글(답글인 경우)", "감성", "속성태그", "메모"]


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------
def largest_remainder(exact, total):
    """실수 배정량을 합이 total인 정수로 바꾼다 (소수부가 큰 순서로 1씩 더함)."""
    base = {k: int(v) for k, v in exact.items()}
    rest = total - sum(base.values())
    order = sorted(exact, key=lambda k: exact[k] - base[k], reverse=True)
    for k in order[:rest]:
        base[k] += 1
    return base


def allocate_with_caps(capacity, weights, total):
    """weights에 비례해 total을 나누되 각 칸이 capacity를 넘지 않게 한다."""
    if total > sum(capacity.values()):
        raise ValueError("풀이 요청한 표본 수보다 작습니다.")
    alloc, free, remaining = {}, set(capacity), total
    exact = {}
    while free:
        wsum = sum(weights[k] for k in free)
        exact = {k: remaining * weights[k] / wsum for k in free}
        over = [k for k in free if exact[k] >= capacity[k]]
        if not over:
            break
        for k in over:
            alloc[k] = capacity[k]
            remaining -= capacity[k]
            free.discard(k)
    if free:
        alloc.update(largest_remainder(exact, remaining))
    return alloc


def read_alias_seasons():
    """가명 -> 등장 기수 집합."""
    seasons = defaultdict(set)
    with open(PSEUDONYM_PATH, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            seasons[r["가명"].strip()].add(int(r["기수"]))
    return seasons


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------------------
# 풀 만들기와 추출
# ---------------------------------------------------------------------------
def build_pool(rng):
    alias_seasons = read_alias_seasons()
    core = {a for a, s in alias_seasons.items() if len(s) >= MIN_SEASONS}
    with open(IN_PATH, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    rng.shuffle(rows)                          # 중복 중 어느 것이 남을지도 무작위로
    seen, pool = set(), defaultdict(list)
    for r in rows:
        if r["가명"] not in core or r["다른기수언급"] != "0":
            continue
        key = (r["텍스트_마스킹"], r["원댓글_마스킹"])
        if key in seen:
            continue
        seen.add(key)
        pool[(r["가명"], int(r["기수"]))].append(r)
    return pool, sorted(core)


def draw_cell(rows, n, rng, video_count):
    """한 셀에서 n개를 무작위로 뽑는다. 영상당 상한을 지키되, 모자라면 상한을 풀어서 채운다."""
    order = rows[:]
    rng.shuffle(order)
    chosen, chosen_ids = [], set()
    for r in order:
        if len(chosen) == n:
            break
        if video_count[r["영상ID"]] >= MAX_PER_VIDEO:
            continue
        chosen.append(r)
        chosen_ids.add(r["댓글ID"])
        video_count[r["영상ID"]] += 1
    relaxed = 0
    if len(chosen) < n:
        for r in order:
            if len(chosen) == n:
                break
            if r["댓글ID"] in chosen_ids:
                continue
            chosen.append(r)
            chosen_ids.add(r["댓글ID"])
            video_count[r["영상ID"]] += 1
            relaxed += 1
    return chosen, relaxed


def main():
    rng = random.Random(SEED)
    pool, core = build_pool(rng)
    cells = sorted(pool)
    print(f"분석 가명 {len(core)}개: {', '.join(core)}")
    print(f"풀: {sum(len(v) for v in pool.values()):,}개 댓글, 셀 {len(cells)}개")

    # 1) 셀별 표본 수 배정
    base = {c: min(MIN_PER_CELL, len(pool[c])) for c in cells}
    capacity = {c: len(pool[c]) - base[c] for c in cells}
    weights = {c: math.sqrt(capacity[c]) if capacity[c] > 0 else 0.0 for c in cells}
    extra_cells = [c for c in cells if capacity[c] > 0]
    extra = allocate_with_caps({c: capacity[c] for c in extra_cells},
                               {c: weights[c] for c in extra_cells},
                               TOTAL - sum(base.values()))
    quota = {c: base[c] + extra.get(c, 0) for c in cells}
    assert sum(quota.values()) == TOTAL

    # 2) 셀별 추출 (작은 셀부터: 영상 상한을 먼저 쓰게 해 작은 셀이 밀리지 않도록)
    video_count, sample, relaxed_total = Counter(), [], 0
    for c in sorted(cells, key=lambda c: (len(pool[c]), c)):
        chosen, relaxed = draw_cell(pool[c], quota[c], rng, video_count)
        relaxed_total += relaxed
        for r in chosen:
            r["_cell"] = c
        sample.extend(chosen)

    # 3) dev / test 분할 (셀마다 1/3씩, 합이 정확히 DEV_SIZE)
    by_cell = defaultdict(list)
    for r in sample:
        by_cell[r["_cell"]].append(r)
    dev_quota = largest_remainder({c: len(v) * DEV_SIZE / TOTAL for c, v in by_cell.items()}, DEV_SIZE)
    for c, v in by_cell.items():
        rng.shuffle(v)
        for i, r in enumerate(v):
            r["_set"] = "dev" if i < dev_quota[c] else "test"
    dev = [r for r in sample if r["_set"] == "dev"]
    test = [r for r in sample if r["_set"] == "test"]

    # 4) 파일럿, 이중 라벨링, 태그 후보
    for r in sample:
        r["_stage"], r["_double"], r["_tag_rank"] = "본라벨링", 0, ""
    rng.shuffle(dev)
    for r in dev[:PILOT_SIZE]:
        r["_stage"], r["_double"] = "파일럿", 1
    rng.shuffle(test)
    for r in test[:DOUBLE_TEST_SIZE]:
        r["_double"] = 1
    rng.shuffle(test)                              # 이중 라벨링 대상과 태그 순서를 서로 독립으로
    for i, r in enumerate(test, start=1):
        r["_tag_rank"] = i

    # 5) 문항 ID와 라벨러 배정
    rng.shuffle(sample)
    for i, r in enumerate(sample, start=1):
        r["_qid"] = f"G{i:04d}"
    load = Counter()
    for i, r in enumerate(sample):
        r["_l1"] = i % N_LABELERS                  # 주 라벨러: 정확히 균등
        r["_l2"] = ""
        load[r["_l1"]] += 1
    doubles = [r for r in sample if r["_double"]]
    rng.shuffle(doubles)
    for r in doubles:                              # 두 번째 라벨러: 주 라벨러가 아니고 작업량이 가장 적은 사람
        cand = [l for l in range(N_LABELERS) if l != r["_l1"]]
        low = min(load[l] for l in cand)
        r["_l2"] = rng.choice([l for l in cand if load[l] == low])
        load[r["_l2"]] += 1

    # 6) 저장
    os.makedirs(OUT_DIR, exist_ok=True)
    ordered = sorted(sample, key=lambda r: r["_qid"])
    master_rows = []
    for r in ordered:
        master_rows.append([
            r["_qid"], r["_set"], r["_stage"], r["_double"],
            r["_l1"] + 1, (r["_l2"] + 1) if r["_l2"] != "" else "",
            r["_tag_rank"], 1 if (r["_tag_rank"] != "" and r["_tag_rank"] <= TAG_CANDIDATES) else 0,
            r["기수"], r["가명"], r["가명출처"], r["영상ID"], r["댓글ID"], r["댓글유형"], r["좋아요수"],
            r["텍스트_마스킹"], r["원댓글_마스킹"], r["댓글내용"],
        ])
    write_csv(os.path.join(OUT_DIR, "goldset_master.csv"), MASTER_COLUMNS, master_rows)

    for l in range(N_LABELERS):
        mine = [r for r in ordered if r["_l1"] == l or r["_l2"] == l]
        mine.sort(key=lambda r: (r["_stage"] != "파일럿", r["_qid"]))      # 파일럿 먼저
        write_csv(os.path.join(OUT_DIR, f"labeler_{l + 1}.csv"), LABELER_COLUMNS,
                  [[r["_qid"], r["_stage"], r["텍스트_마스킹"], r["원댓글_마스킹"], "", "", ""] for r in mine])

    cell_dev = Counter((r["_cell"], r["_set"]) for r in sample)
    write_csv(os.path.join(OUT_DIR, "sampling_report.csv"),
              ["가명", "기수", "풀", "표본", "dev", "test"],
              [[c[0], c[1], len(pool[c]), quota[c], cell_dev[(c, "dev")], cell_dev[(c, "test")]] for c in cells])

    # 7) 요약
    print(f"\n표본 {len(sample):,}개 = dev {len(dev):,} + test {len(test):,}")
    print(f"파일럿 {PILOT_SIZE}, 이중 라벨링 {len(doubles)}, 태그 후보 {TAG_CANDIDATES}")
    print(f"영상당 상한을 풀어서 채운 댓글: {relaxed_total}개, 한 영상 최대 {max(video_count.values())}개")
    print("라벨러별 작업량:", {l + 1: load[l] for l in range(N_LABELERS)})
    print("가명별 표본:", dict(sorted(Counter(r["가명"] for r in sample).items())))
    print("기수별 표본:", dict(sorted(Counter(r["기수"] for r in sample).items())))
    print(f"\n저장 위치: {OUT_DIR}")


if __name__ == "__main__":
    main()
