# -*- coding: utf-8 -*-
"""
H3 속성 태그 분석 (계획서 6.3, 무료 집계 방식)
=============================================
같은 가명의 속성 태그 프로필이 기수를 넘어 일관되고, 다른 가명 사이보다 비슷한지 검정한다.

태그 판정기(tag_classifier.py)는 개별 댓글 F1 0.6에 미달했으므로 0/1 판정 대신 확률을 셀별로 평균해
"셀의 태그 비율 추정치"로 쓴다. 집계 수준에서 사람 정답과의 가명별 상관이 0.8 이상인 태그만 주 분석에 쓴다.
  주 분석 태그: 배려·순수(0.89), 귀여움·유머(0.80)
  경계(민감도 분석): 가식·계산적(0.75)
  참고(결과만 제시): 무례·이기적(0.61), 당당·적극(-0.23), 감정적·예민(-0.04)
  * 이 선정 기준은 판정기 결과를 본 뒤 정했다(사후). 보고서에 밝힌다.

입력 : labeling/tags/judge/corpus_tags.csv   감성이 해당없음이 아닌 댓글의 태그 확률
        config/pseudonyms.csv                 성별
출력 : analysis/h3/h3_cells.csv              셀별 태그 비율(확률 평균)
        analysis/h3/h3_report.txt

실행 : .venv/bin/python h3_analysis.py

방법 (H1·H2와 같은 틀)
  (1) 태그마다 셀 비율에 대해 가명 ICC (성별 고정, 가명·기수 무작위, REML) + 기수·성별 안 순열검정
  (2) 반분 신뢰도: 4개 기수 평균과 나머지 5개 기수 평균의 가명 순위 상관 (126가지 분할 평균)
  (3) 프로필 유사도: 태그 비율을 표준화하고 기수 평균을 뺀 벡터의 유클리드 거리.
      다른 가명·다른 기수 쌍의 평균 거리 - 같은 가명·다른 기수 쌍의 평균 거리 (양수면 같은 가명이 더 비슷), 순열검정
"""

import csv
import itertools
import os
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

import h1_analysis as H

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "analysis", "h3")
MAIN = ["배려·순수", "귀여움·유머"]
BORDER = ["가식·계산적"]
REF = ["무례·이기적", "당당·적극", "감정적·예민"]
ALL = MAIN + BORDER + REF
SEED = 20261210


def load_cells(gender_of):
    sums = defaultdict(lambda: np.zeros(len(ALL))); n = defaultdict(int)
    with open(os.path.join(BASE, "labeling", "tags", "judge", "corpus_tags.csv"), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["가명"] not in H.BASE_ALIASES:
                continue
            k = (r["가명"], int(r["기수"]))
            sums[k] += [float(r["확률_" + t]) for t in ALL]
            n[k] += 1
    keys = sorted(k for k in n if n[k] >= H.MIN_CELL)
    R = np.array([sums[k] / n[k] for k in keys])
    seasons = sorted({k[1] for k in keys})
    ai = np.array([H.BASE_ALIASES.index(k[0]) for k in keys]); si = np.array([seasons.index(k[1]) for k in keys])
    g = np.array([gender_of[k[0]] for k in keys])
    return keys, R, ai, si, g, np.array([n[k] for k in keys]), sorted(set(n) - set(keys))


def split_half(y, ai, si, n_alias, n_season):
    rs = []
    for A in itertools.combinations(range(n_season), 4):
        ma = np.full(n_alias, np.nan); mb = np.full(n_alias, np.nan)
        for a in range(n_alias):
            ia = (ai == a) & np.isin(si, A); ib = (ai == a) & ~np.isin(si, A)
            if ia.any() and ib.any():
                ma[a], mb[a] = y[ia].mean(), y[ib].mean()
        ok = ~np.isnan(ma) & ~np.isnan(mb)
        rs.append(spearmanr(ma[ok], mb[ok])[0])
    return float(np.nanmean(rs))


def profile_stat(Z, ai, si, g):
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    n = len(ai); up = np.triu(np.ones((n, n), bool), 1)
    sa = up & (ai[:, None] == ai[None, :]) & (si[:, None] != si[None, :])
    da = up & (ai[:, None] != ai[None, :]) & (si[:, None] != si[None, :]) & (g[:, None] == g[None, :])
    return D[da].mean() - D[sa].mean()


def profile_test(R, cols, ai, si, g, B, rng):
    Z = R[:, cols].copy()
    Z = (Z - Z.mean(0)) / Z.std(0)
    for s in set(si):
        Z[si == s] -= Z[si == s].mean(0)
    obs = profile_stat(Z, ai, si, g)
    null = np.array([profile_stat(Z, H.permute_aliases(ai, si, g, rng), si, g) for _ in range(B)])
    return obs, null, (1 + (null >= obs).sum()) / (1 + B)


def main():
    rng = np.random.default_rng(SEED)
    os.makedirs(OUT, exist_ok=True)
    _, gender_of = H.load_data()
    keys, R, ai, si, g, n, dropped = load_cells(gender_of)
    lines = []
    out = lines.append
    out("== H3 속성 태그 분석 (판정기 확률을 셀별로 평균한 태그 비율) ==")
    out(f"셀 {len(keys)}개 (해당없음 제외 댓글 {H.MIN_CELL}개 미만 제외: " + ", ".join(f"{a} {s}기" for a, s in dropped) + f"), 셀당 평균 댓글 {n.mean():.0f}개")
    out("주 분석 태그: " + ", ".join(MAIN) + " | 경계: " + ", ".join(BORDER) + " | 참고: " + ", ".join(REF))
    out("* 태그 선정 기준(가명 단위 상관 0.8 이상)은 판정기 결과를 본 뒤 정한 사후 기준이다.")

    with open(os.path.join(OUT, "h3_cells.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["가명", "기수", "댓글수"] + ALL)
        for k, r, c in zip(keys, R, n):
            w.writerow([k[0], k[1], c] + [f"{v:.4f}" for v in r])

    out("")
    out("[1] 태그별 가명 ICC (성별 고정, 가명·기수 무작위, REML)와 순열검정, 반분 신뢰도")
    n_alias, n_season = ai.max() + 1, si.max() + 1
    for t, name in enumerate(ALL):
        y = R[:, t]
        B = 2000 if name in MAIN + BORDER else 1000
        icc, (va, vs, ve), b = H.fit_icc(y, ai, si, g)
        p = H.perm_pvalue(y, ai, si, g, icc, B, rng)
        sh = split_half(y, ai, si, n_alias, n_season)
        null = [split_half(y, H.permute_aliases(ai, si, g, rng), si, n_alias, n_season) for _ in range(300)]
        psh = (1 + sum(x >= sh for x in null)) / 301
        tot = va + vs + ve
        tag = "주" if name in MAIN else ("경계" if name in BORDER else "참고")
        out(f"  [{tag}] {name}: ICC {icc:.3f}, 순열 p {p:.4f} ({B}회) | 분산 가명 {va / tot:.0%}, 기수 {vs / tot:.0%}, 잔차 {ve / tot:.0%} "
            f"| 성별(여-남) {b:+.4f} | 반분 Spearman {sh:+.2f} (p {psh:.3f})")

    out("")
    out("[2] 태그 프로필 유사도: (다른 가명·다른 기수 평균 거리) - (같은 가명·다른 기수 평균 거리). 양수면 같은 가명이 더 비슷")
    for label, cols, B in (("주 분석 2개 태그", [0, 1], 2000), ("주 + 경계 3개 태그", [0, 1, 2], 2000), ("6개 태그 전체(참고)", list(range(6)), 1000)):
        obs, null, p = profile_test(R, cols, ai, si, g, B, rng)
        out(f"  {label}: 차이 {obs:+.3f}, 귀무분포 평균 {null.mean():+.3f} (표준편차 {null.std():.3f}), z {(obs - null.mean()) / null.std():+.2f}, 순열 p {p:.4f}")

    out("")
    out("[3] 가명별 태그 비율 (셀 비율의 기수 평균, 괄호는 기수 간 표준편차). 비율은 판정기 확률 평균이라 절대값보다 순위를 볼 것")
    out("  " + f"{'가명':<6}" + "".join(f"{t:>14}" for t in MAIN + BORDER))
    for a in sorted(set(ai), key=lambda a: -R[ai == a, 0].mean()):
        nm = H.BASE_ALIASES[a]
        cells = "".join(f"{R[ai == a, t].mean() * 100:>8.1f}% ({R[ai == a, t].std(ddof=1) * 100:.1f})" for t in range(3))
        out(f"  {nm}({'여' if gender_of[nm] else '남'}){cells}")

    text = "\n".join(lines)
    open(os.path.join(OUT, "h3_report.txt"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
