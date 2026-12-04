# -*- coding: utf-8 -*-
"""
H1 보충 분석
============
1) 반분 신뢰도: 기수를 둘로 나눠, 한쪽 기수들의 가명별 평균 NSS가 다른쪽 기수들의 가명별 평균 NSS를 예측하는지 본다.
   (가명이 기수를 넘어 일관된 신호라면 두 평균의 순위가 비슷해야 한다.) 같은 기수·성별 안에서 가명 표지를 섞은 순열로 귀무분포를 만든다.
2) 검정력 모의실험: 실제 설계(셀 106개)와 관측된 잔차 분산으로, 가명 효과가 ICC 0.07~0.37일 때 순열검정이 얼마나 자주 p<0.05를 내는지 본다.
   "효과 없음"과 "효과가 있어도 못 찾았음"을 구분하기 위한 것이다.
실행 : .venv/bin/python h1_extra.py
"""
import itertools, os
import numpy as np
from scipy.stats import spearmanr
import h1_analysis as H

OUT = os.path.join(H.OUT, "h1_extra_report.txt")
lines = []
def out(s=""):
    print(s, flush=True); lines.append(s)

rows, gender_of = H.load_data()
C = H.conf_matrix(H.confusion_from_holdout())
cells = H.build_cells(rows)
keys, counts, ai, si, g = H.cells_to_arrays(cells, gender_of, counts_for_min=cells)
raw = np.array([H.nss_from_counts(c) for c in counts])
corr = np.array([H.nss_from_counts(H.correct_counts(c, C)) for c in counts])
n_alias, n_season = ai.max() + 1, si.max() + 1


def split_half(y, ai_, rng_perm=None):
    """9개 기수를 4:5로 나누는 모든 경우(126가지)에서 가명별 평균 NSS의 Spearman 상관의 평균."""
    rs = []
    for A in itertools.combinations(range(n_season), 4):
        B = [s for s in range(n_season) if s not in A]
        ma = np.full(n_alias, np.nan); mb = np.full(n_alias, np.nan)
        for a in range(n_alias):
            ia = np.where((ai_ == a) & np.isin(si, A))[0]; ib = np.where((ai_ == a) & np.isin(si, B))[0]
            if len(ia) and len(ib):
                ma[a], mb[a] = y[ia].mean(), y[ib].mean()
        ok = ~np.isnan(ma) & ~np.isnan(mb)
        rs.append(spearmanr(ma[ok], mb[ok])[0])
    return float(np.nanmean(rs))

rng = np.random.default_rng(20261203)
out("== H1 보충 분석 ==")
out("[1] 반분 신뢰도: 4개 기수 평균과 나머지 5개 기수 평균의 가명 순위 상관 (126가지 분할 평균)")
for name, y in (("원값", raw), ("오분류 보정", corr)):
    obs = split_half(y, ai)
    null = []
    for _ in range(1000):
        null.append(split_half(y, H.permute_aliases(ai, si, g, rng)))
    null = np.array(null)
    p = (1 + (null >= obs).sum()) / 1001
    out(f"  {name}: 평균 Spearman = {obs:+.3f}, 귀무분포 평균 {null.mean():+.3f} (95% {np.percentile(null, 2.5):+.3f} ~ {np.percentile(null, 97.5):+.3f}), 순열 p = {p:.3f}")

out("")
out("[2] 검정력 모의실험 (실제 설계 셀 {}개, 관측 잔차 분산 {:.3f}, 성별 효과 0, 기수 효과 0)".format(len(keys), np.var(raw, ddof=1)))
X, _, SS = H.design_matrices(ai, si, g)
ve = float(np.var(raw, ddof=1))
n_sim, n_perm = 40, 99
for va in (0.0, 0.01, 0.02, 0.04, 0.08):
    hits = 0
    iccs = []
    for _ in range(n_sim):
        a = rng.normal(0, np.sqrt(va), n_alias)
        y = a[ai] + rng.normal(0, np.sqrt(ve - va if va < ve else 0.0), len(ai))
        icc = H.icc_alias(*H.reml_fit(y, X, *(H.design_matrices(ai, si, g)[1:]))[:3])
        iccs.append(icc)
        p = H.perm_pvalue(y, ai, si, g, icc, n_perm, rng)
        hits += p <= 0.05
    out(f"  가명 분산 {va:.2f} (참 ICC {va / ve:.2f}): 평균 추정 ICC {np.mean(iccs):.3f}, p<=0.05 비율 {hits}/{n_sim} = {hits / n_sim:.0%}")
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
