# -*- coding: utf-8 -*-
"""
H1 감성 분석 (계획서 6.1)
=========================
(가명, 기수) 셀의 순감성 점수(NSS)에서 가명이 설명하는 분산 비율(ICC)이 0보다 큰지 검정한다.

  NSS = (긍정 - 부정) / (긍정 + 부정 + 중립)      해당없음은 분모에서 뺀다
  모형: NSS = 성별(고정) + 가명(무작위) + 기수(무작위) + 오차      ICC(가명) = 분산(가명) / 전체 분산
  귀무가설: 같은 기수·같은 성별 안에서 가명 표지를 섞어도 같은 수준의 ICC가 나온다 -> 순열검정

입력 : labeling/judge/corpus_labels.csv         (make_corpus_labels.py, 댓글별 감성 라벨과 확신도)
        labeling/judge/pred_ens6b.csv, split_v2.csv, labeling/goldset_final.csv   (오분류 보정용 혼동행렬: holdout)
        processed/comments_clean.csv             (좋아요 수), config/pseudonyms.csv (성별)
출력 : analysis/h1/h1_cells.csv                  셀별 라벨 수와 NSS (원값, 보정값)
        analysis/h1/h1_report.txt                결과 리포트

실행 : .venv/bin/python h1_analysis.py            (순열 2,000회, 부트스트랩 1,000회)
        .venv/bin/python h1_analysis.py --check    분산성분 추정 코드를 시뮬레이션으로 검증만 한다

설계 메모
  - 분석 대상 가명은 9개 기수 모두에 있는 기본 가명 12개. 경수(4개 기수), 정희(3개 기수)는 제외(참고용).
  - 해당없음을 뺀 댓글이 30개 미만인 셀은 제외한다 (계획서 6장).
  - 분산성분은 REML로 추정한다 (statsmodels 없이 numpy/scipy로 직접 구현, --check 로 검증).
  - 오분류 보정: holdout의 (정답, 예측) 혼동행렬 C의 역행렬로 셀의 예측 분포를 정답 분포로 되돌린다.
    보정과 불확실성(부트스트랩)에는 C의 표집 오차와 셀 안 댓글의 표집 오차를 모두 넣는다.
"""

import argparse
import csv
import math
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

csv.field_size_limit(10 ** 9)
BASE = os.path.dirname(os.path.abspath(__file__))
J = os.path.join(BASE, "labeling", "judge")
OUT = os.path.join(BASE, "analysis", "h1")
LABELS = ["긍정", "부정", "중립", "해당없음"]
BASE_ALIASES = ["영수", "영호", "영식", "영철", "광수", "상철", "영숙", "정숙", "순자", "영자", "옥순", "현숙"]
MIN_CELL = 30
SEED = 20261202


# ---------------------------------------------------------------------------
# REML 분산성분 추정: y = X b + A a + S s + e
# ---------------------------------------------------------------------------
def design_matrices(alias_idx, season_idx, gender):
    n = len(alias_idx)
    na, ns = max(alias_idx) + 1, max(season_idx) + 1
    A = np.zeros((n, na)); S = np.zeros((n, ns))
    A[np.arange(n), alias_idx] = 1; S[np.arange(n), season_idx] = 1
    X = np.column_stack([np.ones(n), np.asarray(gender, dtype=float)])
    return X, A @ A.T, S @ S.T


def reml_fit(y, X, AA, SS):
    """(분산_가명, 분산_기수, 분산_오차, 성별 계수)를 돌려준다."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    I = np.eye(n)
    v0 = max(np.var(y), 1e-6)

    def nll(theta):
        va, vs, ve = np.exp(theta)
        V = va * AA + vs * SS + ve * I
        try:
            c = cho_factor(V, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        VX = cho_solve(c, X)
        Vy = cho_solve(c, y)
        XtVX = X.T @ VX
        try:
            cx = cho_factor(XtVX, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        bhat = cho_solve(cx, X.T @ Vy)
        r = y - X @ bhat
        Vr = cho_solve(c, r)
        logdetV = 2 * np.sum(np.log(np.diag(c[0])))
        logdetX = 2 * np.sum(np.log(np.diag(cx[0])))
        return 0.5 * (logdetV + logdetX + r @ Vr)

    best = None
    for frac in ([0.3, 0.3, 0.3], [0.05, 0.05, 0.8], [0.6, 0.05, 0.2]):
        th0 = np.log(np.array(frac) * v0 + 1e-9)
        res = minimize(nll, th0, method="L-BFGS-B", bounds=[(-20, 3)] * 3)
        if best is None or res.fun < best.fun:
            best = res
    va, vs, ve = np.exp(best.x)
    V = va * AA + vs * SS + ve * I
    c = cho_factor(V, lower=True)
    bhat = np.linalg.solve(X.T @ cho_solve(c, X), X.T @ cho_solve(c, y))
    return va, vs, ve, bhat[1]


def icc_alias(va, vs, ve):
    t = va + vs + ve
    return va / t if t > 0 else 0.0


# ---------------------------------------------------------------------------
# 시뮬레이션 검증
# ---------------------------------------------------------------------------
def simulate(rng, va, vs, ve, gender_effect=0.1):
    alias_idx = np.repeat(np.arange(12), 9)
    season_idx = np.tile(np.arange(9), 12)
    gender = (alias_idx >= 6).astype(int)
    a = rng.normal(0, math.sqrt(va), 12); s = rng.normal(0, math.sqrt(vs), 9)
    y = gender_effect * gender + a[alias_idx] + s[season_idx] + rng.normal(0, math.sqrt(ve), len(alias_idx))
    return y, alias_idx, season_idx, gender


def check():
    rng = np.random.default_rng(1)
    for va, vs, ve in ((0.03, 0.015, 0.01), (0.0, 0.015, 0.01)):
        ests = []
        for _ in range(200):
            y, ai, si, g = simulate(rng, va, vs, ve)
            X, AA, SS = design_matrices(ai, si, g)
            ests.append(reml_fit(y, X, AA, SS))
        e = np.array(ests)
        iccs = [icc_alias(*r[:3]) for r in ests]
        true_icc = va / (va + vs + ve)
        print(f"참값 분산(가명, 기수, 오차)=({va}, {vs}, {ve}), ICC {true_icc:.3f}")
        print(f"  추정 평균 ({e[:, 0].mean():.4f}, {e[:, 1].mean():.4f}, {e[:, 2].mean():.4f}), ICC 평균 {np.mean(iccs):.3f}, "
              f"ICC 중앙값 {np.median(iccs):.3f}, 성별 계수 평균 {e[:, 3].mean():.3f} (참값 0.1)")
    # 순열검정 보정(귀무가설일 때 p<0.05 비율)
    rng = np.random.default_rng(2)
    hits, trials = 0, 40
    for _ in range(trials):
        y, ai, si, g = simulate(rng, 0.0, 0.015, 0.01)
        X, AA, SS = design_matrices(ai, si, g)
        obs = icc_alias(*reml_fit(y, X, AA, SS)[:3])
        cnt = 0
        for _ in range(99):
            ai2 = permute_aliases(ai, si, g, rng)
            _, AA2, _ = design_matrices(ai2, si, g)
            cnt += icc_alias(*reml_fit(y, X, AA2, SS)[:3]) >= obs
        hits += (1 + cnt) / 100 <= 0.05
    print(f"귀무가설(가명 효과 없음)일 때 순열검정 p<=0.05 비율: {hits}/{trials} (기대 약 0.05)")


def permute_aliases(alias_idx, season_idx, gender, rng):
    """같은 기수, 같은 성별 안에서 가명 표지를 섞는다."""
    out = np.array(alias_idx).copy()
    for s in set(season_idx):
        for g in (0, 1):
            m = np.where((np.asarray(season_idx) == s) & (np.asarray(gender) == g))[0]
            out[m] = rng.permutation(out[m])
    return out


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_data():
    gender_of = {}
    for r in read(os.path.join(BASE, "config", "pseudonyms.csv")):
        gender_of[r["가명"]] = 0 if r["성별"] == "남" else 1
    likes = {}
    clean = os.path.join(BASE, "processed", "comments_clean.csv")
    if os.path.exists(clean):
        for r in read(clean):
            likes[f"{r['영상ID']}|{r['댓글ID']}"] = int(float(r["좋아요수"] or 0))
    else:   # 공개 레포: 전체 댓글 파일 대신 분석 대상 댓글의 좋아요 수만 담은 파일
        for r in read(os.path.join(BASE, "processed", "comment_likes.csv")):
            likes[r["문항키"]] = int(r["좋아요수"])
    rows = []
    for r in read(os.path.join(J, "corpus_labels.csv")):
        if r["가명"] not in BASE_ALIASES:
            continue
        rows.append({"alias": r["가명"], "season": int(r["기수"]), "label": r["라벨"], "conf": float(r["확신도"]),
                     "source": r["가명출처"], "likes": likes.get(r["문항키"], 0)})
    return rows, gender_of


def confusion_from_holdout():
    gold = {r["문항ID"]: r["최종라벨"] for r in read(os.path.join(BASE, "labeling", "goldset_final.csv"))}
    split = {r["문항ID"]: r["구분"] for r in read(os.path.join(J, "split_v2.csv"))}
    pred = {r["문항ID"]: r["LLM라벨"] for r in read(os.path.join(J, "pred_ens6b.csv"))}
    pairs = [(gold[i], pred[i]) for i in gold if split.get(i) == "holdout"]
    return pairs


def conf_matrix(pairs):
    cnt = Counter(pairs)
    C = np.zeros((4, 4))
    for i, t in enumerate(LABELS):
        tot = sum(cnt[(t, p)] for p in LABELS)
        for j, p in enumerate(LABELS):
            C[i, j] = cnt[(t, p)] / tot
    return C


def correct_counts(pred_counts, C):
    """예측 라벨 수 -> 정답 라벨 수 추정 (C의 전치 역행렬, 음수는 0으로 자르고 합을 보존)."""
    total = pred_counts.sum()
    t = np.linalg.solve(C.T, pred_counts / total)
    t = np.clip(t, 0, None)
    t = t / t.sum() * total
    return t


def nss_from_counts(c):
    d = c[0] + c[1] + c[2]
    return (c[0] - c[1]) / d if d > 0 else float("nan")


# ---------------------------------------------------------------------------
# 셀 집계와 ICC
# ---------------------------------------------------------------------------
def build_cells(rows, weight=None, min_conf=0.0, exclude_source=None):
    """셀(가명, 기수) -> 예측 라벨 수 벡터(해당없음 포함, 가중 가능)."""
    cells = defaultdict(lambda: np.zeros(4))
    for r in rows:
        if r["conf"] < min_conf or r["source"] == exclude_source:
            continue
        w = 1.0 if weight is None else weight(r)
        cells[(r["alias"], r["season"])][LABELS.index(r["label"])] += w
    return cells


def cells_to_arrays(cell_values, gender_of, min_cell=MIN_CELL, counts_for_min=None):
    keys = sorted(cell_values)
    if counts_for_min is not None:
        keys = [k for k in keys if counts_for_min[k][:3].sum() >= min_cell]
    aliases = sorted({k[0] for k in keys}); seasons = sorted({k[1] for k in keys})
    ai = np.array([aliases.index(k[0]) for k in keys]); si = np.array([seasons.index(k[1]) for k in keys])
    g = np.array([gender_of[k[0]] for k in keys])
    y = np.array([cell_values[k] for k in keys])
    return keys, y, ai, si, g


def fit_icc(y, ai, si, g):
    X, AA, SS = design_matrices(ai, si, g)
    va, vs, ve, b = reml_fit(y, X, AA, SS)
    return icc_alias(va, vs, ve), (va, vs, ve), b


def perm_pvalue(y, ai, si, g, obs, B, rng):
    X, _, SS = design_matrices(ai, si, g)
    cnt = 0
    for _ in range(B):
        ai2 = permute_aliases(ai, si, g, rng)
        _, AA2, _ = design_matrices(ai2, si, g)
        cnt += icc_alias(*reml_fit(y, X, AA2, SS)[:3]) >= obs
    return (1 + cnt) / (1 + B)


def pct(a, lo=2.5, hi=97.5):
    return np.percentile(a, lo), np.percentile(a, hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--perm", type=int, default=2000)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    if args.check:
        check()
        return
    rng = np.random.default_rng(SEED)
    os.makedirs(OUT, exist_ok=True)
    lines = []
    out = lines.append

    rows, gender_of = load_data()
    pairs = confusion_from_holdout()
    C = conf_matrix(pairs)
    cells = build_cells(rows)
    keys, counts, ai, si, g = cells_to_arrays(cells, gender_of, counts_for_min=cells)
    excluded = sorted(set(cells) - set(keys))
    out(f"== H1 감성 분석 ==")
    out(f"분석 댓글 {len(rows):,}개 (기본 가명 12개), 셀 {len(cells)}개 중 해당없음을 뺀 댓글이 {MIN_CELL}개 미만이라 제외한 셀 {len(excluded)}개: "
        + ", ".join(f"{a} {s}기({int(cells[(a, s)][:3].sum())}개)" for a, s in excluded))
    out(f"사용 셀 {len(keys)}개, 셀당 평균 {counts[:, :3].sum(1).mean():.0f}개 (최소 {int(counts[:, :3].sum(1).min())})")

    # 오분류 보정 전/후 셀 NSS
    raw = np.array([nss_from_counts(c) for c in counts])
    corr_counts = np.array([correct_counts(c, C) for c in counts])
    corr = np.array([nss_from_counts(c) for c in corr_counts])
    out("")
    out("[오분류 보정에 쓴 혼동행렬] holdout 962개, 행 = 정답, 열 = 예측 (행별 비율)")
    out("  " + "".join(f"{x:>9}" for x in [""] + LABELS))
    for i, t in enumerate(LABELS):
        out("  " + f"{t:>8}" + "".join(f"{C[i, j]:>9.3f}" for j in range(4)))
    out(f"  보정 전 NSS 평균 {raw.mean():+.3f} -> 보정 후 {corr.mean():+.3f} (모델이 부정을 더 많이 내는 편향을 되돌림)")

    with open(os.path.join(OUT, "h1_cells.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["가명", "기수", "성별", "긍정", "부정", "중립", "해당없음", "NSS_원값", "NSS_보정"])
        for k, c, r0, r1, gg in zip(keys, counts, raw, corr, g):
            w.writerow([k[0], k[1], "여" if gg else "남"] + [int(x) for x in c] + [f"{r0:.4f}", f"{r1:.4f}"])

    results = {}
    for name, y in (("원값(보정 없음)", raw), ("오분류 보정", corr)):
        icc, (va, vs, ve), b = fit_icc(y, ai, si, g)
        p = perm_pvalue(y, ai, si, g, icc, args.perm, rng)
        results[name] = (icc, va, vs, ve, b, p)

    # 부트스트랩: 셀 안 댓글 재추출 + 혼동행렬 재추출
    boots = {"원값(보정 없음)": [], "오분류 보정": []}
    for _ in range(args.boot):
        Cb = conf_matrix([pairs[k] for k in rng.integers(0, len(pairs), len(pairs))])
        if np.linalg.cond(Cb) > 1e6:
            continue
        cb = np.array([rng.multinomial(int(c.sum()), c / c.sum()) for c in counts]).astype(float)
        yr = np.array([nss_from_counts(c) for c in cb])
        yc = np.array([nss_from_counts(correct_counts(c, Cb)) for c in cb])
        boots["원값(보정 없음)"].append(fit_icc(yr, ai, si, g)[0])
        boots["오분류 보정"].append(fit_icc(yc, ai, si, g)[0])

    out("")
    out("[H1 결과] 가명 ICC (성별 고정, 가명·기수 무작위 효과, REML)")
    for name, (icc, va, vs, ve, b, p) in results.items():
        lo, hi = pct(boots[name])
        tot = va + vs + ve
        out(f"  {name}: ICC = {icc:.3f}  (부트스트랩 95% 구간 {lo:.3f} ~ {hi:.3f}),  순열검정 p = {p:.4f}  ({args.perm}회)")
        out(f"      분산 비율: 가명 {va / tot:.1%}, 기수 {vs / tot:.1%}, 잔차 {ve / tot:.1%}  (분산 {va:.4f} / {vs:.4f} / {ve:.4f}), 성별 계수(여-남) {b:+.3f}")

    out("  주의: 위 부트스트랩 구간은 셀 안 댓글의 표집 오차와 혼동행렬 오차만 반영한다. 가명이 12개뿐이라는 불확실성은 들어 있지 않아 실제보다 좁다. 이 부분은 h1_extra_report.txt의 검정력 모의실험과 반분 신뢰도로 판단한다.")

    # 가명별 기술 통계
    out("")
    out("[가명별 NSS] 보정값, 기수 사이 평균과 표준편차 (셀 수)")
    by_alias = defaultdict(list)
    for k, v in zip(keys, corr):
        by_alias[k[0]].append(v)
    for a in sorted(by_alias, key=lambda a: np.mean(by_alias[a])):
        v = np.array(by_alias[a])
        out(f"  {a}({'여' if gender_of[a] else '남'}): 평균 {v.mean():+.3f}, 표준편차 {v.std(ddof=1):.3f}, 범위 {v.min():+.3f}~{v.max():+.3f} ({len(v)}개 셀)")

    # 강건성 점검
    out("")
    out("[강건성 점검] 가명 ICC (보정 전 / 보정 후), 같은 순열 횟수의 1/4로 p 계산")
    Bp = max(200, args.perm // 4)

    def robust(label, cells_dict, use_counts=None):
        kk, cc, a2, s2, g2 = cells_to_arrays(cells_dict, gender_of, counts_for_min=use_counts if use_counts is not None else cells_dict)
        if len(set(a2)) < 4 or len(set(s2)) < 3:
            out(f"  {label}: 셀이 부족해 생략")
            return
        yr = np.array([nss_from_counts(c) for c in cc])
        yc = np.array([nss_from_counts(correct_counts(c, C)) for c in cc])
        ir, (_, _, _), _ = fit_icc(yr, a2, s2, g2)
        ic, _, _ = fit_icc(yc, a2, s2, g2)
        pr = perm_pvalue(yr, a2, s2, g2, ir, Bp, rng)
        out(f"  {label}: 셀 {len(kk)}개, ICC {ir:.3f} (p {pr:.3f}) / {ic:.3f}")

    robust("기준(위와 같은 설정)", cells)
    robust("확신도 0.9 이상 댓글만(보정 없는 값이 주 의미)", build_cells(rows, min_conf=0.9), use_counts=build_cells(rows, min_conf=0.9))
    robust("원댓글 상속 댓글 제외", build_cells(rows, exclude_source="원댓글상속"))
    wf = lambda r: 1.0 + math.log1p(r["likes"])
    cw = build_cells(rows, weight=wf)
    robust("좋아요 가중 (가중 = 1 + ln(1+좋아요))", cw, use_counts=cells)
    for s in sorted({k[1] for k in keys}):
        sub = {k: v for k, v in cells.items() if k[1] != s}
        robust(f"{s}기 제외", sub)

    text = "\n".join(lines)
    with open(os.path.join(OUT, "h1_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
