# -*- coding: utf-8 -*-
"""
H2 키워드 분석 (계획서 6.2)
===========================
같은 가명의 기수 간 키워드 유사도가 서로 다른 가명 사이보다 높은지 검정한다.

입력 : analysis/h2/tokens.jsonl   (h2_tokenize.py. 댓글별 키워드 후보와 감성 라벨)
        config/pseudonyms.csv      (성별)
출력 : analysis/h2/h2_keywords.csv      가명별 TF-IDF 상위 10개와 log-odds 상위 10개
        analysis/h2/h2_report.txt        결과 리포트

실행 : .venv/bin/python h2_analysis.py [--perm 2000]

분석 틀
  (1) 가명 단위 키워드: 가명의 모든 댓글을 한 문서로 보고 TF-IDF 상위 10개(IDF는 셀 단위 문서 빈도로 계산), 같은 성별의 다른 가명과 비교한 log-odds(z) 상위 10개.
      키워드는 몇 개 기수에서 반복되는지 함께 표시한다.
  (2) 셀 유사도: (가명, 기수) 셀을 문서로 TF-IDF 벡터 -> 기수별 평균 벡터를 빼고 -> 코사인 유사도.
      같은 가명의 서로 다른 기수 쌍(SA)과 같은 성별 서로 다른 가명의 쌍(DA)의 평균 유사도 차이를
      "같은 기수, 같은 성별 안에서 가명 표지를 섞는" 순열검정(H1과 같은 방식)으로 검정한다.
      * 기수 평균을 뺀 벡터는 같은 기수의 셀끼리 유사도가 음수로 치우친다. 그래서 주 지표는 DA에서 같은 기수 쌍을 뺀
        "서로 다른 기수의 서로 다른 가명" 쌍과 비교한다. 같은 기수 쌍을 포함한 계획서 원안 지표도 함께 보고한다.
  (3) 가명별: 가명마다 (자기 다른 기수 셀과의 평균 유사도) - (같은 성별 다른 가명과의 평균 유사도), 같은 순열로 p를 구하고 BH 보정.
  분석 대상은 감성이 긍정·부정·중립인 댓글(해당없음 제외), 기본 가명 12개, H1과 같은 셀(해당없음 제외 30개 이상).
"""

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np

import h1_analysis as H

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "analysis", "h2")
MIN_DF = 30          # 어휘에 넣는 최소 댓글 수 (전체 말뭉치 기준)
SEED = 20261204


def load_tokens(include_na=False, min_conf=0.0):
    rows = []
    for l in open(os.path.join(OUT, "tokens.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r["alias"] not in H.BASE_ALIASES or r["conf"] < min_conf:
            continue
        if not include_na and r["label"] == "해당없음":
            continue
        rows.append(r)
    return rows


def build_vocab(rows):
    df = Counter()
    for r in rows:
        df.update(set(r["tokens"]))
    vocab = sorted(w for w, c in df.items() if c >= MIN_DF)
    return vocab, {w: i for i, w in enumerate(vocab)}


def doc_counts(rows, keyfn, widx):
    """문서(키)별 단어 빈도 행렬과 문서별 댓글 수, 단어가 나온 댓글 수."""
    keys = sorted({keyfn(r) for r in rows}, key=str)
    kidx = {k: i for i, k in enumerate(keys)}
    M = np.zeros((len(keys), len(widx)))
    D = np.zeros((len(keys), len(widx)))      # 단어가 나온 댓글 수
    n = np.zeros(len(keys))
    for r in rows:
        i = kidx[keyfn(r)]
        n[i] += 1
        c = Counter(t for t in r["tokens"] if t in widx)
        for t, v in c.items():
            M[i, widx[t]] += v
            D[i, widx[t]] += 1
    return keys, M, D, n


def idf_of(M):
    df = (M > 0).sum(0)
    return np.log((1 + M.shape[0]) / (1 + df)) + 1


def tfidf(M, idf=None):
    tf = np.where(M > 0, 1 + np.log(np.maximum(M, 1)), 0)
    X = tf * (idf_of(M) if idf is None else idf)
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norm, 1e-12)


def log_odds_z(counts_a, counts_b, prior):
    """정보 사전분포 log-odds ratio와 z값 (Monroe, Colaresi, Quinn 2008)."""
    a0, b0, p0 = counts_a.sum(), counts_b.sum(), prior.sum()
    ya, yb = counts_a + prior, counts_b + prior
    delta = np.log(ya / (a0 + p0 - ya)) - np.log(yb / (b0 + p0 - yb))
    var = 1 / ya + 1 / yb
    return delta / np.sqrt(var)


def cell_similarity(rows, widx, gender_of, min_cell=H.MIN_CELL):
    keys, M, D, n = doc_counts(rows, lambda r: (r["alias"], r["season"]), widx)
    keep = [i for i, k in enumerate(keys) if n[i] >= min_cell]
    keys = [keys[i] for i in keep]; M = M[keep]
    X = tfidf(M)
    seasons = np.array([k[1] for k in keys])
    for s in set(seasons):
        m = seasons == s
        X[m] = X[m] - X[m].mean(0, keepdims=True)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    S = Xn @ Xn.T
    ai = np.array([H.BASE_ALIASES.index(k[0]) for k in keys])
    si = np.array([sorted(set(seasons)).index(k[1]) for k in keys])
    g = np.array([gender_of[k[0]] for k in keys])
    return keys, S, ai, si, g


def stats(S, ai, si, g):
    """SA(같은 가명 다른 기수), DA_diff(같은 성별 다른 가명 다른 기수), DA_all(같은 성별 다른 가명 같은 기수 포함) 평균 유사도."""
    n = len(ai)
    same_a = ai[:, None] == ai[None, :]
    same_s = si[:, None] == si[None, :]
    same_g = g[:, None] == g[None, :]
    up = np.triu(np.ones((n, n), dtype=bool), 1)
    sa = S[up & same_a & ~same_s]
    da_diff = S[up & ~same_a & same_g & ~same_s]
    da_all = S[up & ~same_a & same_g]
    return sa.mean(), da_diff.mean(), da_all.mean()


def per_alias_stat(S, ai, si, g, a):
    n = len(ai)
    own = np.where(ai == a)[0]
    if len(own) < 2:
        return np.nan
    gender = g[own[0]]
    other = np.where((ai != a) & (g == gender))[0]
    v_own, v_oth = [], []
    for i in own:
        for j in own:
            if si[i] != si[j] and i < j:
                v_own.append(S[i, j])
        for j in other:
            if si[i] != si[j]:
                v_oth.append(S[i, j])
    return np.mean(v_own) - np.mean(v_oth)


def bh(p):
    p = np.asarray(p, float)
    m = len(p); order = np.argsort(p)
    adj = np.empty(m); prev = 1.0
    for rank, idx in enumerate(order[::-1]):
        k = m - rank
        prev = min(prev, p[idx] * m / k)
        adj[idx] = prev
    return adj


def permutation_test(S, ai, si, g, B, rng):
    obs = stats(S, ai, si, g)
    null = np.zeros((B, 3))
    obs_alias = np.array([per_alias_stat(S, ai, si, g, a) for a in sorted(set(ai))])
    null_alias = np.zeros((B, len(obs_alias)))
    amap = {a: k for k, a in enumerate(sorted(set(ai)))}
    for b in range(B):
        ai2 = H.permute_aliases(ai, si, g, rng)
        null[b] = stats(S, ai2, si, g)
        for a in set(ai2):
            null_alias[b, amap[a]] = per_alias_stat(S, ai2, si, g, a)
    return obs, null, obs_alias, null_alias


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    _, gender_of = H.load_data()
    lines = []
    out = lines.append

    rows = load_tokens()
    vocab, widx = build_vocab(rows)
    out("== H2 키워드 분석 ==")
    out(f"분석 댓글 {len(rows):,}개 (감성이 긍정·부정·중립인 것), 어휘 {len(vocab):,}개 (댓글 {MIN_DF}개 이상에 등장)")

    # (1) 가명별 키워드
    aliases = [a for a in H.BASE_ALIASES]
    keys, M, D, n = doc_counts(rows, lambda r: r["alias"], widx)
    cellkeys, Mc, Dc, nc = doc_counts(rows, lambda r: (r["alias"], r["season"]), widx)
    X = tfidf(M, idf_of(Mc))          # 가명 문서의 TF에 셀(가명, 기수) 106여 개를 문서로 본 IDF를 쓴다 (12개 문서만으로는 IDF가 거의 평평하다)
    prior = M.sum(0) + 0.01
    prior = prior / prior.sum() * 500          # 사전분포 강도 500
    cidx = {k: i for i, k in enumerate(cellkeys)}
    seasons_of = defaultdict(list)
    for (a, s) in cellkeys:
        seasons_of[a].append(s)

    def seasons_with(a, w):
        """해당 가명에서 그 단어가 3개 댓글 이상에 나온 기수의 수."""
        return sum(Dc[cidx[(a, s)], widx[w]] >= 3 for s in seasons_of[a])

    out("")
    out("[1] 가명별 키워드. TF-IDF 상위 10개와 같은 성별 다른 가명 대비 log-odds(z) 상위 10개. 괄호는 그 단어가 3개 댓글 이상에 나온 기수 수(최대 9)")
    kw_rows = []
    for k, a in enumerate(keys):
        gnd = gender_of[a]
        others = [i for i, b in enumerate(keys) if b != a and gender_of[b] == gnd]
        top_tf = np.argsort(-X[k])[:10]
        z = log_odds_z(M[k], M[others].sum(0), prior)
        ok = M[k] >= 30
        top_lo = [i for i in np.argsort(-z) if ok[i]][:10]
        fmt = lambda idxs, sc: ", ".join(f"{vocab[i]}({seasons_with(a, vocab[i])})" for i in idxs)
        out(f"  {a}({'여' if gnd else '남'}, 댓글 {int(n[k]):,}개)")
        out(f"    TF-IDF : {fmt(top_tf, X[k])}")
        out(f"    log-odds: {fmt(top_lo, z)}")
        for r_, i in enumerate(top_tf):
            kw_rows.append([a, "TF-IDF", r_ + 1, vocab[i], f"{X[k, i]:.4f}", seasons_with(a, vocab[i])])
        for r_, i in enumerate(top_lo):
            kw_rows.append([a, "log-odds", r_ + 1, vocab[i], f"{z[i]:.2f}", seasons_with(a, vocab[i])])
    with open(os.path.join(OUT, "h2_keywords.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["가명", "방법", "순위", "키워드", "점수", "3댓글이상_등장_기수수"])
        w.writerows(kw_rows)

    # (2)(3) 셀 유사도 분석
    def run(label, rws, B):
        v2, w2 = build_vocab(rws)[0], build_vocab(rws)[1]
        ck, S, ai, si, g = cell_similarity(rws, w2, gender_of)
        obs, null, oa, na = permutation_test(S, ai, si, g, B, rng)
        return ck, S, ai, si, g, obs, null, oa, na

    ck, S, ai, si, g, obs, null, oa, na = run("기준", rows, args.perm)
    out("")
    out(f"[2] 셀 유사도 (셀 {len(ck)}개, 기수 평균을 뺀 TF-IDF 코사인, 순열 {args.perm}회)")
    names = ["주 지표: 같은 가명 다른 기수(SA) - 다른 가명 다른 기수(DA)", "계획서 원안: SA - 다른 가명 쌍 전체(같은 기수 포함)"]
    for j, (nm, o, nl) in enumerate(((names[0], obs[0] - obs[1], null[:, 0] - null[:, 1]), (names[1], obs[0] - obs[2], null[:, 0] - null[:, 2]))):
        p = (1 + (nl >= o).sum()) / (1 + len(nl))
        out(f"  {nm}")
        out(f"    관측 차이 {o:+.4f}, 귀무분포 평균 {nl.mean():+.4f} (표준편차 {nl.std():.4f}), 효과크기 z = {(o - nl.mean()) / nl.std():+.2f}, 순열 p = {p:.4f}")
    out(f"  평균 유사도: SA {obs[0]:+.4f}, DA(다른 기수) {obs[1]:+.4f}, DA(전체) {obs[2]:+.4f}")

    out("")
    out("[3] 가명별 (자기 다른 기수 셀과의 유사도 - 같은 성별 다른 가명과의 유사도), 순열 p와 BH 보정")
    alias_list = sorted(set(ai))
    pv = []
    for k, a in enumerate(alias_list):
        pv.append((1 + (na[:, k] >= oa[k]).sum()) / (1 + len(na)))
    padj = bh(pv)
    for k, a in enumerate(alias_list):
        nm = H.BASE_ALIASES[a]
        out(f"  {nm}: 차이 {oa[k]:+.4f}, 귀무분포 평균 {na[:, k].mean():+.4f}, p {pv[k]:.4f}, BH 보정 p {padj[k]:.4f}")

    # 강건성
    out("")
    out("[4] 강건성 (주 지표 SA - DA(다른 기수), 순열 500회)")
    for label, rws in (("해당없음 댓글까지 포함", load_tokens(include_na=True)),
                       ("확신도 0.9 이상 댓글만", load_tokens(min_conf=0.9)),
                       ("긍정 댓글만", [r for r in rows if r["label"] == "긍정"]),
                       ("부정 댓글만", [r for r in rows if r["label"] == "부정"])):
        ck2, S2, ai2, si2, g2 = cell_similarity(rws, build_vocab(rws)[1], gender_of)
        o2, nl2, _, _ = permutation_test(S2, ai2, si2, g2, 500, rng)
        d = o2[0] - o2[1]; nl = nl2[:, 0] - nl2[:, 1]
        out(f"  {label}: 셀 {len(ck2)}개, 차이 {d:+.4f}, z {(d - nl.mean()) / nl.std():+.2f}, p {(1 + (nl >= d).sum()) / (1 + len(nl)):.3f}")
    # 같은 기수 쌍 효과 점검
    out("")
    out("[5] 참고: 다른 기수 평균 벡터를 빼지 않은 경우 (기수 효과가 그대로 있는 유사도)")
    keys0, M0, D0, n0 = doc_counts(rows, lambda r: (r["alias"], r["season"]), widx)
    keep = [i for i, k in enumerate(keys0) if n0[i] >= H.MIN_CELL]
    keys0 = [keys0[i] for i in keep]
    X0 = tfidf(M0[keep])
    S0 = X0 @ X0.T
    ai0 = np.array([H.BASE_ALIASES.index(k[0]) for k in keys0]); si0 = np.array([sorted({k[1] for k in keys0}).index(k[1]) for k in keys0])
    g0 = np.array([gender_of[k[0]] for k in keys0])
    o0, nl0, _, _ = permutation_test(S0, ai0, si0, g0, 500, rng)
    d = o0[0] - o0[1]; nl = nl0[:, 0] - nl0[:, 1]
    out(f"  차이 {d:+.4f}, z {(d - nl.mean()) / nl.std():+.2f}, p {(1 + (nl >= d).sum()) / (1 + len(nl)):.3f}")

    text = "\n".join(lines)
    with open(os.path.join(OUT, "h2_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
