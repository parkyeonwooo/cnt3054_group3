# -*- coding: utf-8 -*-
"""
속성 태그 교정 파일럿 일치도 (6명, 같은 60개 댓글)
===============================================
입력 : labeling/tags/returned/tag_calib_1.csv ~ _6.csv   라벨러가 태그 열에 1을 표시해 돌려준 파일
        labeling/tags/sheets/tag_assignment.csv           (문항 집합 확인용)
출력 : labeling/tags/tag_calib_report.txt                 리포트
        labeling/tags/tag_calib_matrix.csv                문항 x 태그, 표시한 라벨러 수 (규칙 검토용)

실행 : python3 compute_tag_kappa.py

계산
  - 태그마다 "붙임/안 붙임" 이진 판단으로 본다. 한 문항을 6명이 각각 판단했으므로 라벨러 쌍 15개의 판단을 모두 합쳐
    하나의 Cohen's κ(양방향 합산)를 구하고, 문항을 복원추출하는 부트스트랩(1,000회)으로 신뢰구간을 구한다.
  - 6명이 모두 판단한 문항으로 Fleiss' κ도 구한다.
  - 계획서 기준: 태그별 κ 0.5 이상. 이 값은 60개 문항에서 양성이 몇 개뿐인 태그는 크게 흔들린다(양성 수를 같이 표시).
  - 형식 점검: 문항 누락, 완료 칸 빈칸, 태그 3개 초과, 1이 아닌 값.
  - 합치기 후보: 서로 다른 라벨러가 같은 문항에 다른 태그를 붙인 횟수가 많은 태그 쌍을 찾고, 합쳤을 때 κ를 다시 잰다.
"""

import csv
import itertools
import os
from collections import Counter, defaultdict

import numpy as np

csv.field_size_limit(10 ** 9)
BASE = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(BASE, "labeling", "tags")
N_LAB = 6
BOOT = 1000
SEED = 20261207


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def pooled_kappa(X):
    """X: (라벨러, 문항) 이진 배열(nan 가능). 라벨러 쌍을 모두 합쳐 양방향 κ를 구한다."""
    n11 = n10 = n00 = 0
    for a, b in itertools.combinations(range(X.shape[0]), 2):
        m = ~np.isnan(X[a]) & ~np.isnan(X[b])
        x, y = X[a][m], X[b][m]
        n11 += ((x == 1) & (y == 1)).sum()
        n00 += ((x == 0) & (y == 0)).sum()
        n10 += (x != y).sum()
    n = n11 + n00 + n10
    if n == 0:
        return None
    po = (n11 + n00) / n
    p = (2 * n11 + n10) / (2 * n)
    pe = p * p + (1 - p) * (1 - p)
    return None if pe >= 1 else (po - pe) / (1 - pe)


def fleiss_kappa(X):
    """모든 라벨러가 판단한 문항만 사용."""
    ok = ~np.isnan(X).any(axis=0)
    Y = X[:, ok]
    r, n = Y.shape
    k1 = Y.sum(0)
    p1 = k1.sum() / (r * n)
    pbar = ((k1 * (k1 - 1) + (r - k1) * (r - k1 - 1)) / (r * (r - 1))).mean()
    pe = p1 * p1 + (1 - p1) * (1 - p1)
    return None if pe >= 1 else (pbar - pe) / (1 - pe)


def main():
    lines = []
    out = lines.append
    master = [r for r in read(os.path.join(T, "sheets", "tag_assignment.csv"))[1:] if r[1] == "태그교정"]
    items = sorted(r[0] for r in master)
    sent = {r[0]: r[5] for r in master}
    idx = {i: k for k, i in enumerate(items)}

    tags, memos = None, defaultdict(list)
    X = np.full((N_LAB, len(items), 15), np.nan)
    issues = []
    for l in range(1, N_LAB + 1):
        rows = read(os.path.join(T, "returned", f"tag_calib_{l}.csv"))
        h = rows[0]
        tags = tags or h[4:19]
        assert h[4:19] == tags, f"라벨러{l}: 태그 열이 다릅니다"
        seen = Counter()
        for r in rows[1:]:
            if not r or not r[0].strip():
                continue
            i = r[0].strip()
            seen[i] += 1
            if i not in idx:
                issues.append(f"라벨러{l}: 모르는 문항 {i}")
                continue
            vals = [c.strip() for c in r[4:19]]
            for t, v in zip(tags, vals):
                if v not in ("", "1"):
                    issues.append(f"라벨러{l}: {i} '{t}' 칸에 '{v}' (1이 아닌 값)")
            marked = [v == "1" for v in vals]
            done = len(r) > 19 and r[19].strip() == "1"
            if not done and not any(marked):
                issues.append(f"라벨러{l}: {i} 완료 칸이 비어 있고 태그도 없음 -> 판단 누락으로 처리")
                continue
            if not done:
                issues.append(f"라벨러{l}: {i} 태그는 있는데 완료 칸이 비어 있음 -> 판단한 것으로 처리")
            if sum(marked) > 3:
                issues.append(f"라벨러{l}: {i} 태그 {sum(marked)}개 (3개 초과)")
            X[l - 1, idx[i], :] = [1.0 if m else 0.0 for m in marked]
            if len(r) > 20 and r[20].strip():
                memos[l].append((i, r[20].strip()))
        miss = set(items) - set(seen)
        if miss:
            issues.append(f"라벨러{l}: 누락 문항 {sorted(miss)}")
        dup = [i for i, c in seen.items() if c > 1]
        if dup:
            issues.append(f"라벨러{l}: 중복 문항 {dup}")

    out("== 속성 태그 교정 파일럿 일치도 (6명, 60개 문항) ==")
    out(f"형식 점검: 문제 {len(issues)}건")
    for s in issues:
        out(f"  - {s}")
    out("")
    judged = (~np.isnan(X[:, :, 0])).sum(1)
    out("라벨러별 판단한 문항 수: " + ", ".join(f"{l + 1}번 {judged[l]}" for l in range(N_LAB)))

    rng = np.random.default_rng(SEED)
    out("")
    out("[태그별 일치도] 붙인 라벨러 수 분포와 κ (기준: 0.5 이상)")
    out(f"  {'태그':<18}{'양성 표시':>8}{'1명 이상':>9}{'3명 이상':>9}{'pooled κ':>10}{'95% 구간':>16}{'Fleiss κ':>10}  판정")
    res = {}
    for t, name in enumerate(tags):
        Xt = X[:, :, t]
        k = pooled_kappa(Xt)
        bs = []
        for _ in range(BOOT):
            s = rng.integers(0, len(items), len(items))
            v = pooled_kappa(Xt[:, s])
            if v is not None:
                bs.append(v)
        lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))
        fk = fleiss_kappa(Xt)
        cnt = np.nansum(Xt, axis=0)
        res[name] = (k, lo, hi, fk, int(np.nansum(Xt)), int((cnt >= 1).sum()), int((cnt >= 3).sum()))
        verdict = "통과" if (k is not None and k >= 0.5) else ("경계(구간이 0.5를 걸침)" if (hi >= 0.5 if bs else False) else "미달")
        out(f"  {name:<18}{int(np.nansum(Xt)):>8}{int((cnt >= 1).sum()):>9}{int((cnt >= 3).sum()):>9}"
            f"{(k if k is not None else float('nan')):>10.3f}{lo:>8.2f}~{hi:<6.2f}{(fk if fk is not None else float('nan')):>10.3f}  {verdict}")

    anyX = np.where(np.isnan(X[:, :, 0]), np.nan, np.nan_to_num(X).max(axis=2))
    out("")
    out(f"[태그를 하나라도 붙였는가] pooled κ {pooled_kappa(anyX):.3f}, Fleiss κ {fleiss_kappa(anyX):.3f} "
        f"(문항 중 3명 이상이 태그를 붙인 문항 {int((np.nansum(anyX, axis=0) >= 3).sum())}개)")

    out("")
    out("[라벨러별 태그 부여 패턴] 문항당 평균 태그 수, 다른 라벨러와의 평균 일치도(이진 판단 전체, 정확도)")
    for l in range(N_LAB):
        m = ~np.isnan(X[l, :, 0])
        per = np.nansum(X[l], axis=1)[m].mean()
        agree = []
        for o in range(N_LAB):
            if o == l:
                continue
            both = m & ~np.isnan(X[o, :, 0])
            agree.append((X[l][both] == X[o][both]).mean())
        top = Counter({tags[t]: int(np.nansum(X[l, :, t])) for t in range(15)}).most_common(3)
        out(f"  {l + 1}번: 문항당 태그 {per:.2f}개, 일치율 {np.mean(agree):.3f}, 많이 쓴 태그 " + ", ".join(f"{a} {b}" for a, b in top if b))

    # 태그 쌍 혼동: 같은 문항에서 한 사람은 X, 다른 사람은 Y(자신은 X 없음)
    swap = Counter()
    for a, b in itertools.permutations(range(N_LAB), 2):
        for i in range(len(items)):
            if np.isnan(X[a, i, 0]) or np.isnan(X[b, i, 0]):
                continue
            ta = {t for t in range(15) if X[a, i, t] == 1}
            tb = {t for t in range(15) if X[b, i, t] == 1}
            for x in ta - tb:
                for y in tb - ta:
                    if x < y:
                        swap[(x, y)] += 1
    out("")
    out("[가장 자주 엇갈린 태그 쌍] 같은 문항에서 한 명은 A, 다른 한 명은 B만 붙인 횟수 (라벨러 쌍 합산)")
    for (x, y), c in swap.most_common(10):
        out(f"  {tags[x]} <-> {tags[y]}: {c}회")

    # 합치기 후보
    out("")
    out("[합치기 후보] 엇갈림이 많은 태그 쌍을 합쳤을 때 pooled κ")
    for (x, y), c in swap.most_common(8):
        merged = np.where(np.isnan(X[:, :, x]), np.nan, np.maximum(np.nan_to_num(X[:, :, x]), np.nan_to_num(X[:, :, y])))
        out(f"  {tags[x]} + {tags[y]}: κ {pooled_kappa(merged):.3f} (합치기 전 {res[tags[x]][0]:.3f}, {res[tags[y]][0]:.3f})")

    out("")
    out("[라벨러 메모] 규칙이 애매했던 곳")
    for l in sorted(memos):
        for i, m in memos[l]:
            out(f"  {l}번 {i}: {m}")

    # 문항 x 태그 행렬
    with open(os.path.join(T, "tag_calib_matrix.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID", "정답감성"] + tags + ["태그 붙인 라벨러 수(최대)"])
        for i in items:
            row = X[:, idx[i], :]
            cnt = np.nansum(row, axis=0)
            w.writerow([i, sent[i]] + [int(c) for c in cnt] + [int(cnt.max())])
    out("")
    out("문항 x 태그 표시 횟수 -> labeling/tags/tag_calib_matrix.csv")
    text = "\n".join(lines)
    with open(os.path.join(T, "tag_calib_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
