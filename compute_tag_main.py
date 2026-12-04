# -*- coding: utf-8 -*-
"""
속성 태그 본 라벨링 점검과 일치도 (가이드라인 v1.1, 6명)
=====================================================
입력 : labeling/tags/returned_main/tag_main_1.csv ~ _6.csv   라벨러가 돌려준 본 라벨링 시트
        labeling/tags/sheets/tag_assignment.csv              배정표 (문항별 라벨러, 이중 여부, 정답 감성)
        labeling/tags/sheets/tag_main_N.csv                  배포한 원본 (댓글이 바뀌지 않았는지 확인)
출력 : labeling/tags/tag_main_report.txt                    리포트
        labeling/tags/tag_main_disagreements.csv             이중 문항 중 두 사람의 태그가 다른 문항

실행 : python3 compute_tag_main.py

계산
  - 형식: 배정 문항 누락·추가, 완료 칸 빈칸, 태그 3개 초과, 1이 아닌 값, 댓글 변경.
  - 이중 600개: 태그마다 이진 판단으로 두 라벨러의 Cohen's κ(15쌍을 합친 양방향 κ)와 부트스트랩 95% 구간(1,000회).
  - 기준(계획서): 태그별 κ 0.5 이상, 태그별 정답 30개 이상.
  - 정답 개수는 두 가지로 센다: 단독 문항 + 이중 문항 중 두 명 모두 붙인 것(엄격), 한 명이라도 붙인 것(느슨).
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
SEED = 20261208


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def kappa_pairs(a, b):
    """두 벡터 목록(같은 길이)을 합친 양방향 κ."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n == 0:
        return None
    n11 = ((a == 1) & (b == 1)).sum(); n00 = ((a == 0) & (b == 0)).sum(); nd = n - n11 - n00
    po = (n11 + n00) / n
    p = (2 * n11 + nd) / (2 * n)
    pe = p * p + (1 - p) * (1 - p)
    return None if pe >= 1 else (po - pe) / (1 - pe)


def main():
    lines = []
    out = lines.append
    asg = read(os.path.join(T, "sheets", "tag_assignment.csv"))
    ah = asg[0]
    assign = [dict(zip(ah, r)) for r in asg[1:] if r[1] == "태그본"]
    owners = {r["문항ID"]: ([r["라벨러1"], r["라벨러2"]] if r["유형"] == "이중" else [r["라벨러1"]]) for r in assign}
    sent = {r["문항ID"]: r["정답감성"] for r in assign}
    alias = {r["문항ID"]: r["가명"] for r in assign}

    tags = None
    lab = {}                     # (라벨러, 문항) -> 태그 벡터
    memo = {}
    issues = []
    for l in range(1, N_LAB + 1):
        rows = read(os.path.join(T, "returned_main", f"tag_main_{l}.csv"))
        orig = {r[0]: r for r in read(os.path.join(T, "sheets", f"tag_main_{l}.csv"))[1:]}
        h = rows[0]
        tags = tags or h[4:16]
        if h[4:16] != tags:
            issues.append(f"라벨러{l}: 태그 열 이름이 다름 {h[4:16]}")
        seen = Counter()
        n_changed = 0
        for r in rows[1:]:
            if not r or not r[0].strip():
                continue
            i = r[0].strip()
            seen[i] += 1
            if i not in orig:
                issues.append(f"라벨러{l}: 배정되지 않은 문항 {i}")
                continue
            if r[2] != orig[i][2]:
                n_changed += 1
            vals = [c.strip() for c in r[4:16]]
            bad = [f"{t}='{v}'" for t, v in zip(tags, vals) if v not in ("", "1")]
            if bad:
                issues.append(f"라벨러{l}: {i} 1이 아닌 값 {bad}")
            marked = [1 if v == "1" else 0 for v in vals]
            done = len(r) > 16 and r[16].strip() == "1"
            if not done and not any(marked):
                issues.append(f"라벨러{l}: {i} 완료 빈칸, 태그 없음 -> 미완료로 처리")
                continue
            if not done:
                issues.append(f"라벨러{l}: {i} 태그는 있으나 완료 빈칸 -> 완료로 처리")
            if sum(marked) > 3:
                issues.append(f"라벨러{l}: {i} 태그 {sum(marked)}개 (3개 초과)")
            lab[(str(l), i)] = marked
            if len(r) > 17 and r[17].strip():
                memo[(str(l), i)] = r[17].strip()
        missing = set(orig) - set(seen)
        if missing:
            issues.append(f"라벨러{l}: 시트에서 빠진 문항 {len(missing)}개 {sorted(missing)[:5]}")
        dup = [i for i, c in seen.items() if c > 1]
        if dup:
            issues.append(f"라벨러{l}: 중복 문항 {dup[:5]}")
        if n_changed:
            issues.append(f"라벨러{l}: 댓글 내용이 원본과 다른 행 {n_changed}개 (엑셀 저장 시 변형 가능, 라벨에는 영향 없음)")

    out("== 속성 태그 본 라벨링 점검 (가이드라인 v1.1) ==")
    done_by = Counter(l for (l, i) in lab)
    out("라벨러별 완료 문항: " + ", ".join(f"{l}번 {done_by[str(l)]}/{sum(1 for i, o in owners.items() if str(l) in o)}" for l in range(1, N_LAB + 1)))
    out(f"형식 점검: {len(issues)}건")
    for s in issues[:60]:
        out(f"  - {s}")
    if len(issues) > 60:
        out(f"  ... 외 {len(issues) - 60}건")

    # 이중 문항 일치도
    doubles = [i for i, o in owners.items() if len(o) == 2]
    pairs = [(i, o[0], o[1]) for i in doubles for o in [owners[i]] if (o[0], i) in lab and (o[1], i) in lab]
    out("")
    out(f"[이중 라벨링 일치도] 두 명 모두 완료한 문항 {len(pairs)} / {len(doubles)}")
    A = np.array([lab[(a, i)] for i, a, b in pairs]); B = np.array([lab[(b, i)] for i, a, b in pairs])
    rng = np.random.default_rng(SEED)
    out(f"  {'태그':<22}{'A·B 표시':>10}{'둘 다':>6}{'κ':>8}{'95% 구간':>16}  판정")
    kres = {}
    for t, name in enumerate(tags):
        k = kappa_pairs(A[:, t], B[:, t])
        bs = []
        for _ in range(1000):
            s = rng.integers(0, len(pairs), len(pairs))
            v = kappa_pairs(A[s, t], B[s, t])
            if v is not None:
                bs.append(v)
        lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
        kres[name] = k
        verdict = "통과" if k is not None and k >= 0.5 else ("경계" if hi >= 0.5 else "미달")
        out(f"  {name:<22}{int(A[:, t].sum() + B[:, t].sum()):>10}{int((A[:, t] & B[:, t]).sum()):>6}"
            f"{(k if k is not None else float('nan')):>8.3f}{lo:>8.2f}~{hi:<6.2f}  {verdict}")
    anyA, anyB = A.max(1), B.max(1)
    out(f"  태그를 하나라도 붙였는가: κ {kappa_pairs(anyA, anyB):.3f}  (A {anyA.mean():.0%}, B {anyB.mean():.0%})")
    same = (A == B).all(1).mean()
    out(f"  두 사람의 태그 조합이 완전히 같은 문항: {same:.1%}")

    # 쌍별
    out("")
    out("[라벨러 쌍별] 이중 문항에서 '태그를 하나라도 붙였는가' κ와 태그 판단 전체 일치율")
    for a, b in itertools.combinations([str(x) for x in range(1, N_LAB + 1)], 2):
        sel = [(i, x, y) for i, x, y in pairs if {x, y} == {a, b}]
        if not sel:
            continue
        aa = np.array([lab[(a, i)] for i, _, _ in sel]); bb = np.array([lab[(b, i)] for i, _, _ in sel])
        k = kappa_pairs(aa.max(1), bb.max(1))
        out(f"  {a}-{b}: 문항 {len(sel)}, κ {k if k is not None else float('nan'):.2f}, 일치율 {(aa == bb).mean():.3f}")

    # 라벨러별 패턴
    out("")
    out("[라벨러별] 문항당 태그 수, 태그 하나 이상 붙인 비율, 많이 쓴 태그")
    for l in range(1, N_LAB + 1):
        v = np.array([lab[k] for k in lab if k[0] == str(l)])
        top = Counter({tags[t]: int(v[:, t].sum()) for t in range(len(tags))}).most_common(3)
        out(f"  {l}번: {v.sum(1).mean():.2f}개, {(v.sum(1) > 0).mean():.0%}, " + ", ".join(f"{a} {b}" for a, b in top))

    # 정답 개수 (태그별)
    out("")
    out("[태그별 정답 개수] 1,491개 기준. 엄격 = 이중 문항은 두 명 모두 붙인 경우만, 느슨 = 한 명이라도 (기준 30개)")
    for t, name in enumerate(tags):
        strict = loose = 0
        for i, o in owners.items():
            vs = [lab[(x, i)][t] for x in o if (x, i) in lab]
            if not vs:
                continue
            if len(o) == 1:
                strict += vs[0]; loose += vs[0]
            else:
                strict += int(all(vs) and len(vs) == 2); loose += int(any(vs))
        flag = "" if strict >= 30 else "  (엄격 기준 30개 미만)"
        out(f"  {name:<22} 엄격 {strict:>4}  느슨 {loose:>4}{flag}")

    # 불일치 파일
    with open(os.path.join(T, "tag_main_disagreements.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID", "정답감성", "라벨러A", "태그A", "메모A", "라벨러B", "태그B", "메모B"])
        n = 0
        for i, a, b in pairs:
            if lab[(a, i)] != lab[(b, i)]:
                ta = ", ".join(t for t, v in zip(tags, lab[(a, i)]) if v); tb = ", ".join(t for t, v in zip(tags, lab[(b, i)]) if v)
                w.writerow([i, sent[i], a, ta, memo.get((a, i), ""), b, tb, memo.get((b, i), "")])
                n += 1
    out("")
    out(f"이중 문항 중 태그가 다른 문항 {n}개 -> labeling/tags/tag_main_disagreements.csv")
    text = "\n".join(lines)
    with open(os.path.join(T, "tag_main_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
