# -*- coding: utf-8 -*-
"""
정답 세트 합치기
================
1·2·3차 파일럿과 본라벨링의 라벨을 모아 문항별 최종 라벨 하나로 만든다.

입력 : labeling/goldset_master.csv
        1차 : labeling/labeler_1~6.csv + pilot_consensus_by_type.csv (불일치 문항의 회의 결과)
        2차 : labeling/pilot2/labeler_1~6_v1.csv + pilot2_assignment.csv + pilot2_consensus_by_type.csv
        3차 : labeling/pilot3/pilot3_final_labels.csv
        본라벨링 : labeling/main2/labeler_A_v1.2.csv, labeler_B_v1.2.csv + main2_assignment.csv
출력 : labeling/goldset_final.csv      최종 라벨이 확정된 문항
        labeling/goldset_pending.csv    아직 라벨이 정해지지 않은 문항 (A·B 불일치 등)
        labeling/goldset_build_report.txt

실행 : python build_goldset.py

규칙
  - 두 라벨러가 같은 라벨 -> 그 라벨 (결정방식 "라벨러 일치")
  - 두 라벨러가 다르면 회의 결과가 있을 때만 확정 (결정방식 "회의 합의")
  - 회의 결과가 없는 불일치, 한쪽이 빈칸인 문항은 확정하지 않고 pending 파일에 둔다.
  - 본라벨링 단독 배정 문항은 라벨러 한 명의 라벨 (결정방식 "단독 라벨")
  - LLM 라벨은 쓰지 않는다.
"""

import csv
import os
import re
from collections import Counter

csv.field_size_limit(10 ** 9)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
L = os.path.join(BASE_DIR, "labeling")
LABELS = {"긍정", "부정", "중립", "해당없음"}


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def norm(v):
    v = re.sub(r"\s+", "", v or "")
    return v if v in LABELS else ""


def sheet(path, col="감성"):
    """{문항ID: 라벨}. 감성 열이 비고 속성태그 열에 라벨이 있는 밀린 파일도 읽는다."""
    rows = read(path)
    if rows and not any((r.get("감성") or "").strip() for r in rows):
        col = "속성태그"
    return {r["문항ID"]: norm(r.get(col)) for r in rows}


def consensus(path):
    return {r["문항ID"]: norm(r["합의라벨"]) for r in read(path) if norm(r["합의라벨"])}


def decide(a, b, meeting):
    """두 라벨과 회의 결과로 (최종라벨, 결정방식) 반환. 확정 불가면 ('', 사유)."""
    if not a or not b:
        return "", "라벨 빈칸"
    if a == b:
        return a, "라벨러 일치"
    if meeting:
        return meeting, "회의 합의"
    return "", "불일치, 회의 결과 없음"


def main():
    master = {r["문항ID"]: r for r in read(os.path.join(L, "goldset_master.csv"))}
    out_rows, pending = [], []

    def add(i, label, how, la="", lb=""):
        m = master[i]
        row = {"문항ID": i, "세트": m["세트"], "단계": m["단계"], "이중라벨": m["이중라벨"],
               "기수": m["기수"], "가명": m["가명"], "댓글유형": m["댓글유형"],
               "최종라벨": label, "결정방식": how, "라벨1": la, "라벨2": lb}
        (out_rows if label else pending).append(row)

    # 1차 파일럿 300 (6명 중 2명씩)
    s1 = {n: sheet(os.path.join(L, f"labeler_{n}.csv")) for n in range(1, 7)}
    c1 = consensus(os.path.join(L, "pilot_consensus_by_type.csv"))
    for i, m in master.items():
        if m["단계"] != "파일럿":
            continue
        a, b = s1[int(m["라벨러1"])].get(i, ""), s1[int(m["라벨러2"])].get(i, "")
        lab, how = decide(a, b, c1.get(i, ""))
        add(i, lab, how if lab else how, a, b)

    # 2차 파일럿 100
    s2 = {n: sheet(os.path.join(L, "pilot2", f"labeler_{n}_v1.csv")) for n in range(1, 7)}
    c2 = consensus(os.path.join(L, "pilot2", "pilot2_consensus_by_type.csv"))
    p2 = {r["문항ID"]: r for r in read(os.path.join(L, "pilot2", "pilot2_assignment.csv"))}
    for i, r in p2.items():
        a, b = s2[int(r["라벨러1"])].get(i, ""), s2[int(r["라벨러2"])].get(i, "")
        lab, how = decide(a, b, c2.get(i, ""))
        add(i, lab, how, a, b)

    # 3차 파일럿 150 (최종라벨이 이미 회의 반영)
    for r in read(os.path.join(L, "pilot3", "pilot3_final_labels.csv")):
        lab = norm(r["최종라벨"])
        add(r["문항ID"], lab, r["결정방식"] if lab else "최종라벨 없음", r["라벨러A"], r["라벨러B"])

    # 본라벨링 2,450
    sa = sheet(os.path.join(L, "main2", "labeler_A_v1.2.csv"))
    sb = sheet(os.path.join(L, "main2", "labeler_B_v1.2.csv"))
    for r in read(os.path.join(L, "main2", "main2_assignment.csv")):
        i = r["문항ID"]
        if r["이중라벨"] == "1":
            lab, how = decide(sa.get(i, ""), sb.get(i, ""), "")
            add(i, lab, how, sa.get(i, ""), sb.get(i, ""))
        else:
            owner = sa if r["라벨러A"] == "1" else sb
            lab = owner.get(i, "")
            add(i, lab, "단독 라벨" if lab else "라벨 빈칸", lab, "")

    missing = set(master) - {r["문항ID"] for r in out_rows} - {r["문항ID"] for r in pending}
    cols = list(out_rows[0].keys())
    for name, rows in (("goldset_final.csv", out_rows), ("goldset_pending.csv", pending)):
        with open(os.path.join(L, name), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["문항ID"]))

    lines = [f"정답 세트 합치기: 확정 {len(out_rows)}개, 미확정 {len(pending)}개, 합계 {len(out_rows) + len(pending)} / 3,000"]
    if missing:
        lines.append(f"[주의] 어느 단계에도 없는 문항 {len(missing)}개: {sorted(missing)[:10]}")
    lines.append("확정 문항 단계 x 결정방식:")
    for k, v in sorted(Counter((r["단계"], r["결정방식"]) for r in out_rows).items()):
        lines.append(f"  {k[0]} / {k[1]}: {v}")
    lines.append("확정 라벨 분포: " + ", ".join(f"{k} {v}" for k, v in Counter(r["최종라벨"] for r in out_rows).most_common()))
    lines.append("미확정 사유:")
    for k, v in sorted(Counter((r["단계"], r["결정방식"]) for r in pending).items()):
        lines.append(f"  {k[0]} / {k[1]}: {v}")
    ids = ", ".join(r["문항ID"] for r in sorted(pending, key=lambda r: r["문항ID"]) if r["단계"] != "본라벨링")
    if ids:
        lines.append(f"파일럿 미확정 문항: {ids}")
    text = "\n".join(lines)
    with open(os.path.join(L, "goldset_build_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
