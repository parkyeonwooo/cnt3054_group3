# -*- coding: utf-8 -*-
"""
파일럿 라벨링 일치도(Cohen's κ) 계산 스크립트
===========================================

입력 : labeling/goldset_master.csv     (sample_goldset.py가 만든 문항 정보와 라벨러 배정)
        labeling/labeler_1.csv ~ _6.csv  (라벨러들이 `감성` 열을 채워서 돌려준 파일)
출력 : 콘솔과 labeling/pilot_report.txt           일치도 리포트
        labeling/pilot_disagreements.csv          불일치 문항 (합의 회의용, 가명·기수 정보 없음)

실행 : python compute_kappa.py                       1차 파일럿 300개 기준 (기본)
        python compute_kappa.py --stage 파일럿2        2차 파일럿 100개 (labeling/pilot2/ 의 labeler_N_v1.csv 와 배정표를 읽음)
        python compute_kappa.py --stage 파일럿3        3차 파일럿 150개, 2인 (labeling/pilot3/ 의 labeler_A_v1.1.csv, labeler_B_v1.1.csv)
        python compute_kappa.py --stage 본라벨링       본라벨링 2인 (labeling/main2/ 의 labeler_A_v1.2.csv, labeler_B_v1.2.csv). 이중 300개로 κ 계산
        python compute_kappa.py --stage 이중전체       이중 라벨링 600개 전체 (파일럿 + test 일부)
        python compute_kappa.py --labels-dir 폴더      라벨러 파일이 다른 폴더에 있을 때

파이썬 기본 라이브러리만 사용합니다.

계산 방식
  - 문항마다 서로 다른 두 라벨러(라벨러1, 라벨러2)가 라벨링했으므로, 모든 쌍을 합쳐서
    하나의 Cohen's κ를 구한다 (계획서 6장). 라벨러1/2의 역할은 배정 순서일 뿐 의미가 없다.
  - 신뢰구간은 문항을 복원추출하는 부트스트랩(2,000회)으로 구한다.
  - 두 라벨러 중 한 명이라도 빈칸이거나 네 라벨이 아닌 값을 넣은 문항은 계산에서 빼고 개수를 보고한다.
"""

import argparse
import csv
import os
import random
import re
from collections import Counter, defaultdict

csv.field_size_limit(10 ** 9)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LABELS = ["긍정", "부정", "중립", "해당없음"]
KAPPA_TARGET = 0.7
BOOTSTRAP_ROUNDS = 2000
SEED = 20261108
SHIFT_NOTES = []
MIN_PAIR_ITEMS = 10          # 라벨러 쌍별 κ는 문항이 이보다 적으면 표시하지 않음


# ---------------------------------------------------------------------------
# 계산
# ---------------------------------------------------------------------------
def cohen_kappa(pairs):
    """pairs = [(라벨A, 라벨B), ...]. 반환: (κ, 일치율). κ를 정의할 수 없으면 None."""
    n = len(pairs)
    if n == 0:
        return None, None
    po = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in LABELS)
    if pe >= 1:
        return None, po
    return (po - pe) / (1 - pe), po


def bootstrap_ci(pairs, rounds=BOOTSTRAP_ROUNDS, seed=SEED):
    rng = random.Random(seed)
    n, vals = len(pairs), []
    for _ in range(rounds):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        k, _ = cohen_kappa(sample)
        if k is not None:
            vals.append(k)
    if len(vals) < rounds * 0.9:
        return None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def normalize_label(value):
    """'해당 없음' 같은 띄어쓰기 차이를 허용. 빈칸은 ''로, 허용 라벨이 아니면 None."""
    v = re.sub(r"\s+", "", value or "")
    if v == "":
        return ""
    return v if v in LABELS else None


# ---------------------------------------------------------------------------
# 입력
# ---------------------------------------------------------------------------
def read_csv(path):
    """UTF-8(BOM 포함)을 먼저 시도하고, 실패하면 한국어 엑셀의 기본 CSV 인코딩(cp949)으로 읽는다."""
    for enc in ("utf-8-sig", "cp949"):
        try:
            with open(path, encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"{path}: 인코딩을 읽을 수 없습니다. 'CSV UTF-8'로 다시 저장해 주세요.")


def load_labels(labels_dir, n_labelers, suffix="", names=None):
    """라벨러 번호 -> {문항ID: 행}. 파일이 없으면 빈 dict. 파일명은 labeler_N{suffix}.csv
    (names={1: "A", 2: "B"}를 주면 N 대신 그 이름을 쓴다)"""
    data, missing = {}, []
    for l in range(1, n_labelers + 1):
        tag = names[l] if names else l
        path = os.path.join(labels_dir, f"labeler_{tag}{suffix}.csv")
        if not os.path.exists(path):
            data[l] = {}
            missing.append(path)
            continue
        rows = read_csv(path)
        # 감성 열이 전부 비고 속성태그 열에 라벨이 들어온 경우(열이 한 칸 밀린 파일)는 속성태그 열을 감성으로 읽는다.
        if rows and not any((r.get("감성") or "").strip() for r in rows) and \
                sum(normalize_label(r.get("속성태그")) in LABELS for r in rows) > len(rows) * 0.9:
            for r in rows:
                r["감성"], r["속성태그"] = r.get("속성태그", ""), ""
            SHIFT_NOTES.append(f"{os.path.basename(path)}: 감성 열이 비어 있고 속성태그 열에 라벨이 있어 속성태그 열을 감성으로 읽음")
        data[l] = {r["문항ID"]: r for r in rows}
    return data, missing


def select_items(master, stage):
    double = [r for r in master if r["이중라벨"] == "1"]
    if stage == "파일럿":
        return [r for r in double if r["단계"] == "파일럿"]
    if stage == "test이중":
        return [r for r in double if r["세트"] == "test"]
    return double


# ---------------------------------------------------------------------------
# 리포트
# ---------------------------------------------------------------------------
def fmt(x, digits=3):
    return "-" if x is None else f"{x:.{digits}f}"


def main():
    ap = argparse.ArgumentParser(description="파일럿 라벨링 일치도 계산")
    ap.add_argument("--labels-dir", default=os.path.join(BASE_DIR, "labeling"))
    ap.add_argument("--master", default=None, help="기본값: <labels-dir>/goldset_master.csv")
    ap.add_argument("--out-dir", default=None, help="기본값: labels-dir")
    ap.add_argument("--stage", choices=["파일럿", "파일럿2", "파일럿3", "본라벨링", "test이중", "이중전체"], default="파일럿")
    args = ap.parse_args()

    master_path = args.master or os.path.join(args.labels_dir, "goldset_master.csv")
    master = read_csv(master_path)
    n_labelers = max(int(r["라벨러1"]) for r in master)
    if args.stage == "파일럿2":
        # 2차 파일럿: 시트와 배정표는 labeling/pilot2/ 에 있고, 결과 파일도 거기에 저장 (1차 결과를 덮어쓰지 않음)
        sheet_dir = os.path.join(args.labels_dir, "pilot2")
        out_dir = args.out_dir or sheet_dir
        prefix = "pilot2"
        by_id = {r["문항ID"]: r for r in master}
        assign_path = os.path.join(sheet_dir, "pilot2_assignment.csv")
        if not os.path.exists(assign_path):
            raise SystemExit(f"{assign_path} 가 없습니다. 먼저 python build_pilot2.py 를 실행하세요.")
        items = []
        for a in read_csv(assign_path):
            it = dict(by_id[a["문항ID"]])
            it["라벨러1"], it["라벨러2"] = a["라벨러1"], a["라벨러2"]
            items.append(it)
    elif args.stage == "파일럿3":
        # 3차 파일럿: 팀원 2명(A, B)이 같은 150문항을 모두 라벨링. 리포트의 라벨러1 = A, 라벨러2 = B
        sheet_dir = os.path.join(args.labels_dir, "pilot3")
        out_dir = args.out_dir or sheet_dir
        prefix = "pilot3"
        n_labelers = 2
        by_id = {r["문항ID"]: r for r in master}
        items_path = os.path.join(sheet_dir, "pilot3_items.csv")
        if not os.path.exists(items_path):
            raise SystemExit(f"{items_path} 가 없습니다. 먼저 python build_pilot3.py 를 실행하세요.")
        items = []
        for a in read_csv(items_path):
            it = dict(by_id[a["문항ID"]])
            it["라벨러1"], it["라벨러2"] = "1", "2"
            items.append(it)
    elif args.stage == "본라벨링":
        # 본라벨링 2인: 이중 라벨링 300개(A와 B가 모두 라벨링)로 κ를 계산. 리포트의 라벨러1 = A, 라벨러2 = B
        sheet_dir = os.path.join(args.labels_dir, "main2")
        out_dir = args.out_dir or sheet_dir
        prefix = "main2"
        n_labelers = 2
        by_id = {r["문항ID"]: r for r in master}
        assign_path = os.path.join(sheet_dir, "main2_assignment.csv")
        if not os.path.exists(assign_path):
            raise SystemExit(f"{assign_path} 가 없습니다. 먼저 python build_main2.py 를 실행하세요.")
        assignment = read_csv(assign_path)
        items = []
        for a in assignment:
            if a["이중라벨"] == "1":
                it = dict(by_id[a["문항ID"]])
                it["라벨러1"], it["라벨러2"] = "1", "2"
                items.append(it)
    else:
        sheet_dir = args.labels_dir
        out_dir = args.out_dir or args.labels_dir
        prefix = "pilot"
        items = select_items(master, args.stage)
    if args.stage in ("파일럿3", "본라벨링"):
        suffix = "_v1.1" if args.stage == "파일럿3" else "_v1.2"
        labels, missing_files = load_labels(sheet_dir, 2, suffix, {1: "A", 2: "B"})
    else:
        labels, missing_files = load_labels(sheet_dir, n_labelers, "_v1" if args.stage == "파일럿2" else "")

    lines = []
    out = lines.append
    out(f"== 일치도 리포트: {args.stage} ({len(items)}개 문항) ==")
    for p in missing_files:
        out(f"[주의] 파일 없음: {p}")
    for note in SHIFT_NOTES:
        out(f"[주의] {note}")
    if args.stage == "본라벨링":
        # 이중 300개 외에 단독 배정 문항까지 전체 진행 상황 점검
        for l, col, name in ((1, "라벨러A", "A"), (2, "라벨러B", "B")):
            assigned = {a["문항ID"] for a in assignment if a[col] == "1"}
            got = labels.get(l, {})
            done = sum(1 for i in assigned if normalize_label((got.get(i) or {}).get("감성")))
            extra = set(got) - assigned
            out(f"[전체 진행] 라벨러{name}: 배정 {len(assigned)}개 중 라벨 입력 {done}개, 배정에 없는 문항 {len(extra)}개")

    # 문항별로 두 라벨러의 라벨 모으기
    pairs, rows_ok = [], []
    stats = Counter()
    fill = defaultdict(lambda: [0, 0])                 # 라벨러 -> [입력한 수, 배정된 수]
    for it in items:
        got = []
        for key in ("라벨러1", "라벨러2"):
            l = int(it[key])
            row = labels.get(l, {}).get(it["문항ID"])
            fill[l][1] += 1
            raw = row["감성"] if row else ""
            lab = normalize_label(raw)
            if lab == "":
                stats["빈칸"] += 1
                got.append(None)
            elif lab is None:
                stats["허용되지 않는 값"] += 1
                got.append(None)
            else:
                fill[l][0] += 1
                got.append((l, lab, (row.get("메모") or "").strip()))
        if got[0] and got[1]:
            pairs.append((got[0][1], got[1][1]))
            rows_ok.append((it, got[0], got[1]))
        else:
            stats["계산 제외 문항"] += 1

    out("")
    out("[라벨링 진행] 라벨러별 입력 / 배정")
    for l in sorted(fill):
        done, total = fill[l]
        out(f"  라벨러{l}: {done} / {total}")
    if stats["허용되지 않는 값"]:
        out(f"[주의] 허용되지 않는 값을 넣은 칸 {stats['허용되지 않는 값']}개 (허용: {', '.join(LABELS)})")

    if not pairs:
        out("\n두 라벨러가 모두 라벨을 입력한 문항이 아직 없습니다.")
        print("\n".join(lines))
        return

    out(f"\n계산에 쓴 문항: {len(pairs)}개 (제외 {stats['계산 제외 문항']}개)")

    # 전체 κ
    kappa, agree = cohen_kappa(pairs)
    ci = bootstrap_ci(pairs)
    out("")
    out("[전체 일치도]")
    out(f"  Cohen's κ = {fmt(kappa)}   (95% 신뢰구간 {fmt(ci[0]) if ci else '-'} ~ {fmt(ci[1]) if ci else '-'})")
    out(f"  단순 일치율 = {fmt(agree)}")
    if kappa is None:
        out("  판정: κ를 계산할 수 없습니다 (한쪽 라벨러가 모든 문항에 같은 라벨을 달았을 수 있음).")
    elif kappa >= KAPPA_TARGET:
        out(f"  판정: 목표 κ {KAPPA_TARGET} 이상 -> 가이드라인 v1 확정 가능")
    else:
        out(f"  판정: 목표 κ {KAPPA_TARGET} 미달 -> 불일치 문항으로 규칙을 보강하고 새 문항으로 재측정")

    # 혼동행렬
    cnt = Counter(pairs)
    out("")
    out("[혼동행렬] 행 = 라벨러1, 열 = 라벨러2 (역할은 배정 순서일 뿐)")
    out("  " + "".join(f"{l:>8}" for l in [""] + LABELS))
    for a in LABELS:
        out("  " + f"{a:>8}" + "".join(f"{cnt[(a, b)]:>8}" for b in LABELS))

    # 가장 많이 갈리는 라벨 쌍
    fold = Counter()
    for a, b in pairs:
        if a != b:
            fold[tuple(sorted((a, b)))] += 1
    out("")
    out("[가장 많이 갈린 라벨 쌍]")
    if fold:
        for (a, b), c in fold.most_common():
            out(f"  {a} <-> {b}: {c}건 ({c / len(pairs):.1%})")
    else:
        out("  없음")

    # 라벨별 일치도 (Dice)
    out("")
    out("[라벨별 일치도] 두 라벨러가 같은 라벨을 고른 비율 = 2 x 일치 / (A의 수 + B의 수)")
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    for l in LABELS:
        tot = ca[l] + cb[l]
        both = cnt[(l, l)]
        out(f"  {l}: {fmt(2 * both / tot if tot else None)}   (라벨러1 {ca[l]}개, 라벨러2 {cb[l]}개, 일치 {both}개)")

    # 라벨러별 분포
    out("")
    out("[라벨러별 라벨 분포] 해당 단계에서 입력한 라벨 기준")
    dist = defaultdict(Counter)
    for it, g1, g2 in rows_ok:
        dist[g1[0]][g1[1]] += 1
        dist[g2[0]][g2[1]] += 1
    out("  " + f"{'':>8}" + "".join(f"{l:>8}" for l in LABELS) + f"{'합계':>8}")
    for l in sorted(dist):
        tot = sum(dist[l].values())
        out("  " + f"{'라벨러' + str(l):>8}" + "".join(f"{dist[l][x] / tot:>8.0%}" for x in LABELS) + f"{tot:>8}")

    # 라벨러 쌍별 κ
    by_pair = defaultdict(list)
    for it, g1, g2 in rows_ok:
        by_pair[tuple(sorted((g1[0], g2[0])))].append((g1[1], g2[1]))
    out("")
    out(f"[라벨러 쌍별 κ] 문항이 {MIN_PAIR_ITEMS}개 이상인 쌍만 표시 (문항 수가 적어 값이 크게 흔들림)")
    shown = 0
    for pr in sorted(by_pair):
        if len(by_pair[pr]) >= MIN_PAIR_ITEMS:
            k, ag = cohen_kappa(by_pair[pr])
            out(f"  라벨러{pr[0]}-{pr[1]}: κ {fmt(k)}, 일치율 {fmt(ag)}, 문항 {len(by_pair[pr])}개")
            shown += 1
    if not shown:
        out("  표시할 쌍이 없습니다.")

    # 불일치 문항 파일
    dis = [(it, g1, g2) for it, g1, g2 in rows_ok if g1[1] != g2[1]]
    os.makedirs(out_dir, exist_ok=True)
    dis_path = os.path.join(out_dir, f"{prefix}_disagreements.csv")
    with open(dis_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID", "라벨러A", "라벨A", "메모A", "라벨러B", "라벨B", "메모B",
                    "댓글", "원댓글(답글인 경우)", "합의라벨", "합의이유"])
        for it, g1, g2 in sorted(dis, key=lambda x: x[0]["문항ID"]):
            w.writerow([it["문항ID"], g1[0], g1[1], g1[2], g2[0], g2[1], g2[2],
                        it["텍스트_마스킹"], it["원댓글_마스킹"], "", ""])
    out("")
    out(f"[불일치 문항] {len(dis)}개 -> {dis_path}")
    out("  합의 회의에서 '합의라벨'과 '합의이유' 열을 채우면 사례 로그가 됩니다.")
    memos = sum(1 for _, g1, g2 in rows_ok if g1[2] or g2[2])
    out(f"  메모가 달린 문항: {memos}개 (애매했던 유형을 찾는 단서)")

    report_path = os.path.join(out_dir, f"{prefix}_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n리포트 저장: {report_path}")


if __name__ == "__main__":
    main()
