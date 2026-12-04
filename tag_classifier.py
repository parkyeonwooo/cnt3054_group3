# -*- coding: utf-8 -*-
"""
속성 태그 다중 라벨 판정기 (태그 6개, KcELECTRA, 5겹 교차검증)
=============================================================
입력 : labeling/tags/returned_main/tag_main_1~6.csv   사람 태그 (가이드라인 v1.1, test 세트 1,491개)
        labeling/tags/sheets/tag_assignment.csv         이중 여부
        labeling/goldset_master.csv                     마스킹된 댓글·원댓글
        labeling/judge/corpus_items.jsonl, corpus_labels.csv   전체 분석 대상 댓글과 감성 라벨
출력 : labeling/tags/tag_gold_v11.csv        태그 정답 (엄격: 이중 문항은 두 명 모두 붙인 경우만 1)
        labeling/tags/judge/oof_probs.csv     교차검증 예측 확률(각 문항은 그 문항을 학습하지 않은 모델이 예측)
        labeling/tags/judge/tag_eval.txt      태그별 정밀도·재현율·F1·κ (합격: F1 0.6 이상)
        labeling/tags/judge/corpus_tags.csv   감성이 해당없음이 아닌 전체 댓글의 태그 확률과 판정 (5개 모델 평균)

실행 : .venv/bin/python tag_classifier.py

설계
  - 태그 6개: 귀여움·유머, 가식·계산적, 배려·순수, 당당·적극, 무례·이기적, 감정적·예민 (팀 결정 2026-12-03)
  - 정답은 엄격 기준. 태그가 드물어(2~6%) 양성 가중치(pos_weight = sqrt(음성/양성), 1~10)를 쓴다.
  - 5겹: 각 겹에서 학습 데이터의 15%를 검증으로 떼어 에폭과 태그별 임계값(0.1~0.9)을 고르고, 시험 겹에 적용한다.
    교차검증 예측(OOF)으로 성능을 보고하므로 평가 문항은 학습에 쓰이지 않는다.
  - 전체 댓글은 5개 겹 모델의 확률 평균에 겹별 임계값의 평균을 적용한다.
"""

import csv
import json
import os
import random

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

csv.field_size_limit(10 ** 9)
BASE = os.path.dirname(os.path.abspath(__file__))
L = os.path.join(BASE, "labeling")
T = os.path.join(L, "tags")
OUT = os.path.join(T, "judge")
MODEL_DIR = os.path.join(BASE, "models", "KcELECTRA-base-v2022")
TAGS = ["귀여움·유머", "가식·계산적", "배려·순수", "당당·적극", "무례·이기적", "감정적·예민(참고)"]
NAMES = ["귀여움·유머", "가식·계산적", "배려·순수", "당당·적극", "무례·이기적", "감정적·예민"]
SEED = 20261209
EPOCHS, LR, BS, MAXLEN = 8, 3e-5, 16, 192
THRESHOLDS = np.round(np.arange(0.1, 0.91, 0.05), 2)


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def build_gold():
    asg = read(os.path.join(T, "sheets", "tag_assignment.csv"))
    h = asg[0]
    assign = {r[0]: dict(zip(h, r)) for r in asg[1:] if r[1] == "태그본"}
    lab = {}
    for l in range(1, 7):
        rows = read(os.path.join(T, "returned_main", f"tag_main_{l}.csv"))
        hh = rows[0]
        col = [hh.index(t) for t in TAGS]
        for r in rows[1:]:
            if r and r[0].strip():
                lab[(str(l), r[0].strip())] = [1 if r[c].strip() == "1" else 0 for c in col]
    gold = {}
    for i, a in assign.items():
        owners = [a["라벨러1"]] + ([a["라벨러2"]] if a["유형"] == "이중" else [])
        vs = [lab[(o, i)] for o in owners if (o, i) in lab]
        gold[i] = [int(all(v[t] for v in vs)) for t in range(len(TAGS))]
    master = {r["문항ID"]: r for r in csv.DictReader(open(os.path.join(L, "goldset_master.csv"), encoding="utf-8-sig"))}
    ids = sorted(gold)
    with open(os.path.join(T, "tag_gold_v11.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID", "유형", "가명", "기수"] + NAMES)
        for i in ids:
            w.writerow([i, assign[i]["유형"], assign[i]["가명"], assign[i]["기수"]] + gold[i])
    items = [{"id": i, "comment": master[i]["텍스트_마스킹"], "parent": master[i]["원댓글_마스킹"]} for i in ids]
    Y = np.array([gold[i] for i in ids], dtype=np.float32)
    return items, Y


def encode(tok, items):
    return tok([it["comment"] for it in items], [it["parent"] or "" for it in items],
               truncation="longest_first", max_length=MAXLEN, padding=True, return_tensors="pt")


def predict(model, tok, items, device, bs=64):
    model.eval()
    order = sorted(range(len(items)), key=lambda k: len(items[k]["comment"]) + len(items[k]["parent"] or ""))
    out = np.zeros((len(items), len(TAGS)), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            enc = encode(tok, [items[k] for k in idx]).to(device)
            out[idx] = torch.sigmoid(model(**enc).logits).cpu().numpy()
    return out


def f1(y, p):
    tp = (y * p).sum(); fp = ((1 - y) * p).sum(); fn = (y * (1 - p)).sum()
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return (2 * pr * rc / (pr + rc) if pr + rc else 0.0), pr, rc


def kappa(y, p):
    n = len(y); po = (y == p).mean(); py, pp = y.mean(), p.mean()
    pe = py * pp + (1 - py) * (1 - pp)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def best_thresholds(Yv, Pv):
    th, f1s = [], []
    for t in range(Yv.shape[1]):
        scores = [f1(Yv[:, t], (Pv[:, t] >= c).astype(float))[0] for c in THRESHOLDS]
        k = int(np.argmax(scores)); th.append(THRESHOLDS[k]); f1s.append(scores[k])
    return np.array(th), float(np.mean(f1s))


def train_fold(items, Y, tr, va, device, tok, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, num_labels=len(TAGS), problem_type="multi_label_classification").to(device)
    pos = Y[tr].sum(0); neg = len(tr) - pos
    pw = torch.tensor(np.clip(np.sqrt(neg / np.maximum(pos, 1)), 1, 10), dtype=torch.float32).to(device)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(tr) + BS - 1) // BS)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    best = (-1, None, None)
    for ep in range(EPOCHS):
        model.train()
        order = list(tr); random.shuffle(order)
        for s in range(0, len(order), BS):
            idx = order[s:s + BS]
            enc = encode(tok, [items[k] for k in idx]).to(device)
            loss = lossf(model(**enc).logits, torch.tensor(Y[idx]).to(device))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
        th, mf = best_thresholds(Y[va], predict(model, tok, [items[k] for k in va], device))
        print(f"    epoch {ep + 1}: 검증 평균 F1 {mf:.3f}", flush=True)
        if mf > best[0]:
            best = (mf, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, th)
    model.load_state_dict(best[1])
    return model, best[2], best[0]


def main():
    os.makedirs(OUT, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    items, Y = build_gold()
    print(f"정답 {len(items)}개, 태그별 양성: " + ", ".join(f"{n} {int(c)}" for n, c in zip(NAMES, Y.sum(0))), flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)

    corpus = [json.loads(l) for l in open(os.path.join(L, "judge", "corpus_items.jsonl"), encoding="utf-8")]
    sent = list(csv.DictReader(open(os.path.join(L, "judge", "corpus_labels.csv"), encoding="utf-8-sig")))
    keep = [k for k, r in enumerate(sent) if r["라벨"] != "해당없음"]
    corpus_k = [corpus[k] for k in keep]
    print(f"전체 댓글 중 감성이 해당없음이 아닌 {len(corpus_k)}개에 태그를 붙인다", flush=True)

    strat = [int(np.argmax(y)) + 1 if y.sum() else 0 for y in Y]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros_like(Y); oof_bin = np.zeros_like(Y)
    corpus_p = np.zeros((len(corpus_k), len(TAGS)), dtype=np.float32); ths = []
    for f, (trv, te) in enumerate(skf.split(np.zeros(len(Y)), strat)):
        tr, va = train_test_split(trv, test_size=0.15, random_state=SEED + f, stratify=[strat[k] for k in trv])
        print(f"[겹 {f + 1}/5] 학습 {len(tr)}, 검증 {len(va)}, 시험 {len(te)}", flush=True)
        model, th, vf = train_fold(items, Y, list(tr), list(va), device, tok, SEED + f)
        p = predict(model, tok, [items[k] for k in te], device)
        oof[te] = p; oof_bin[te] = (p >= th).astype(np.float32); ths.append(th)
        corpus_p += predict(model, tok, corpus_k, device) / 5
        print(f"  임계값 {dict(zip(NAMES, th))}", flush=True)
        del model
        if device == "mps":
            torch.mps.empty_cache()
    th_mean = np.mean(ths, axis=0)

    lines = ["== 속성 태그 판정기 평가 (5겹 교차검증 예측, 엄격 정답) ==",
             f"정답 {len(items)}개. 합격 기준: 태그별 F1 0.6 이상", "",
             f"  {'태그':<14}{'정답 수':>7}{'정밀도':>8}{'재현율':>8}{'F1':>8}{'κ':>8}  판정"]
    for t, n in enumerate(NAMES):
        F, P, R = f1(Y[:, t], oof_bin[:, t]); K = kappa(Y[:, t], oof_bin[:, t])
        lines.append(f"  {n:<14}{int(Y[:, t].sum()):>7}{P:>8.3f}{R:>8.3f}{F:>8.3f}{K:>8.3f}  {'통과' if F >= 0.6 else '미달'}")
    lines.append("")
    lines.append("전체 댓글에 적용한 임계값(겹 평균): " + ", ".join(f"{n} {v:.2f}" for n, v in zip(NAMES, th_mean)))
    lines.append("전체 댓글 태그 비율: " + ", ".join(f"{n} {(corpus_p[:, t] >= th_mean[t]).mean():.1%}" for t, n in enumerate(NAMES)))
    lines.append("정답 세트 태그 비율: " + ", ".join(f"{n} {Y[:, t].mean():.1%}" for t, n in enumerate(NAMES)))
    text = "\n".join(lines)
    open(os.path.join(OUT, "tag_eval.txt"), "w", encoding="utf-8").write(text + "\n")
    print(text, flush=True)

    with open(os.path.join(OUT, "oof_probs.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID"] + [f"정답_{n}" for n in NAMES] + [f"확률_{n}" for n in NAMES])
        for it, y, p in zip(items, Y, oof):
            w.writerow([it["id"]] + [int(v) for v in y] + [f"{v:.4f}" for v in p])
    with open(os.path.join(OUT, "corpus_tags.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항키", "기수", "가명", "감성"] + NAMES + [f"확률_{n}" for n in NAMES])
        for k, it, p in zip(keep, corpus_k, corpus_p):
            w.writerow([it["id"], it["season"], it["alias"], sent[k]["라벨"]] + [int(p[t] >= th_mean[t]) for t in range(len(TAGS))]
                       + [f"{v:.4f}" for v in p])
    print("저장 완료", flush=True)


if __name__ == "__main__":
    main()
