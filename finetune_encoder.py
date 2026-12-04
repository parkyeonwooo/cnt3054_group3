# -*- coding: utf-8 -*-
"""
한국어 인코더 미세조정 (비LLM 판정기)
=====================================
KcELECTRA를 정답 세트로 미세조정해 감성 4분류 판정기를 만든다.

입력 : labeling/judge/dev_items.jsonl, test_items.jsonl, labeling/goldset_final.csv
        models/KcELECTRA-base-v2022/   (Hugging Face beomi/KcELECTRA-base-v2022)
출력 : labeling/judge/pred_<이름>.csv   dev+test 전체 예측 (평가는 eval_judge.py --set test)
        labeling/judge/finetune_<이름>_log.txt

실행 : .venv/bin/python finetune_encoder.py                      기본: dev 998건으로 학습, test는 평가에만 사용
        .venv/bin/python finetune_encoder.py --name kc_v2 --epochs 8 --lr 3e-5

설계 (계획서 5장: test는 프롬프트·모델 확정 후 한 번만 사용)
  - 학습 데이터는 dev 세트의 확정 라벨 문항만 쓴다. dev의 20%는 검증용으로 떼어 에폭 선택에 쓴다.
  - test 문항은 학습과 에폭 선택에 일절 쓰지 않는다.
  - 입력은 "댓글 [SEP] 원댓글" 쌍 (답글이 아니면 댓글만).
  - 시드를 고정해 같은 결과가 나오게 한다.
"""

import argparse
import csv
import json
import os
import random

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
J = os.path.join(BASE_DIR, "labeling", "judge")
MODEL_DIR = os.path.join(BASE_DIR, "models", "KcELECTRA-base-v2022")
LABELS = ["긍정", "부정", "중립", "해당없음"]
SEED = 20261201


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def encode(tok, items, max_len):
    a = [it["comment"] for it in items]
    b = [it["parent"] if it["parent"] else None for it in items]
    if any(x is not None for x in b):
        # 쌍 입력은 배치 안에서 None을 허용하지 않으므로 빈 원댓글은 빈 문자열로 둔다
        return tok(a, [x or "" for x in b], truncation="longest_first", max_length=max_len, padding=True, return_tensors="pt")
    return tok(a, truncation=True, max_length=max_len, padding=True, return_tensors="pt")


def predict(model, tok, items, device, max_len, bs=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(items), bs):
            enc = encode(tok, items[i:i + bs], max_len).to(device)
            out.append(model(**enc).logits.argmax(-1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="kcelectra")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=192)
    args = ap.parse_args()

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    dev_items = read_jsonl(os.path.join(J, "dev_items.jsonl"))
    test_items = read_jsonl(os.path.join(J, "test_items.jsonl"))
    with open(os.path.join(BASE_DIR, "labeling", "goldset_final.csv"), encoding="utf-8-sig", newline="") as f:
        gold = {r["문항ID"]: r["최종라벨"] for r in csv.DictReader(f)}
    labelled = [it for it in dev_items if it["id"] in gold]
    y_all = [LABELS.index(gold[it["id"]]) for it in labelled]
    tr, va = train_test_split(range(len(labelled)), test_size=0.2, random_state=SEED, stratify=y_all)
    train = [labelled[i] for i in tr]; y_tr = [y_all[i] for i in tr]
    val = [labelled[i] for i in va]; y_va = [y_all[i] for i in va]

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, num_labels=len(LABELS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(train) + args.bs - 1) // args.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    log = [f"학습 {len(train)}건, 검증 {len(val)}건 (dev), 장치 {device}, lr {args.lr}, bs {args.bs}, epochs {args.epochs}"]
    best_f1, best_state = -1, None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train)))
        random.shuffle(order)
        total = 0.0
        for i in range(0, len(order), args.bs):
            idx = order[i:i + args.bs]
            enc = encode(tok, [train[j] for j in idx], args.max_len).to(device)
            labels = torch.tensor([y_tr[j] for j in idx]).to(device)
            loss = model(**enc, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total += loss.item() * len(idx)
        pv = predict(model, tok, val, device, args.max_len)
        f1 = f1_score(y_va, pv, average="macro")
        line = f"epoch {ep}: train loss {total / len(train):.4f}, 검증 macro-F1 {f1:.4f}"
        log.append(line); print(line, flush=True)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    log.append(f"선택한 검증 macro-F1 {best_f1:.4f}")

    items = dev_items + test_items
    pred = predict(model, tok, items, device, args.max_len)
    path = os.path.join(J, f"pred_{args.name}.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID", "LLM라벨"])
        for it, p in zip(items, pred):
            w.writerow([it["id"], LABELS[p]])
    with open(os.path.join(J, f"finetune_{args.name}_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print(f"예측 저장: {path}")


if __name__ == "__main__":
    main()
