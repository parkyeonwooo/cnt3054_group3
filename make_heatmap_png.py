# -*- coding: utf-8 -*-
"""
가명 x 기수 순감성(NSS) 히트맵 이미지 만들기
입력 : analysis/h1/heatmap_data.json  (h1_cells.csv에서 만든 셀별 NSS 원값·보정값·댓글 수)
출력 : analysis/h1/nss_heatmap_raw.png, nss_heatmap_corrected.png  (+ 같은 이름의 .svg)
실행 : python3 make_heatmap_png.py   (SVG를 만들고 macOS qlmanage로 PNG 변환)
"""
import json, os, subprocess, shutil
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "analysis", "h1")
d = json.load(open(os.path.join(OUT, "heatmap_data.json"), encoding="utf-8"))
cells, seasons = d["cells"], d["seasons"]
gender = {"영수": "남", "영호": "남", "영식": "남", "영철": "남", "광수": "남", "상철": "남", "영숙": "여", "정숙": "여", "순자": "여", "영자": "여", "옥순": "여", "현숙": "여"}
def mean(a, m):
    v = [cells[f"{a}|{s}"][m] for s in seasons if f"{a}|{s}" in cells]
    return sum(v) / len(v)
rows = sorted(gender, key=lambda a: mean(a, 1))      # 보정 평균이 낮은 가명이 위
def color(v):
    t = max(-1, min(1, v / 0.8)); mid = (240, 239, 236); e = (42, 120, 214) if t >= 0 else (227, 73, 72); k = abs(t)
    c = [round(mid[i] + (e[i] - mid[i]) * k) for i in range(3)]
    return "rgb(%d,%d,%d)" % tuple(c), ("#ffffff" if k > 0.55 else "#0b0b0b")
def fmt(v): return ("+" if v > 0 else "") + "%.2f" % v
def make(mode, title, name):
    W, H = 1180, 1180; CROP_H = 760; x0, y0, cw, ch = 130, 140, 86, 44
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Apple SD Gothic Neo, Helvetica, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>', f'<g transform="translate(0,{(H - CROP_H) // 2})">',
         f'<text x="40" y="52" font-size="28" font-weight="600" fill="#0b0b0b">{title}</text>',
         '<text x="40" y="84" font-size="16" fill="#52514e">가명 × 기수 셀의 순감성 점수(NSS) = (긍정 − 부정) / (긍정 + 부정 + 중립). 해당없음 제외 댓글 30개 미만 셀은 제외(-).</text>']
    for j, se in enumerate(seasons):
        s.append(f'<text x="{x0 + j * cw + cw / 2}" y="{y0 - 14}" font-size="16" text-anchor="middle" fill="#52514e">{se}기</text>')
    s.append(f'<text x="{x0 + len(seasons) * cw + cw / 2 + 8}" y="{y0 - 14}" font-size="16" text-anchor="middle" font-weight="600" fill="#52514e">기수 평균</text>')
    for i, a in enumerate(rows):
        y = y0 + i * ch
        s.append(f'<text x="{x0 - 12}" y="{y + ch / 2 + 6}" font-size="18" text-anchor="end" fill="#0b0b0b">{a} <tspan font-size="13" fill="#898781">{gender[a]}</tspan></text>')
        for j, se in enumerate(seasons):
            k = f"{a}|{se}"; x = x0 + j * cw
            if k not in cells:
                s.append(f'<text x="{x + cw / 2}" y="{y + ch / 2 + 5}" font-size="16" text-anchor="middle" fill="#898781">-</text>'); continue
            v = cells[k][mode]; bg, fg = color(v)
            s.append(f'<rect x="{x + 2}" y="{y + 2}" width="{cw - 4}" height="{ch - 4}" rx="4" fill="{bg}"/>')
            s.append(f'<text x="{x + cw / 2}" y="{y + ch / 2 + 6}" font-size="17" text-anchor="middle" fill="{fg}">{fmt(v)}</text>')
        m = mean(a, mode); bg, fg = color(m); x = x0 + len(seasons) * cw + 8
        s.append(f'<rect x="{x + 2}" y="{y + 2}" width="{cw - 4}" height="{ch - 4}" rx="4" fill="{bg}"/>')
        s.append(f'<text x="{x + cw / 2}" y="{y + ch / 2 + 6}" font-size="17" font-weight="600" text-anchor="middle" fill="{fg}">{fmt(m)}</text>')
    ly = y0 + len(rows) * ch + 36; lx = x0; n = 17; bw = 18
    s.append(f'<text x="{lx - 12}" y="{ly + 12}" font-size="14" text-anchor="end" fill="#52514e">부정 우세</text>')
    for i in range(n):
        v = -0.8 + 1.6 * i / (n - 1)
        s.append(f'<rect x="{lx + i * bw}" y="{ly}" width="{bw}" height="14" fill="{color(v)[0]}"/>')
    s.append(f'<text x="{lx + n * bw + 10}" y="{ly + 12}" font-size="14" fill="#52514e">긍정 우세 (−0.8 ~ +0.8)</text>')
    s.append(f'<text x="40" y="{CROP_H - 22}" font-size="13" fill="#898781">감성 판정기(KcELECTRA·KOTE 앙상블 6개)의 라벨 기준, 가명은 기수 평균이 낮은 순서로 정렬. 보정 = holdout 혼동행렬로 오분류 보정.</text>')
    s.append('</g></svg>')
    svg = os.path.join(OUT, name + ".svg")
    open(svg, "w", encoding="utf-8").write("\n".join(s))
    tmp = os.path.join(OUT, "_ql"); os.makedirs(tmp, exist_ok=True)
    subprocess.run(["qlmanage", "-t", "-s", "2360", "-o", tmp, svg], check=True, capture_output=True)
    png = os.path.join(tmp, name + ".svg.png")
    subprocess.run(["sips", "-c", str(CROP_H * 2), "2360", png], check=True, capture_output=True)
    shutil.move(os.path.join(tmp, name + ".svg.png"), os.path.join(OUT, name + ".png")); shutil.rmtree(tmp)
    print("saved", os.path.join(OUT, name + ".png"))
make(0, "가명 × 기수 순감성(NSS) 히트맵: 모델 원값", "nss_heatmap_raw")
make(1, "가명 × 기수 순감성(NSS) 히트맵: 오분류 보정", "nss_heatmap_corrected")
