"""SAM2.1 박스+점 체험용 (VisionForge에 붙이기 전 시험).

조작
  왼쪽 드래그 : 박스 그리기 (새로 그리면 점 초기화)
  왼쪽 클릭   : 포함 점      오른쪽 클릭 : 제외 점
  W : 외곽 모드 켜기/끄기 (기본 켬: 물체 전체, 구멍 없이 바깥 외곽선 하나)
  F : 옅은 채우기 켜기/끄기 (기본 끔: 외곽선만 표시)
  Z : 마지막 점 취소   R : 전부 지우기   O : 다른 이미지 열기   Q/Esc : 종료
"""
import sys
import tkinter as tk
from tkinter import filedialog
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics.models.sam import SAM2Predictor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import load_config, app_path  # noqa: E402  (VisionForge 설정의 weights_dir 을 같이 씀)
WEIGHT = str(app_path(load_config().get('weights_dir', 'weights')) / 'sam2.1_b.pt')
OUTLINE = {'on': True}
FILL = {'on': False}   # 기본은 선만: 원본이 가려지지 않게
WIN = 'SAM try - drag: box / L: include / R: exclude / W outline / Z undo / R reset / O open / Q quit'

pred = SAM2Predictor(overrides=dict(conf=0.0, task='segment', mode='predict', imgsz=1024,
                                    model=WEIGHT, verbose=False))


def pick_image():
    root = tk.Tk(); root.withdraw()
    p = filedialog.askopenfilename(title='이미지 선택', filetypes=[('images', '*.jpg *.jpeg *.png *.bmp')])
    root.destroy()
    return p


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


class State:
    def __init__(self, img):
        self.img = img
        self.box = None          # 원본 좌표 x1,y1,x2,y2
        self.pts, self.lbs = [], []
        self.mask = None
        self.crop = None         # 박스 주변 자른 영역 x1,y1,x2,y2 (특징 캐시 기준)
        self.drag = None


@torch.inference_mode()
def run_sam(s):
    if s.box is None:
        s.mask = None
        return
    H, W = s.img.shape[:2]
    bx1, by1, bx2, by2 = s.box
    if s.crop is None:
        # 박스 주변만 잘라 SAM 해상도를 살린다 (작은 부위에서 차이가 큼)
        mw, mh = (bx2 - bx1) // 2, (by2 - by1) // 2
        s.crop = (max(0, bx1 - mw), max(0, by1 - mh), min(W, bx2 + mw), min(H, by2 + mh))
        cx1, cy1, cx2, cy2 = s.crop
        pred.set_image(s.img[cy1:cy2, cx1:cx2])
    cx1, cy1, cx2, cy2 = s.crop
    h, w = cy2 - cy1, cx2 - cx1
    kw = dict(bboxes=[[bx1 - cx1, by1 - cy1, bx2 - cx1, by2 - cy1]])
    if s.pts:
        kw.update(points=[[[x - cx1, y - cy1] for x, y in s.pts]], labels=[s.lbs])
    prompts = pred._prepare_prompts((1024, 1024), (h, w), **kw)
    multi = OUTLINE['on'] or bool(s.pts)
    masks, scores = pred._inference_features(pred.features, *prompts, multimask_output=multi)[:2]
    masks, scores = masks.reshape(-1, *masks.shape[-2:]), scores.reshape(-1)
    if OUTLINE['on']:
        # 후보 3개(부분~전체) 중 가장 큰 것 = 물체 전체
        idx = (masks > 0).flatten(1).sum(1).argmax()
    else:
        idx = scores.argmax()
    best = masks[idx][None, None].float()
    r = 1024 / max(h, w)
    up = F.interpolate(best, (1024, 1024), mode='bilinear', align_corners=False)[0, 0]
    up = up[:round(h * r), :round(w * r)].cpu().numpy()
    m = np.zeros((H, W), np.uint8)
    m[cy1:cy2, cx1:cx2] = (cv2.resize(up, (w, h)) > 0).astype(np.uint8)
    if OUTLINE['on']:
        # 가장 큰 덩어리 하나만 남기고 안쪽 구멍은 메운다 = 바깥 외곽선 하나
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        m = np.zeros_like(m)
        if cs:
            cv2.drawContours(m, [max(cs, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    s.mask = m


def draw(s, scale):
    vis = s.img.copy()
    if s.mask is not None:
        if FILL['on']:
            vis[s.mask > 0] = (vis[s.mask > 0] * 0.75 + np.array([255, 140, 40]) * 0.25).astype(np.uint8)
        cs, _ = cv2.findContours(s.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cs, -1, (0, 255, 255), max(2, int(2 / scale)))
    vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    label = ('W: outline mode ON' if OUTLINE['on'] else 'W: outline mode OFF') + ('  |  F: fill ON' if FILL['on'] else '  |  F: fill OFF')
    cv2.putText(vis, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(vis, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    box = s.drag if s.drag and s.drag[4] else s.box
    if box:
        p1 = (int(box[0] * scale), int(box[1] * scale)); p2 = (int(box[2] * scale), int(box[3] * scale))
        cv2.rectangle(vis, p1, p2, (255, 255, 255), 2)
    for (x, y), lb in zip(s.pts, s.lbs):
        c = (235, 160, 60) if lb else (60, 150, 245)   # 포함 파랑, 제외 주황 (BGR)
        cv2.circle(vis, (int(x * scale), int(y * scale)), 8, c, -1)
        cv2.circle(vis, (int(x * scale), int(y * scale)), 8, (20, 20, 20), 2)
    return vis


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else pick_image()
    if not path:
        return
    s = State(imread(path))
    H, W = s.img.shape[:2]
    scale = min(1600 / W, 900 / H, 1.0)
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)

    start = {}

    def on_mouse(ev, x, y, flags, _):
        X, Y = int(x / scale), int(y / scale)
        if ev == cv2.EVENT_LBUTTONDOWN:
            start['p'] = (X, Y)
            s.drag = [X, Y, X, Y, False]
        elif ev == cv2.EVENT_MOUSEMOVE and s.drag:
            x0, y0 = start['p']
            # 5px 넘게 움직이면 클릭이 아니라 박스 그리기로 본다
            moved = s.drag[4] or abs(X - x0) * scale > 5 or abs(Y - y0) * scale > 5
            if moved:
                s.drag = [min(x0, X), min(y0, Y), max(x0, X), max(y0, Y), True]
        elif ev == cv2.EVENT_LBUTTONUP and s.drag:
            if s.drag[4]:
                s.box = s.drag[:4]; s.pts, s.lbs, s.crop = [], [], None
            elif s.box:
                s.pts.append((X, Y)); s.lbs.append(1)
            s.drag = None
            run_sam(s)
        elif ev == cv2.EVENT_RBUTTONDOWN and s.box:
            s.pts.append((X, Y)); s.lbs.append(0)
            run_sam(s)

    cv2.setMouseCallback(WIN, on_mouse)
    print(f'열림: {path}  ({W}x{H})')
    while True:
        cv2.imshow(WIN, draw(s, scale))
        k = cv2.waitKey(20) & 0xFF
        if k in (ord('q'), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if k == ord('z') and s.pts:
            s.pts.pop(); s.lbs.pop(); run_sam(s)
        elif k == ord('f'):
            FILL['on'] = not FILL['on']
        elif k == ord('w'):
            OUTLINE['on'] = not OUTLINE['on']; run_sam(s)
        elif k == ord('r'):
            s.box, s.pts, s.lbs, s.mask, s.crop = None, [], [], None, None
        elif k == ord('o'):
            p = pick_image()
            if p:
                path = p; s = State(imread(p)); H, W = s.img.shape[:2]
                scale = min(1600 / W, 900 / H, 1.0)
                cv2.destroyWindow(WIN); cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
                cv2.setMouseCallback(WIN, on_mouse)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
