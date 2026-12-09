# visionforge/sam_helper.py
"""SAM2.1 박스+점 분할. 캔버스에서 박스/점이 바뀔 때마다 메인 스레드에서 바로 부른다.

이미지 특징은 (이미지, 잘라낸 영역)마다 한 번만 계산하고, 클릭마다 디코더만 돌린다
(4090 기준 특징 0.04초, 클릭 0.005~0.02초라 스레드 없이도 끊김이 없다).
"""
from pathlib import Path

import cv2
import numpy as np

from utils import imread

SAM_WEIGHT = 'sam2.1_b.pt'


class SamHelper:
    def __init__(self, weights_dir: Path):
        self.weight = Path(weights_dir) / SAM_WEIGHT
        self.pred = None
        self._img_path = None
        self._img = None
        self._crop = None   # 특징을 계산해 둔 영역 (x1, y1, x2, y2), 원본 픽셀

    def available(self):
        return self.weight.exists()

    def _load(self):
        if self.pred is None:
            from ultralytics.models.sam import SAM2Predictor
            self.pred = SAM2Predictor(overrides=dict(
                conf=0.0, task='segment', mode='predict', imgsz=1024,
                model=str(self.weight), verbose=False))

    def segment(self, img_path, box, points):
        """box: 원본 픽셀 (x1,y1,x2,y2), points: [(x, y, label)] 원본 픽셀, label 1=포함 0=제외.
        돌려주는 것: 바깥 외곽선 하나의 정규화 좌표 [(nx, ny), ...] 또는 None."""
        import torch
        import torch.nn.functional as F

        self._load()
        if self._img_path != img_path:
            self._img = imread(img_path)
            self._img_path, self._crop = img_path, None
        if self._img is None:
            return None
        H, W = self._img.shape[:2]
        bx1, by1, bx2, by2 = [int(round(v)) for v in box]
        bx1, bx2 = sorted((max(0, min(W - 1, bx1)), max(0, min(W, bx2))))
        by1, by2 = sorted((max(0, min(H - 1, by1)), max(0, min(H, by2))))
        if bx2 - bx1 < 2 or by2 - by1 < 2:
            return None

        # 박스 주변만 잘라 SAM 해상도를 살린다 (작은 부위에서 차이가 큼)
        mw, mh = (bx2 - bx1) // 2, (by2 - by1) // 2
        crop = (max(0, bx1 - mw), max(0, by1 - mh), min(W, bx2 + mw), min(H, by2 + mh))
        cx1, cy1, cx2, cy2 = crop
        with torch.inference_mode():
            if self._crop != crop:
                self.pred.set_image(np.ascontiguousarray(self._img[cy1:cy2, cx1:cx2]))
                self._crop = crop
            h, w = cy2 - cy1, cx2 - cx1
            kw = dict(bboxes=[[bx1 - cx1, by1 - cy1, bx2 - cx1, by2 - cy1]])
            if points:
                kw.update(points=[[[x - cx1, y - cy1] for x, y, _ in points]],
                          labels=[[lb for _, _, lb in points]])
            prompts = self.pred._prepare_prompts((1024, 1024), (h, w), **kw)
            masks, _scores = self.pred._inference_features(
                self.pred.features, *prompts, multimask_output=True)[:2]
            masks = masks.reshape(-1, *masks.shape[-2:])
            # 후보 3개(부분~전체) 중 가장 큰 것 = 물체 전체 외곽
            best = masks[(masks > 0).flatten(1).sum(1).argmax()][None, None].float()
            r = 1024 / max(h, w)
            up = F.interpolate(best, (1024, 1024), mode='bilinear', align_corners=False)[0, 0]
            up = up[:round(h * r), :round(w * r)].cpu().numpy()
        m = (cv2.resize(up, (w, h)) > 0).astype(np.uint8)
        return mask_to_polygon(m, cx1, cy1, W, H)


def mask_to_polygon(mask, ox, oy, W, H, max_pts=150):
    """가장 큰 덩어리의 바깥 외곽선만 (구멍 무시). 편집하기 좋게 점 수를 줄인다."""
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 4:
        return None
    eps = 0.001 * cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, eps, True)
    while len(approx) > max_pts:
        eps *= 1.5
        approx = cv2.approxPolyDP(c, eps, True)
    if len(approx) < 3:
        return None
    return [((x + ox) / W, (y + oy) / H) for x, y in approx.reshape(-1, 2)]


if __name__ == '__main__':
    # 자체 확인: 원 마스크 -> 외곽선 점 수와 좌표 범위
    m = np.zeros((200, 300), np.uint8)
    cv2.circle(m, (150, 100), 60, 1, -1)
    cv2.circle(m, (150, 100), 20, 0, -1)          # 구멍은 무시돼야 한다
    poly = mask_to_polygon(m, 100, 50, 1000, 500)
    assert poly and 3 <= len(poly) <= 150, poly
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    assert abs(min(xs) - 0.19) < 0.01 and abs(max(xs) - 0.31) < 0.01, (min(xs), max(xs))
    assert abs(min(ys) - 0.18) < 0.01 and abs(max(ys) - 0.42) < 0.01, (min(ys), max(ys))
    print('mask_to_polygon OK', len(poly), 'pts')
