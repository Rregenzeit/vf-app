# visionforge/yolox_seg.py
"""YOLOX-Seg TorchScript 추론 — thema_pa `models/yolox_model.py` 의 YoloXSeg 와 같은 로직.

운영(thema_pa)과 같은 결과가 나와야 라벨링 초안이 의미가 있으므로, 전처리·NMS·마스크
조합은 원본을 그대로 옮겼다. 원본을 고치면 이 파일도 같이 고칠 것.

    입력 : RGB float 0~1, CHW 텐서 (크롭만 한 상태, 리사이즈 전)
    출력 : (boxes (N, 6) [x1,y1,x2,y2,conf,cls], masks (N, H, W) float 0/1)
           좌표·마스크는 모델 입력(train_size) 좌표계, 점수 내림차순
"""
import json
import os
import warnings

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision


def postprocess_seg(prediction, num_classes, conf_thre, nms_thre):
    """단일 이미지용 NMS. 마스크 계수를 보존한다.

    Returns:
        (M, 7 + P) 텐서 또는 None.
        컬럼: x1, y1, x2, y2, obj_conf, class_conf, class_pred, coef...
    """
    pred = prediction[0]                                  # (N, 5 + nc + P)
    box = pred.new_empty((pred.shape[0], 4))
    box[:, 0] = pred[:, 0] - pred[:, 2] / 2
    box[:, 1] = pred[:, 1] - pred[:, 3] / 2
    box[:, 2] = pred[:, 0] + pred[:, 2] / 2
    box[:, 3] = pred[:, 1] + pred[:, 3] / 2

    class_conf, class_pred = torch.max(pred[:, 5:5 + num_classes], 1, keepdim=True)
    coefs = pred[:, 5 + num_classes:]

    scores = pred[:, 4] * class_conf.squeeze(1)
    keep = scores >= conf_thre
    if not keep.any():
        return None

    det = torch.cat((box, pred[:, 4:5], class_conf, class_pred.float(), coefs), 1)[keep]
    scores = scores[keep]

    idx = torchvision.ops.batched_nms(det[:, :4], scores, det[:, 6], nms_thre)
    return det[idx]


def crop_to_boxes(masks, boxes):
    """마스크를 각자의 bbox 밖에서 0으로 만든다 (boxes 는 masks 와 같은 좌표계)."""
    _, h, w = masks.shape
    x1, y1, x2, y2 = boxes.chunk(4, dim=1)
    r = torch.arange(w, device=masks.device, dtype=x1.dtype)[None, None, :]
    c = torch.arange(h, device=masks.device, dtype=x1.dtype)[None, :, None]
    inside = ((r >= x1[:, :, None]) & (r < x2[:, :, None]) &
              (c >= y1[:, :, None]) & (c < y2[:, :, None]))
    return masks * inside.to(masks.dtype)


def assemble_masks(protos, coefs, boxes_input, input_hw, threshold, chunk=8):
    """prototype 과 계수를 조합해 인스턴스 마스크를 만든다. (N, H, W) float 0/1."""
    P, mh, mw = protos.shape
    ih, iw = input_hw
    if len(coefs) == 0:
        return torch.zeros((0, ih, iw), dtype=torch.float32, device=protos.device)

    m = (coefs @ protos.view(P, -1)).view(-1, mh, mw).sigmoid()

    b = boxes_input.clone()
    b[:, 0::2] *= mw / iw
    b[:, 1::2] *= mh / ih
    m = crop_to_boxes(m, b)

    if (mh, mw) == (ih, iw):
        return (m > threshold).float()

    out = torch.empty((len(m), ih, iw), dtype=torch.float32, device=protos.device)
    for i in range(0, len(m), chunk):
        up = F.interpolate(m[i:i + chunk].unsqueeze(1), size=(ih, iw),
                           mode="bilinear", align_corners=False).squeeze(1)
        out[i:i + chunk] = (up > threshold).float()
    return out


class YoloXSeg:
    """전처리 주의: 입력은 RGB 0~1 CHW, YOLOX 는 BGR 0~255 로 학습됐다. 변환은 여기서 한다.
    리사이즈는 학습과 같은 정확 리사이즈(종횡비 무시, antialias 없음)."""

    def __init__(self, path, config, device):
        self.name = config["name"]
        self.train_size = config["train_size"]          # (W, H)
        self.device = torch.device(device)

        self.conf_thres = config.get("score_threshold", 0.25)
        self.iou_thres = config.get("iou_threshold", 0.65)
        self.num_classes = config.get("num_classes", 1)

        # 마스크 이진화 임계값. 0.5 로 잘못 돌면 마스크가 부푼다(예외 없음).
        # 조회 순서: config['mask_threshold'] -> weights/yolox_seg_meta.json
        if "mask_threshold" in config:
            self.mask_threshold = config["mask_threshold"]
        else:
            meta = self._load_meta(path, self.name)
            if meta and "mask_threshold" in meta:
                self.mask_threshold = meta["mask_threshold"]
            else:
                self.mask_threshold = 0.5
                warnings.warn(
                    f"[{self.name}] mask_threshold 를 찾지 못해 0.5 로 둔다. "
                    f"visionforge.json 항목에 'mask_threshold' 를 넣을 것.",
                    RuntimeWarning, stacklevel=2)

        self.model = torch.jit.load(path, map_location=self.device).eval()

    @staticmethod
    def _load_meta(path, name):
        p = os.path.join(os.path.dirname(path), "yolox_seg_meta.json")
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f).get(name)

    @torch.inference_mode()
    def predict(self, input_tensor) -> tuple:
        W, H = self.train_size

        x = input_tensor[[2, 1, 0]] * 255.0
        x = F.interpolate(x.unsqueeze(0), size=(H, W), mode="bilinear",
                          align_corners=False)

        preds, protos = self.model(x)
        det = postprocess_seg(preds, self.num_classes,
                              self.conf_thres, self.iou_thres)

        if det is None or det.shape[0] == 0:
            return (torch.empty((0, 6), device=self.device),
                    torch.empty((0, H, W), dtype=torch.float32, device=self.device))

        masks = assemble_masks(protos[0], det[:, 7:], det[:, :4], (H, W),
                               self.mask_threshold)

        conf = (det[:, 4] * det[:, 5]).unsqueeze(1)
        boxes = torch.cat([det[:, :4], conf, det[:, 6:7]], dim=1)

        keep = masks.sum((-2, -1)) > 0
        return boxes[keep], masks[keep]


def mask_to_polygon(mask: np.ndarray):
    """이진 마스크 -> 가장 큰 외곽선의 정규화 좌표 [(nx, ny), ...]. 없으면 []."""
    h, w = mask.shape
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    c = max(contours, key=cv2.contourArea).reshape(-1, 2)
    return [(float(x) / w, float(y) / h) for x, y in c]
