# visionforge/infer_worker.py
import queue
from pathlib import Path

import cv2
from PyQt6.QtCore import QThread, pyqtSignal

from utils import imread


class InferWorker(QThread):
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str, str)   # (source_image_path, message)

    def __init__(self, weights_dir: Path):
        super().__init__()
        self.weights_dir = weights_dir
        self._jobs = queue.Queue()
        self._model_cache = None  # (weight_path_str, mtime, backend, model instance)
        self._stopping = False

    def submit(self, img_path: Path, model_cfg: dict):
        self._jobs.put((img_path, model_cfg))

    def cancel_pending(self) -> int:
        """아직 시작 안 한 작업을 버리고 그 개수를 돌려준다."""
        n = 0
        while True:
            try:
                job = self._jobs.get_nowait()
            except queue.Empty:
                break
            if job is not None:
                n += 1
        return n

    def stop(self):
        self._stopping = True
        self.cancel_pending()
        self._jobs.put(None)

    def run(self):
        import torch

        while not self._stopping:
            job = self._jobs.get()
            if job is None:
                break
            img_path, model_cfg = job
            try:
                self._run_one(img_path, model_cfg, torch)
            except Exception as e:
                self.error.emit(str(img_path), str(e))

    def _get_model(self, weight_path: str, weight_mtime, cfg: dict, device):
        # backend "yolox" -> thema_pa 와 같은 YOLOX-Seg, 그 외 -> 기존 ultralytics
        backend = cfg.get('backend')
        if (
            self._model_cache
            and self._model_cache[0] == weight_path
            and self._model_cache[1] == weight_mtime
            and self._model_cache[2] == backend
        ):
            return self._model_cache[3]

        if backend == 'yolox':
            from yolox_seg import YoloXSeg
            model = YoloXSeg(weight_path, cfg, 'cuda' if device == 0 else 'cpu')
        else:
            from ultralytics import YOLO
            model = YOLO(weight_path, task='segment')
        self._model_cache = (weight_path, weight_mtime, backend, model)
        return model

    def _emit(self, shapes, img_path, device, weight_path, weight_mtime):
        self.finished.emit({
            'shapes': shapes,
            'source_image_path': str(img_path),
            'device': str(device),
            'weight_path': weight_path,
            'weight_mtime': weight_mtime,
        })

    def _run_one(self, img_path: Path, cfg: dict, torch):
        img = imread(img_path)
        if img is None:
            raise RuntimeError(f'Could not read image: {img_path}')
        orig_h, orig_w = img.shape[:2]

        cb = cfg.get('crop_box', [0, 0, 0, 0])
        if all(v == 0 for v in cb):
            cropped = img
            cx1, cy1 = 0, 0
            crop_w, crop_h = orig_w, orig_h
        else:
            cx1 = max(0, int(orig_w * cb[0] / 100))
            cy1 = max(0, int(orig_h * cb[1] / 100))
            cx2 = min(orig_w, int(orig_w * cb[2] / 100))
            cy2 = min(orig_h, int(orig_h * cb[3] / 100))
            if cx2 <= cx1 or cy2 <= cy1:
                raise RuntimeError(
                    f'crop_box 설정 오류: {cb} → ({cx1},{cy1})-({cx2},{cy2})'
                )
            cropped  = img[cy1:cy2, cx1:cx2]
            crop_h, crop_w = cropped.shape[:2]

        weight_file  = self.weights_dir / cfg['weight_file']
        weight_path  = str(weight_file)
        weight_mtime = weight_file.stat().st_mtime if weight_file.exists() else None
        device = 0 if torch.cuda.is_available() else 'cpu'
        model = self._get_model(weight_path, weight_mtime, cfg, device)

        if cfg.get('backend') == 'yolox':
            self._run_yolox(model, cropped, cfg, cx1, cy1, crop_w, crop_h, orig_w, orig_h,
                            img_path, device, weight_path, weight_mtime, torch)
            return

        ts = cfg.get('train_size', [0, 0])
        if ts[0] != 0 and ts[1] != 0:
            cropped = cv2.resize(cropped, (ts[0], ts[1]))

        model.predictor = None

        predict_kwargs = dict(
            source=cropped,
            save_txt=False,
            save_conf=False,
            conf=cfg.get('score_threshold', 0.25),
            iou=cfg.get('iou_threshold', 0.7),
            device=device,
            verbose=False,
            rect=False,
        )
        if ts[0] != 0 and ts[1] != 0:
            predict_kwargs['imgsz'] = (ts[0], ts[1])

        results = model.predict(**predict_kwargs)
        result  = results[0]

        if result.masks is None:
            self._emit([], img_path, device, weight_path, weight_mtime)
            return

        shapes = []
        top_k  = cfg.get('top_k', 1)
        for i, xyn in enumerate(result.masks.xyn[:top_k]):
            if len(xyn) < 3:
                continue
            pts = []
            for nx, ny in xyn:
                px = cx1 + nx * crop_w
                py = cy1 + ny * crop_h
                pts.append((px / orig_w, py / orig_h))
            cls_id = int(result.boxes.cls[i].item()) if result.boxes is not None else 0
            shapes.append({'cls': cls_id, 'pts': pts})

        self._emit(shapes, img_path, device, weight_path, weight_mtime)

    def _run_yolox(self, model, cropped, cfg, cx1, cy1, crop_w, crop_h, orig_w, orig_h,
                   img_path, device, weight_path, weight_mtime, torch):
        # thema_pa gen_yolov11_dl_result 와 같은 입력: 크롭(리사이즈 전) RGB 0~1 CHW
        from yolox_seg import mask_to_polygon

        t = torch.from_numpy(cropped).to(model.device).float()
        t = (t[..., [2, 1, 0]] / 255.0).permute(2, 0, 1)
        boxes, masks = model.predict(t)

        shapes = []
        top_k = cfg.get('top_k', 1)
        masks_np = masks[:top_k].cpu().numpy()
        cls_ids = boxes[:top_k, 5].int().tolist()
        for mask, cls_id in zip(masks_np, cls_ids):
            xyn = mask_to_polygon(mask)
            if len(xyn) < 3:
                continue
            pts = [((cx1 + nx * crop_w) / orig_w, (cy1 + ny * crop_h) / orig_h)
                   for nx, ny in xyn]
            shapes.append({'cls': cls_id, 'pts': pts})

        self._emit(shapes, img_path, device, weight_path, weight_mtime)
