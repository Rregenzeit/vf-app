# visionforge/utils.py
import copy
import json
import re
from pathlib import Path
from datetime import date as _date

_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')

APP_DIR     = Path(__file__).parent
CONFIG_PATH = APP_DIR / 'visionforge.json'
# 이 PC 전용 값(폴더 경로 등). git 에 넣지 않고, 같은 키가 있으면 visionforge.json 위에 덮는다.
LOCAL_CONFIG_PATH = APP_DIR / 'visionforge.local.json'
IMG_EXTS    = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def _read_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_config():
    config = _read_json(CONFIG_PATH)
    if LOCAL_CONFIG_PATH.exists():
        config.update(_read_json(LOCAL_CONFIG_PATH))
    return config


def save_config(config):
    # 로컬 설정에서 온 값은 visionforge.json 에 쓰지 않고 원래 값을 남긴다
    out = dict(config)
    if LOCAL_CONFIG_PATH.exists():
        base = _read_json(CONFIG_PATH)
        for k in _read_json(LOCAL_CONFIG_PATH):
            if k in base:
                out[k] = base[k]
            else:
                out.pop(k, None)
    # 임시 파일에 쓰고 바꿔 끼워, 쓰다 실패해도 기존 설정이 남게 한다
    tmp = CONFIG_PATH.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=4), encoding='utf-8')
    tmp.replace(CONFIG_PATH)


def app_path(value):
    """설정의 폴더 경로. 상대 경로는 앱 폴더 기준."""
    p = Path(value)
    return p if p.is_absolute() else APP_DIR / p


def class_names(cfg):
    """라벨 세트의 클래스 이름 목록. txt 에는 이 목록의 번호(0부터)가 저장된다."""
    if not cfg:
        return []
    if cfg.get('classes'):
        return list(cfg['classes'])
    n = cfg.get('num_classes', 1)
    if n > 1:
        return [f's{i + 1}' for i in range(n)]   # build_coco.py 의 section 이름과 같다
    return [cfg.get('class_name') or cfg.get('name', 'cls')]


# cv2.imread / imwrite 는 Windows 에서 한글 등 비 ASCII 경로를 못 읽는다(None 반환).
# 파일은 numpy 로 읽고 쓰고, 디코드/인코드만 cv2 에 맡긴다.
def imread(path, flags=None):
    import cv2
    import numpy as np
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR if flags is None else flags)


def imwrite(path, img) -> bool:
    import cv2
    ok, buf = cv2.imencode(Path(path).suffix or '.jpg', img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def parse_txt(path):
    shapes = []
    try:
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            vals = list(map(float, line.strip().split()))
            if len(vals) < 7:
                continue
            cls = int(vals[0])
            coords = vals[1:]
            pairs = len(coords) // 2
            if pairs < 3:
                continue
            pts = [(coords[i], coords[i + 1]) for i in range(0, pairs * 2, 2)]
            shapes.append({'cls': cls, 'pts': pts})
    except Exception:
        pass
    return shapes


def _clamp01(v):
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def to_txt_content(shapes):
    # 이미지 밖으로 끌어낸 꼭짓점이 있어도 YOLO 라벨은 0~1 범위여야 한다
    lines = []
    for s in shapes:
        pts_str = ' '.join(f'{_clamp01(x):.6f} {_clamp01(y):.6f}' for x, y in s['pts'])
        lines.append(f"{s['cls']} {pts_str}")
    return '\n'.join(lines)


def is_undetected(path: Path, shapes_cache: dict) -> bool:
    if path in shapes_cache:
        return len(shapes_cache[path]) == 0
    txt = path.with_suffix('.txt')
    if not txt.exists():
        return False
    return not txt.read_text(encoding='utf-8').strip()


def collect_delete_targets(img_path: Path) -> list:
    return [img_path, img_path.with_suffix('.txt'), img_path.with_suffix('.meta.json')]


def load_meta(img_path: Path) -> list:
    meta_path = img_path.with_suffix('.meta.json')
    if not meta_path.exists():
        return []
    try:
        data = json.loads(meta_path.read_text(encoding='utf-8'))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_meta(img_path: Path, shapes: list):
    meta_path = img_path.with_suffix('.meta.json')
    meta_shapes = [s for s in shapes if s.get('source')]
    if meta_shapes:
        meta_path.write_text(
            json.dumps(meta_shapes, ensure_ascii=False),
            encoding='utf-8'
        )
    elif meta_path.exists():
        meta_path.unlink()


def workspace_paths(workspace_dir: Path, model_cfg: dict, test_mode: bool = False, work_date: str = None) -> Path:
    folder_name = model_cfg.get('class_name') or model_cfg.get('name') or 'workspace'
    if test_mode:
        return workspace_dir / 'test' / folder_name
    if work_date is None:
        work_date = _date.today().strftime('%Y-%m-%d')
    return workspace_dir / folder_name / work_date


def _clip_polygon_edge(points, is_inside, intersect):
    if not points:
        return []
    output = []
    prev = points[-1]
    prev_inside = is_inside(prev)
    for cur in points:
        cur_inside = is_inside(cur)
        if cur_inside:
            if not prev_inside:
                output.append(intersect(prev, cur))
            output.append(cur)
        elif prev_inside:
            output.append(intersect(prev, cur))
        prev = cur
        prev_inside = cur_inside
    return output


def clip_polygon_to_rect(points, x_min, y_min, x_max, y_max):
    def intersect_vertical(x_edge):
        def _fn(p1, p2):
            x1, y1 = p1; x2, y2 = p2
            if x2 == x1:
                return (x_edge, y1)
            t = (x_edge - x1) / (x2 - x1)
            return (x_edge, y1 + t * (y2 - y1))
        return _fn

    def intersect_horizontal(y_edge):
        def _fn(p1, p2):
            x1, y1 = p1; x2, y2 = p2
            if y2 == y1:
                return (x1, y_edge)
            t = (y_edge - y1) / (y2 - y1)
            return (x1 + t * (x2 - x1), y_edge)
        return _fn

    clipped = list(points)
    clipped = _clip_polygon_edge(clipped, lambda p: p[0] >= x_min, intersect_vertical(x_min))
    clipped = _clip_polygon_edge(clipped, lambda p: p[0] <= x_max, intersect_vertical(x_max))
    clipped = _clip_polygon_edge(clipped, lambda p: p[1] >= y_min, intersect_horizontal(y_min))
    clipped = _clip_polygon_edge(clipped, lambda p: p[1] <= y_max, intersect_horizontal(y_max))

    deduped = []
    for pt in clipped:
        if not deduped or abs(pt[0] - deduped[-1][0]) > 1e-6 or abs(pt[1] - deduped[-1][1]) > 1e-6:
            deduped.append(pt)
    if len(deduped) >= 2:
        first, last = deduped[0], deduped[-1]
        if abs(first[0] - last[0]) <= 1e-6 and abs(first[1] - last[1]) <= 1e-6:
            deduped.pop()
    return deduped


def to_crop_shapes(shapes, img_w, img_h, crop_box):
    # crop 없음([0,0,0,0])도 이미지 전체로 보고 경계 밖 부분을 잘라낸다
    if all(v == 0 for v in crop_box):
        crop_box = [0, 0, 100, 100]
    cx1 = int(img_w * crop_box[0] / 100)
    cy1 = int(img_h * crop_box[1] / 100)
    cx2 = int(img_w * crop_box[2] / 100)
    cy2 = int(img_h * crop_box[3] / 100)
    crop_w = max(cx2 - cx1, 1)
    crop_h = max(cy2 - cy1, 1)
    crop_shapes = []
    for s in shapes:
        raw_pts = [(nx * img_w, ny * img_h) for nx, ny in s['pts']]
        clipped_pts = clip_polygon_to_rect(raw_pts, cx1, cy1, cx2, cy2)
        if len(clipped_pts) < 3:
            continue
        pts = []
        for px, py in clipped_pts:
            cnx = max(0.0, min(1.0, (px - cx1) / crop_w))
            cny = max(0.0, min(1.0, (py - cy1) / crop_h))
            pts.append((cnx, cny))
        if len(pts) >= 3:
            crop_shapes.append({'cls': s['cls'], 'pts': pts})
    return crop_shapes


def to_raw_shapes(shapes, raw_w, raw_h, crop_box):
    if all(v == 0 for v in crop_box):
        return copy.deepcopy(shapes)
    cx1 = int(raw_w * crop_box[0] / 100)
    cy1 = int(raw_h * crop_box[1] / 100)
    cx2 = int(raw_w * crop_box[2] / 100)
    cy2 = int(raw_h * crop_box[3] / 100)
    crop_w = max(cx2 - cx1, 1)
    crop_h = max(cy2 - cy1, 1)
    raw_shapes = []
    for s in shapes:
        pts = []
        for nx, ny in s['pts']:
            px = cx1 + nx * crop_w
            py = cy1 + ny * crop_h
            pts.append((px / raw_w, py / raw_h))
        raw_shapes.append({'cls': s['cls'], 'pts': pts})
    return raw_shapes
