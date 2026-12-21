# visionforge/canvas_widget.py
import copy
from PyQt6.QtWidgets import QWidget, QSizePolicy
from PyQt6.QtCore import Qt, QPointF, QRectF, pyqtSignal
from PyQt6.QtGui import (
    QPainter, QColor, QPen, QBrush, QPixmap, QFont, QPolygonF
)

COLORS = [
    QColor('#4FC3F7'), QColor('#81C784'), QColor('#FFB74D'), QColor('#F06292'),
    QColor('#CE93D8'), QColor('#80DEEA'), QColor('#FFCC02'), QColor('#FF8A65'),
    QColor('#A5D6A7'), QColor('#EF9A9A'),
]


SAM_LINE = QColor('#FFE600')
SAM_POS  = QColor('#4FA3F7')   # 포함 점
SAM_NEG  = QColor('#FF9A3C')   # 제외 점
SAM_REBOX_PX = 30              # 박스가 있을 때 새 박스로 볼 최소 끌기(화면 픽셀)


class ImageCanvas(QWidget):
    shapes_changed = pyqtSignal()
    sam_changed    = pyqtSignal()   # 박스/점이 바뀜 -> 메인 창이 SAM을 돌려 sam_poly 를 채운다

    def __init__(self):
        super().__init__()
        self.setMinimumSize(400, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.pixmap   = None
        self.orig_w   = 1
        self.orig_h   = 1
        self.shapes   = []
        self.sel_idx  = -1
        self.mode     = 'select'

        self.scale  = 1.0
        self.pan_x  = 0.0
        self.pan_y  = 0.0

        self.dragging  = False
        self.drag_pt   = -1
        self.drag_off  = QPointF(0, 0)
        self.hover_pt  = -1
        self.hover_seg = -1
        self.ctrl_down = False
        self.panning    = False
        self.pan_start  = QPointF(0, 0)

        self.draw_pts    = []
        self.draw_cursor = QPointF(0, 0)

        self.freehand         = False
        self.freehand_last    = QPointF(0, 0)
        self.freehand_press_n = None
        self.freehand_base    = 0

        self.history  = []
        self.modified = False

        self.crop_box        = None
        self.show_crop_box   = False
        self.show_shapes     = True
        self._source_color_map = {}
        self.draw_cls = 0
        self.class_names = []

        # SAM 박스 모드: 좌표는 모두 정규화(0~1)
        self.sam_box  = None       # (nx1, ny1, nx2, ny2)
        self.sam_pts  = []         # [(nx, ny, label)]  label 1=포함 0=제외
        self.sam_poly = None       # SAM 결과 미리보기 외곽선
        self.sam_drag = None       # [시작 QPointF, 현재 QPointF, 박스로 볼지]
        self.sam_fill = False

    def cls_label(self, cls):
        return self.class_names[cls] if 0 <= cls < len(self.class_names) else f'cls {cls}'

    def sam_reset(self):
        self.sam_box, self.sam_pts, self.sam_poly, self.sam_drag = None, [], None, None
        self.update()

    def sam_commit(self):
        if not self.sam_poly or len(self.sam_poly) < 3:
            return False
        self.save_history()
        self.shapes.append({'cls': self.draw_cls, 'pts': list(self.sam_poly)})
        self.sel_idx = len(self.shapes) - 1
        self.modified = True
        self.sam_reset()
        self.shapes_changed.emit()
        return True

    def load_image(self, path):
        self.sam_reset()
        self.pixmap  = QPixmap(str(path))
        self.orig_w  = self.pixmap.width()
        self.orig_h  = self.pixmap.height()
        self.fit_view()

    def set_shapes(self, shapes):
        self.shapes  = shapes
        self.sel_idx = 0 if shapes else -1
        self.history = []
        self.save_history()
        self.hover_pt = self.hover_seg = -1
        self.update()

    def update_shapes(self, shapes):
        """히스토리를 보존하면서 shapes 교체 (추론 결과 적용용)."""
        self.save_history()
        self.shapes  = shapes
        self.sel_idx = 0 if shapes else -1
        self.hover_pt = self.hover_seg = -1
        self.update()

    def clear_state(self):
        self.pixmap = None
        self.orig_w = 1
        self.orig_h = 1
        self.shapes = []
        self.sel_idx = -1
        self.history = []
        self.modified = False
        self.hover_pt = -1
        self.hover_seg = -1
        self.dragging = False
        self.drag_pt = -1
        self.panning = False
        self.draw_pts    = []
        self.draw_cursor = QPointF(0, 0)
        self.freehand = False
        self.freehand_press_n = None
        self.freehand_base = 0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.scale = 1.0
        self.crop_box = None
        self._source_color_map = {}
        self.sam_reset()

    def fit_view(self):
        if not self.pixmap:
            return
        w, h = self.width(), self.height()
        self.scale = min(w / self.orig_w, h / self.orig_h)
        self.pan_x = (w - self.orig_w * self.scale) / 2
        self.pan_y = (h - self.orig_h * self.scale) / 2
        self.update()

    def resizeEvent(self, _):
        self.fit_view()

    def zoom_at(self, cx, cy, factor):
        new_scale = max(0.05, min(self.scale * factor, 40))
        ratio = new_scale / self.scale
        self.pan_x = cx - ratio * (cx - self.pan_x)
        self.pan_y = cy - ratio * (cy - self.pan_y)
        self.scale = new_scale
        self.update()

    def tc(self, nx, ny):
        return QPointF(self.pan_x + nx * self.orig_w * self.scale,
                       self.pan_y + ny * self.orig_h * self.scale)

    def tn(self, cx, cy):
        return ((cx - self.pan_x) / (self.orig_w * self.scale),
                (cy - self.pan_y) / (self.orig_h * self.scale))

    def dist_seg(self, px, py, ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 == 0:
            return ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
        return ((px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2) ** 0.5

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor('#111'))

        if self.pixmap:
            p.drawPixmap(
                int(self.pan_x), int(self.pan_y),
                int(self.orig_w * self.scale), int(self.orig_h * self.scale),
                self.pixmap
            )

        if self.show_crop_box and self.crop_box and not all(v == 0 for v in self.crop_box):
            cb = self.crop_box
            tl = self.tc(cb[0] / 100, cb[1] / 100)
            br = self.tc(cb[2] / 100, cb[3] / 100)
            overlay = QColor('#FFD700'); overlay.setAlpha(18)
            p.setBrush(QBrush(overlay))
            p.setPen(QPen(QColor('#FFD700'), 1.5, Qt.PenStyle.DashLine))
            p.drawRect(QRectF(tl, br))

        if self.show_shapes:
            for si, s in enumerate(self.shapes):
                if len(s['pts']) < 2:
                    continue
                col    = self._shape_color(si, s)
                is_sel = si == self.sel_idx
                cpts   = [self.tc(nx, ny) for nx, ny in s['pts']]
                poly   = QPolygonF(cpts)

                fill = QColor(col); fill.setAlpha(85 if is_sel else 34)
                p.setBrush(QBrush(fill))
                p.setPen(QPen(col, 2 if is_sel else 1))
                p.drawPolygon(poly)

                if cpts:
                    p.setFont(QFont('Arial', 9))
                    p.setPen(QPen(QColor(0, 0, 0, 160)))
                    p.drawText(cpts[0] + QPointF(5, -5), self.cls_label(s['cls']))
                    p.setPen(QPen(col))
                    p.drawText(cpts[0] + QPointF(4, -6), self.cls_label(s['cls']))

                if is_sel and self.mode == 'edit':
                    if 0 <= self.hover_seg < len(cpts):
                        j = (self.hover_seg + 1) % len(cpts)
                        hl = QColor(col); hl.setAlpha(200)
                        p.setPen(QPen(hl, 4))
                        p.drawLine(cpts[self.hover_seg], cpts[j])

                    for pi, pt in enumerate(cpts):
                        is_hov = pi == self.hover_pt
                        p.setPen(QPen(col, 1.5))
                        p.setBrush(QBrush(col if is_hov else QColor('white')))
                        r = 7 if is_hov else 5
                        p.drawEllipse(pt, r, r)

        if self.mode == 'draw' and self.draw_pts:
            cpts  = [self.tc(nx, ny) for nx, ny in self.draw_pts]
            white = QColor('white')

            if len(cpts) >= 3:
                preview_poly = QPolygonF(cpts)
                fill = QColor(white); fill.setAlpha(30)
                p.setBrush(QBrush(fill))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawPolygon(preview_poly)

            p.setPen(QPen(white, 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for i in range(len(cpts) - 1):
                p.drawLine(cpts[i], cpts[i + 1])

            dash_pen = QPen(white, 1, Qt.PenStyle.DashLine)
            p.setPen(dash_pen)
            p.drawLine(cpts[-1], self.draw_cursor)

            for i, pt in enumerate(cpts):
                r = 7 if i == 0 else 4
                p.setPen(QPen(white, 1.5))
                p.setBrush(QBrush(white))
                p.drawEllipse(pt, r, r)

        if self.mode == 'sam':
            self._paint_sam(p)

        p.end()

    def _paint_sam(self, p):
        if self.sam_poly:
            poly = QPolygonF([self.tc(nx, ny) for nx, ny in self.sam_poly])
            if self.sam_fill:
                fill = QColor(SAM_LINE); fill.setAlpha(60)
                p.setBrush(QBrush(fill))
            else:
                p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(SAM_LINE, 2))
            p.drawPolygon(poly)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if self.sam_drag and self.sam_drag[2]:
            p.setPen(QPen(QColor('white'), 1.5, Qt.PenStyle.DashLine))
            p.drawRect(QRectF(self.sam_drag[0], self.sam_drag[1]).normalized())
        elif self.sam_box:
            p.setPen(QPen(QColor('white'), 1.5, Qt.PenStyle.DashLine))
            p.drawRect(QRectF(self.tc(*self.sam_box[:2]), self.tc(*self.sam_box[2:])))
        for nx, ny, lb in self.sam_pts:
            c = SAM_POS if lb else SAM_NEG
            p.setPen(QPen(QColor('#111'), 2))
            p.setBrush(QBrush(c))
            p.drawEllipse(self.tc(nx, ny), 7, 7)

    def wheelEvent(self, e):
        pos = e.position()
        self.zoom_at(pos.x(), pos.y(),
                     1.15 if e.angleDelta().y() > 0 else 1 / 1.15)

    def mousePressEvent(self, e):
        pos = e.position()
        mx, my = pos.x(), pos.y()

        if self.ctrl_down or e.button() == Qt.MouseButton.MiddleButton:
            self.panning   = True
            self.pan_start = pos
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if self.mode == 'sam':
            if e.button() == Qt.MouseButton.LeftButton and self.pixmap:
                self.sam_drag = [pos, pos, False]
            elif e.button() == Qt.MouseButton.RightButton and self.sam_box:
                self.sam_pts.append((*self.tn(mx, my), 0))
                self.sam_changed.emit()
                self.update()
            return

        if self.mode == 'draw' and e.button() == Qt.MouseButton.LeftButton:
            nx, ny = self.tn(mx, my)
            if self.draw_pts:
                fp   = self.tc(*self.draw_pts[0])
                dist = ((mx - fp.x()) ** 2 + (my - fp.y()) ** 2) ** 0.5
                if dist < 10 and len(self.draw_pts) >= 3:
                    self.save_history()
                    self.shapes.append({'cls': self.draw_cls, 'pts': list(self.draw_pts)})
                    self.sel_idx  = len(self.shapes) - 1
                    self.draw_pts = []
                    self.modified = True
                    self.shapes_changed.emit()
                    self.update()
                    return
            self.draw_pts.append((nx, ny))
            self.update()
            return

        if self.mode == 'edit' and 0 <= self.sel_idx < len(self.shapes):
            s    = self.shapes[self.sel_idx]
            cpts = [self.tc(nx, ny) for nx, ny in s['pts']]

            for i, cp in enumerate(cpts):
                if ((mx - cp.x()) ** 2 + (my - cp.y()) ** 2) ** 0.5 < 10:
                    self.save_history()
                    self.dragging = True
                    self.drag_pt  = i
                    self.drag_off = pos - cp
                    return

            for i in range(len(cpts)):
                j  = (i + 1) % len(cpts)
                a, b = cpts[i], cpts[j]
                if self.dist_seg(mx, my, a.x(), a.y(), b.x(), b.y()) < 10:
                    nx, ny = self.tn(mx, my)
                    self.save_history()
                    s['pts'].insert(j, (nx, ny))
                    self.dragging  = True
                    self.drag_pt   = j
                    self.drag_off  = QPointF(0, 0)
                    self.hover_seg = -1
                    self.modified  = True
                    self.shapes_changed.emit()
                    self.update()
                    return

        if self.mode == 'select':
            for si in range(len(self.shapes) - 1, -1, -1):
                if self._point_in_poly(mx, my, self.shapes[si]['pts']):
                    self.sel_idx  = si
                    self.dragging = True
                    self.drag_pt  = -1
                    self.drag_off = pos
                    self.save_history()
                    self.shapes_changed.emit()
                    self.update()
                    return

    def mouseMoveEvent(self, e):
        pos    = e.position()
        mx, my = pos.x(), pos.y()

        if self.panning:
            d = pos - self.pan_start
            self.pan_x   += d.x()
            self.pan_y   += d.y()
            self.pan_start = pos
            self.update()
            return

        if self.mode == 'sam':
            if self.sam_drag:
                start = self.sam_drag[0]
                dx, dy = abs(mx - start.x()), abs(my - start.y())
                # 박스가 이미 있으면 클릭하다 끌린 것일 수 있어, 가로·세로 모두 크게 끌어야 새 박스로 본다
                moved = min(dx, dy) > SAM_REBOX_PX if self.sam_box else max(dx, dy) > 5
                self.sam_drag = [start, pos, moved]
                self.update()
            return

        if self.mode == 'draw':
            self.draw_cursor = pos
            if self.freehand:
                dx = mx - self.freehand_last.x()
                dy = my - self.freehand_last.y()
                if (dx * dx + dy * dy) ** 0.5 >= 10:
                    if len(self.draw_pts) == self.freehand_base and self.freehand_press_n:
                        self.draw_pts.append(self.freehand_press_n)
                    self.draw_pts.append(self.tn(mx, my))
                    self.freehand_last = pos
            self.update()
            return

        if self.mode == 'edit' and 0 <= self.sel_idx < len(self.shapes):
            s    = self.shapes[self.sel_idx]
            cpts = [self.tc(nx, ny) for nx, ny in s['pts']]
            fpt, fseg = -1, -1

            for i, cp in enumerate(cpts):
                if ((mx - cp.x()) ** 2 + (my - cp.y()) ** 2) ** 0.5 < 10:
                    fpt = i; break

            if fpt < 0:
                for i in range(len(cpts)):
                    j = (i + 1) % len(cpts)
                    a, b = cpts[i], cpts[j]
                    if self.dist_seg(mx, my, a.x(), a.y(), b.x(), b.y()) < 10:
                        fseg = i; break

            if fpt != self.hover_pt or fseg != self.hover_seg:
                self.hover_pt  = fpt
                self.hover_seg = fseg
                if not self.dragging:
                    self.update()

        if not self.dragging:
            return

        if self.mode == 'edit' and self.drag_pt >= 0:
            nx, ny = self.tn(mx - self.drag_off.x(), my - self.drag_off.y())
            self.shapes[self.sel_idx]['pts'][self.drag_pt] = (nx, ny)
            self.modified = True
            self.update()

        elif self.mode == 'select' and self.drag_pt == -1 and self.sel_idx >= 0:
            dx = (mx - self.drag_off.x()) / (self.orig_w * self.scale)
            dy = (my - self.drag_off.y()) / (self.orig_h * self.scale)
            s  = self.shapes[self.sel_idx]
            s['pts'] = [(x + dx, y + dy) for x, y in s['pts']]
            self.drag_off = pos
            self.modified = True
            self.update()

    def mouseReleaseEvent(self, e):
        if self.mode == 'sam' and self.sam_drag and e.button() == Qt.MouseButton.LeftButton:
            start, end, moved = self.sam_drag
            self.sam_drag = None
            if moved:
                self.sam_commit()   # 새 박스를 그리면 앞의 결과는 자동 확정
                x1, y1 = self.tn(min(start.x(), end.x()), min(start.y(), end.y()))
                x2, y2 = self.tn(max(start.x(), end.x()), max(start.y(), end.y()))
                self.sam_box = (max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2))
                self.sam_pts, self.sam_poly = [], None
                self.sam_changed.emit()
            elif self.sam_box:
                self.sam_pts.append((*self.tn(start.x(), start.y()), 1))   # 끌렸어도 처음 누른 자리
                self.sam_changed.emit()
            self.update()
            return
        was_dragging = self.dragging
        self.dragging = False
        self.drag_pt  = -1
        if self.panning:
            self.panning = False
            cursor = Qt.CursorShape.CrossCursor if self.mode in ('edit', 'draw', 'sam') else Qt.CursorShape.ArrowCursor
            self.setCursor(cursor)
        if was_dragging and self.modified:
            self.shapes_changed.emit()

    def leaveEvent(self, _):
        # release 없이 밖으로 나간 드래그도 수정으로 알린다
        if self.dragging and self.modified:
            self.shapes_changed.emit()
        self.dragging = self.panning = False
        self.hover_pt = self.hover_seg = -1
        self.update()

    def keyPressEvent(self, e):
        k = e.key()
        if self.mode == 'sam':
            if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.sam_commit()
                return
            if k == Qt.Key.Key_Escape:
                self.sam_reset()
                return
            if k == Qt.Key.Key_Backspace:
                if self.sam_pts:
                    self.sam_pts.pop()
                    self.sam_changed.emit()
                    self.update()
                return
            if k == Qt.Key.Key_F and not e.isAutoRepeat():
                self.sam_fill = not self.sam_fill
                self.update()
                return
        if k == Qt.Key.Key_Escape:
            if self.draw_pts:
                self.draw_pts = []
                self.update()
            return
        if k == Qt.Key.Key_Backspace:
            if self.mode == 'draw' and self.draw_pts:
                self.draw_pts.pop()
                self.update()
            return
        if k == Qt.Key.Key_Control:
            self.ctrl_down = True
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif k == Qt.Key.Key_F and self.mode == 'draw' and not self.freehand and not e.isAutoRepeat():
            self.freehand = True
            self.freehand_last = self.draw_cursor
            self.freehand_press_n = self.tn(self.draw_cursor.x(), self.draw_cursor.y())
            self.freehand_base = len(self.draw_pts)
        elif k == Qt.Key.Key_Delete:
            if self.mode == 'select' and 0 <= self.sel_idx < len(self.shapes):
                self.save_history()
                self.shapes.pop(self.sel_idx)
                if self.shapes:
                    self.sel_idx = min(self.sel_idx, len(self.shapes) - 1)
                else:
                    self.sel_idx = -1
                self.modified = True
                self.shapes_changed.emit()
                self.update()
        elif k == Qt.Key.Key_X:
            if self.mode == 'edit' and self.sel_idx >= 0 and self.hover_pt >= 0:
                s = self.shapes[self.sel_idx]
                if len(s['pts']) > 3:
                    self.save_history()
                    s['pts'].pop(self.hover_pt)
                    self.hover_pt = -1
                    self.drag_pt = -1
                    self.dragging = False
                    self.modified = True
                    self.shapes_changed.emit()
                    self.update()
        elif k == Qt.Key.Key_Z and (e.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self.undo()
        elif k in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_at(self.width() / 2, self.height() / 2, 1.25)
        elif k == Qt.Key.Key_Minus:
            self.zoom_at(self.width() / 2, self.height() / 2, 0.8)
        elif k == Qt.Key.Key_0:
            self.fit_view()

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key.Key_Control:
            self.ctrl_down = False
            cursor = Qt.CursorShape.CrossCursor if self.mode in ('edit', 'draw', 'sam') else Qt.CursorShape.ArrowCursor
            self.setCursor(cursor)
        elif e.key() == Qt.Key.Key_F and self.freehand and not e.isAutoRepeat():
            self.freehand = False
            self.freehand_press_n = None
            self.update()

    def save_history(self):
        self.history.append(copy.deepcopy(self.shapes))
        if len(self.history) > 50:
            self.history.pop(0)

    def undo(self):
        if len(self.history) < 2:
            return
        self.history.pop()
        self.shapes = copy.deepcopy(self.history[-1])
        self.modified = True
        self.shapes_changed.emit()
        self.update()

    def _shape_color(self, si, shape):
        source = shape.get('source')
        if source is None:
            return COLORS[si % len(COLORS)]
        if source not in self._source_color_map:
            idx = len(self._source_color_map)
            self._source_color_map[source] = COLORS[idx % len(COLORS)]
        return self._source_color_map[source]

    def fit_to_crop_box(self, box):
        if not self.pixmap or not box or all(v == 0 for v in box):
            self.fit_view()
            return
        w, h = self.width(), self.height()
        cx1 = self.orig_w * box[0] / 100
        cy1 = self.orig_h * box[1] / 100
        cx2 = self.orig_w * box[2] / 100
        cy2 = self.orig_h * box[3] / 100
        cw  = max(cx2 - cx1, 1)
        ch  = max(cy2 - cy1, 1)
        self.scale = min(w / cw, h / ch)
        self.pan_x = w / 2 - (cx1 + cw / 2) * self.scale
        self.pan_y = h / 2 - (cy1 + ch / 2) * self.scale
        self.update()

    def set_crop_box(self, box):
        self.crop_box = box
        self.update()

    def set_show_crop_box(self, visible):
        self.show_crop_box = visible
        self.update()

    def set_show_shapes(self, visible):
        self.show_shapes = visible
        self.update()

    def set_mode(self, m):
        if self.mode == 'draw' and m != 'draw':
            self.draw_pts = []
        if m != 'sam' and not self.sam_commit():
            self.sam_reset()
        self.mode = m
        self.hover_pt = self.hover_seg = -1
        if m in ('edit', 'draw', 'sam'):
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def _point_in_poly(self, mx, my, pts):
        inside, n = False, len(pts)
        for i in range(n):
            j  = (i - 1) % n
            xi, yi = self.tc(*pts[i]).x(), self.tc(*pts[i]).y()
            xj, yj = self.tc(*pts[j]).x(), self.tc(*pts[j]).y()
            if ((yi > my) != (yj > my)) and mx < (xj - xi) * (my - yi) / (yj - yi) + xi:
                inside = not inside
        return inside
