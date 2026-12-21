# visionforge/main_window.py
import copy
import cv2
import numpy as np
import shutil
from datetime import date
from pathlib import Path

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QListWidget, QListWidgetItem, QPushButton, QComboBox,
    QLabel, QFileDialog, QStatusBar, QSizePolicy, QMessageBox,
    QProgressBar, QMenu, QDialog, QScrollArea, QInputDialog, QLineEdit,
    QFormLayout, QDialogButtonBox,
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import (
    QIcon, QPalette, QColor, QShortcut, QKeySequence, QImage, QPixmap,
)

from utils import (
    load_config, parse_txt, to_txt_content, is_undetected,
    collect_delete_targets, workspace_paths, to_crop_shapes,
    load_meta, save_meta, imread, imwrite, save_config, class_names, app_path,
    APP_DIR, IMG_EXTS,
)
from canvas_widget import ImageCanvas
from infer_worker import InferWorker
from sam_helper import SamHelper, SamDownload, SAM_URL


class ExportPreviewDialog(QDialog):
    def __init__(self, sample_pairs, cfg, total_count, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Export 미리보기')
        self.resize(920, 440)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        class_name = cfg.get('class_name') or cfg.get('name', '')
        info = QLabel(
            f'<b>{class_name}</b> — 총 <b>{total_count}</b>개 export 예정. '
            f'샘플 crop 결과를 확인하세요.'
        )
        info.setStyleSheet('font-size:12px;padding:4px')
        layout.addWidget(info)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedHeight(330)

        container = QWidget()
        hbox = QHBoxLayout(container)
        hbox.setSpacing(10)

        crop_box = cfg.get('crop_box', [0, 0, 0, 0])

        for img_path, shapes in sample_pairs:
            img = imread(img_path)
            if img is None:
                continue
            orig_h, orig_w = img.shape[:2]

            if not all(v == 0 for v in crop_box):
                cx1 = max(0, int(orig_w * crop_box[0] / 100))
                cy1 = max(0, int(orig_h * crop_box[1] / 100))
                cx2 = min(orig_w, int(orig_w * crop_box[2] / 100))
                cy2 = min(orig_h, int(orig_h * crop_box[3] / 100))
                cropped = img[cy1:cy2, cx1:cx2].copy()
            else:
                cropped = img.copy()

            crop_h, crop_w = cropped.shape[:2]
            crop_shapes = to_crop_shapes(shapes, orig_w, orig_h, crop_box)

            for s in crop_shapes:
                pts_px = np.array(
                    [(int(x * crop_w), int(y * crop_h)) for x, y in s['pts']],
                    dtype=np.int32,
                ).reshape((-1, 1, 2))
                cv2.polylines(cropped, [pts_px], True, (0, 220, 110), 2)

            thumb_h = 290
            scale   = thumb_h / max(crop_h, 1)
            thumb_w = max(1, int(crop_w * scale))
            thumb   = cv2.resize(cropped, (thumb_w, thumb_h))
            rgb     = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)

            qimg = QImage(rgb.data, thumb_w, thumb_h, thumb_w * 3, QImage.Format.Format_RGB888)
            pix  = QPixmap.fromImage(qimg)

            vbox     = QVBoxLayout()
            img_lbl  = QLabel(); img_lbl.setPixmap(pix)
            name_lbl = QLabel(img_path.name)
            name_lbl.setStyleSheet('font-size:9px;color:#888')
            name_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            vbox.addWidget(img_lbl)
            vbox.addWidget(name_lbl)
            w = QWidget(); w.setLayout(vbox)
            hbox.addWidget(w)

        hbox.addStretch()
        scroll.setWidget(container)
        layout.addWidget(scroll)

        btn_row    = QHBoxLayout()
        btn_cancel = QPushButton('취소')
        btn_ok     = QPushButton(f'▶ Export 진행 ({total_count}개)')
        btn_ok.setStyleSheet(
            'background:#0c1e28;color:#40aabb;border:1px solid #16607a;padding:6px 14px'
        )
        btn_cancel.clicked.connect(self.reject)
        btn_ok.clicked.connect(self.accept)
        btn_row.addStretch()
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_ok)
        layout.addLayout(btn_row)


class NewLabelSetDialog(QDialog):
    """모델 없이 SAM/손으로 칠할 새 라벨 세트. 이름은 학습데이터 폴더 이름이 된다."""

    def __init__(self, existing_names, parent=None):
        super().__init__(parent)
        self.setWindowTitle('새 라벨 세트 만들기')
        self.existing = set(existing_names)
        self.result_cfg = None
        form = QFormLayout(self)
        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText('예: loin  (dataset/<이름>/ 으로 내보냄)')
        self.ed_classes = QLineEdit()
        self.ed_classes.setPlaceholderText('예: 지방, 살코기  (쉼표로 구분, 나중에 추가 가능)')
        form.addRow('이름', self.ed_name)
        form.addRow('클래스', self.ed_classes)
        note = QLabel('자르기 영역·학습 크기 없이 원본 그대로 내보냅니다.')
        note.setStyleSheet('color:#888;font-size:11px')
        form.addRow(note)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.button(QDialogButtonBox.StandardButton.Ok).setText('만들기')
        btns.accepted.connect(self._check)
        btns.rejected.connect(self.reject)
        form.addRow(btns)
        self.resize(420, 0)

    def _check(self):
        cfg = make_label_set(self.ed_name.text(), self.ed_classes.text(), self.existing)
        if isinstance(cfg, str):
            QMessageBox.warning(self, '확인', cfg)
            return
        self.result_cfg = cfg
        self.accept()


def make_label_set(name, classes_text, existing):
    """새 라벨 세트 설정을 만든다. 입력이 잘못됐으면 안내 문장(str)을 돌려준다."""
    name = name.strip()
    classes = [c.strip() for c in classes_text.replace('，', ',').split(',') if c.strip()]
    if not name or any(ch in '\\/:*?"<>|' for ch in name) or name in ('.', '..'):
        return '폴더 이름으로 쓸 수 있는 이름을 넣어 주세요.'
    # 내보내기 폴더가 class_name 이고 Windows 폴더는 대소문자를 가리지 않는다
    if name.lower() in {e.lower() for e in existing}:
        return f'"{name}" 은(는) 이미 있는 세트 이름·폴더 이름과 겹칩니다.'
    if not classes:
        return '클래스를 하나 이상 넣어 주세요.'
    if len(set(classes)) != len(classes):
        return '같은 클래스 이름이 두 번 들어갔습니다.'
    return {'name': name, 'class_name': name, 'classes': classes,
            'crop_box': [0, 0, 0, 0], 'train_size': [0, 0]}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('VisionForge Studio')
        icon_path = APP_DIR / 'icon.png'
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.resize(1400, 820)

        self.config        = load_config()
        self.models_cfg    = self.config.get('yolov11_models', [])
        self.workspace_dir = app_path(self.config.get('workspace_dir', 'workspace'))
        self.dataset_dir   = app_path(self.config.get('dataset_dir',  'dataset'))
        self.weights_dir   = app_path(self.config.get('weights_dir',  'weights'))
        self.test_mode     = False
        self.image_dir     = None
        self.file_list     = []
        self.cur_idx       = -1
        self.shapes_cache        = {}
        self.modified_set        = set()
        self.session_modified_set = set()
        self.infer_worker  = None
        self.sam = SamHelper(self.weights_dir)
        self.sam_dl = None   # 받는 중일 때만 SamDownload
        self.infer_txt0 = {}   # 추론을 맡길 때의 txt 내용 (기다리는 동안 저장했는지 비교)
        self.infer_pending = 0   # 제출했지만 결과(완료/오류)가 아직 안 온 작업 수
        self.infer_last_device = 'unknown'
        self.infer_stop_msg    = None
        self.batch_infer_queue = []
        self.batch_infer_cfg   = None
        self.batch_infer_total = 0
        self.batch_infer_done  = 0
        self.batch_infer_miss  = 0
        self.batch_infer_fail  = []
        self.sort_by_undetected = False
        self.sort_by_modified   = False
        self.show_crop_box = False

        self._build_ui()
        self._apply_dark_palette()
        self._move_to_screen_center()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # ── 왼쪽: 파일 목록 ────────────────────────────────────────────
        left = QWidget()
        left.setFixedWidth(220)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 4, 0)
        lv.setSpacing(4)

        open_row = QHBoxLayout()
        open_row.setSpacing(4)
        self.btn_open = QPushButton('📂 폴더 열기')
        self.btn_open.setFixedHeight(28)
        self.btn_open.clicked.connect(self.open_folder)
        self.btn_test_mode = QPushButton('🧪 테스트')
        self.btn_test_mode.setCheckable(True)
        self.btn_test_mode.setFixedHeight(28)
        self.btn_test_mode.clicked.connect(self._toggle_test_mode)
        self.btn_refresh = QPushButton('🔄')
        self.btn_refresh.setFixedSize(28, 28)
        self.btn_refresh.setToolTip('폴더 새로고침')
        self.btn_refresh.clicked.connect(self._refresh_folder)
        open_row.addWidget(self.btn_open)
        open_row.addWidget(self.btn_test_mode)
        open_row.addWidget(self.btn_refresh)
        lv.addLayout(open_row)

        self.lbl_folder = QLabel('폴더 없음')
        self.lbl_folder.setStyleSheet('color:#666;font-size:10px;padding:2px 0')
        self.lbl_folder.setWordWrap(False)
        self.lbl_folder.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        lv.addWidget(self.lbl_folder)

        # 필터 탭: 전체 / 미탐지 / 수정됨
        _TAB_ON  = 'background:#1a3a5c;color:#64b5f6;border:1px solid #2a5a8c;padding:3px 4px;font-size:11px'
        _TAB_OFF = 'background:#252525;color:#888;border:1px solid #444;padding:3px 4px;font-size:11px'
        filter_row = QHBoxLayout()
        filter_row.setSpacing(3)
        self.btn_tab_all = QPushButton('전체')
        self.btn_tab_all.setCheckable(True)
        self.btn_tab_all.setChecked(True)
        self.btn_tab_all.setStyleSheet(_TAB_ON)
        self.btn_tab_all.clicked.connect(lambda: self._set_filter('all'))
        self.btn_sort = QPushButton('❌ 미탐지')
        self.btn_sort.setCheckable(True)
        self.btn_sort.setStyleSheet(_TAB_OFF)
        self.btn_sort.clicked.connect(lambda: self._set_filter('undetected'))
        self.btn_sort_modified = QPushButton('✏️ 수정됨')
        self.btn_sort_modified.setCheckable(True)
        self.btn_sort_modified.setStyleSheet(_TAB_OFF)
        self.btn_sort_modified.clicked.connect(lambda: self._set_filter('modified'))
        filter_row.addWidget(self.btn_tab_all)
        filter_row.addWidget(self.btn_sort)
        filter_row.addWidget(self.btn_sort_modified)
        lv.addLayout(filter_row)

        self.lbl_img_count = QLabel('총 0장')
        self.lbl_img_count.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.lbl_img_count.setStyleSheet('color:#888;font-size:10px')
        lv.addWidget(self.lbl_img_count)

        self.file_lw = QListWidget()
        self.file_lw.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.file_lw.currentRowChanged.connect(self._on_file_select)
        self.file_lw.itemClicked.connect(
            lambda item: self._on_file_select(self.file_lw.row(item))
        )
        self.file_lw.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.file_lw.customContextMenuRequested.connect(self._file_list_context_menu)
        lv.addWidget(self.file_lw)
        splitter.addWidget(left)

        # ── 중앙: 캔버스 ────────────────────────────────────────────────
        self.canvas = ImageCanvas()
        self.canvas.shapes_changed.connect(self._refresh_shape_list)
        self.canvas.sam_changed.connect(self._on_sam_changed)
        splitter.addWidget(self.canvas)

        # ── 오른쪽: 컨트롤 ─────────────────────────────────────────────
        right = QWidget()
        right.setFixedWidth(240)
        rv = QVBoxLayout(right)
        rv.setContentsMargins(4, 0, 0, 0)
        rv.setSpacing(4)

        _S_INF  = 'background:#112038;color:#5599dd;border:1px solid #1e4e90;padding:3px'
        _S_INF2 = 'background:#0c1a30;color:#70b0f0;border:1px solid #1e4e90;padding:3px'
        _S_STOP = 'background:#200e0e;color:#dd6655;border:1px solid #7a2e2e;padding:3px'
        _S_SAVE = 'background:#0e2016;color:#55b055;border:1px solid #2a5e2a;padding:3px'
        _S_DEL  = 'background:#200e0e;color:#c05050;border:1px solid #6a2a2a;padding:3px'
        _S_EXP  = 'background:#0c1e28;color:#40aabb;border:1px solid #16607a;padding:3px'

        self.lbl_file = QLabel('파일 없음')
        self.lbl_file.setWordWrap(True)
        self.lbl_file.setStyleSheet('color:#aaa;font-size:11px')
        rv.addWidget(self.lbl_file)

        rv.addWidget(self._sep())

        # ── 추론 ──
        rv.addWidget(self._section_label('추론'))
        self.label_combo = QComboBox()
        for m in self.models_cfg:
            self.label_combo.addItem(m['name'])
        self.label_combo.currentIndexChanged.connect(self._on_model_changed)
        rv.addWidget(self.label_combo)
        btn_new_set = QPushButton('＋ 새 라벨 세트')
        btn_new_set.setFixedHeight(26)
        btn_new_set.setToolTip('모델 없이 SAM으로 칠할 새 라벨 종류를 만듭니다')
        btn_new_set.clicked.connect(self._new_label_set)
        rv.addWidget(btn_new_set)

        self.btn_infer = QPushButton('▶ 추론 실행')
        self.btn_infer.setStyleSheet(_S_INF)
        self.btn_infer.setFixedHeight(30)
        self.btn_infer.clicked.connect(self.run_inference)
        rv.addWidget(self.btn_infer)

        self.btn_infer_all = QPushButton('▶▶ 폴더 전체 추론')
        self.btn_infer_all.setStyleSheet(_S_INF2)
        self.btn_infer_all.setFixedHeight(30)
        self.btn_infer_all.clicked.connect(self.run_inference_all)
        rv.addWidget(self.btn_infer_all)

        self.btn_stop = QPushButton('■ 추론 중단')
        self.btn_stop.setStyleSheet(_S_STOP)
        self.btn_stop.setFixedHeight(30)
        self.btn_stop.clicked.connect(self.stop_inference)
        self.btn_stop.setVisible(False)   # 추론 중에만 '폴더 전체 추론' 자리에 보인다
        rv.addWidget(self.btn_stop)

        rv.addWidget(self._sep())

        # ── 보기 ──
        rv.addWidget(self._section_label('보기'))
        overlay_row = QHBoxLayout()
        overlay_row.setSpacing(4)
        self.btn_crop_box = QPushButton('📐 crop_box (C)')
        self.btn_crop_box.setCheckable(True)
        self.btn_crop_box.setChecked(False)
        self.btn_crop_box.setFixedHeight(28)
        self.btn_crop_box.clicked.connect(self._toggle_crop_box)
        self.btn_show_shapes = QPushButton('👁 오버레이 (H)')
        self.btn_show_shapes.setCheckable(True)
        self.btn_show_shapes.setChecked(True)
        self.btn_show_shapes.setFixedHeight(28)
        self.btn_show_shapes.setStyleSheet(
            'background:#1a3010;color:#88cc66;border:1px solid #4a7a2a;padding:3px'
        )
        self.btn_show_shapes.clicked.connect(self._toggle_show_shapes)
        overlay_row.addWidget(self.btn_crop_box)
        overlay_row.addWidget(self.btn_show_shapes)
        rv.addLayout(overlay_row)

        rv.addWidget(self._sep())

        # ── 편집 모드 ──
        rv.addWidget(self._section_label('편집 모드'))
        self.btn_sel  = QPushButton('선택 (1)')
        self.btn_edit = QPushButton('편집 (2)')
        self.btn_draw = QPushButton('폴리곤 (3)')
        self.btn_sam  = QPushButton('SAM 박스 (4)')
        self.btn_sam.setToolTip('박스를 드래그하면 SAM이 외곽선을 잡습니다')
        # 1 2 / 3 4 순서로 두 줄
        for pair in ((self.btn_sel, self.btn_edit), (self.btn_draw, self.btn_sam)):
            row = QHBoxLayout()
            row.setSpacing(4)
            for b in pair:
                b.setCheckable(True)
                b.setFixedHeight(30)
                row.addWidget(b)
            rv.addLayout(row)
        self.btn_sel.setChecked(True)
        self.btn_sel.clicked.connect(lambda: self._set_mode('select'))
        self.btn_edit.clicked.connect(lambda: self._set_mode('edit'))
        self.btn_draw.clicked.connect(lambda: self._set_mode('draw'))
        self.btn_sam.clicked.connect(lambda: self._set_mode('sam'))

        cls_row = QHBoxLayout()
        cls_row.setSpacing(4)
        cls_row.addWidget(QLabel('클래스:'))
        self.draw_cls_combo = QComboBox()
        self.draw_cls_combo.currentIndexChanged.connect(self._on_draw_cls_changed)
        cls_row.addWidget(self.draw_cls_combo, 1)
        btn_add_cls = QPushButton('＋')
        btn_add_cls.setFixedSize(28, 26)
        btn_add_cls.setToolTip('이 라벨 세트에 클래스 추가')
        btn_add_cls.clicked.connect(self._add_class)
        cls_row.addWidget(btn_add_cls)
        self.draw_cls_widget = QWidget()
        self.draw_cls_widget.setLayout(cls_row)
        rv.addWidget(self.draw_cls_widget)

        self.shape_lw = QListWidget()
        self.shape_lw.setMaximumHeight(120)
        self.shape_lw.currentRowChanged.connect(self._on_shape_select)
        self.shape_lw.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.shape_lw.customContextMenuRequested.connect(self._shape_list_context_menu)
        rv.addWidget(self.shape_lw)

        edit_row = QHBoxLayout()
        edit_row.setSpacing(4)
        btn_undo  = QPushButton('↩ 되돌리기')
        btn_reset = QPushButton('⊞ 화면 맞춤')
        btn_undo.setFixedHeight(28)
        btn_reset.setFixedHeight(28)
        btn_undo.clicked.connect(self.canvas.undo)
        btn_reset.clicked.connect(self.canvas.fit_view)
        edit_row.addWidget(btn_undo)
        edit_row.addWidget(btn_reset)
        rv.addLayout(edit_row)

        rv.addWidget(self._sep())

        # ── 탐색 ──
        nav = QHBoxLayout()
        nav.setSpacing(4)
        btn_prev = QPushButton('◀ 이전 (A)')
        btn_next = QPushButton('다음 (D) ▶')
        btn_prev.setFixedHeight(28)
        btn_next.setFixedHeight(28)
        btn_prev.clicked.connect(lambda: self.navigate(-1))
        btn_next.clicked.connect(lambda: self.navigate(1))
        nav.addWidget(btn_prev)
        nav.addWidget(btn_next)
        rv.addLayout(nav)

        rv.addStretch()

        rv.addWidget(self._sep())

        # ── 저장·관리 (하단) ──
        rv.addWidget(self._section_label('저장·관리'))

        save_row = QHBoxLayout()
        save_row.setSpacing(4)
        btn_save = QPushButton('💾 현재 저장')
        btn_save.setStyleSheet(_S_SAVE)
        btn_save.setFixedHeight(30)
        btn_save.clicked.connect(self.save_current)
        btn_save_all = QPushButton('💾 전체 저장')
        btn_save_all.setStyleSheet(_S_SAVE)
        btn_save_all.setFixedHeight(30)
        btn_save_all.clicked.connect(self.save_all)
        save_row.addWidget(btn_save)
        save_row.addWidget(btn_save_all)
        rv.addLayout(save_row)

        self.btn_export = QPushButton('📦 학습데이터 만들기')
        self.btn_export.setStyleSheet(_S_EXP)
        self.btn_export.setFixedHeight(30)
        self.btn_export.clicked.connect(self.export_session)
        rv.addWidget(self.btn_export)

        rv.addWidget(self._sep())

        # ── 단축키 안내 (지금 모드 것만) ──
        self.hint = QLabel()
        self.hint.setTextFormat(Qt.TextFormat.RichText)
        self.hint.setWordWrap(True)
        rv.addWidget(self.hint)
        self._update_hint('select')

        rv.addWidget(self._sep())
        self.btn_delete = QPushButton('🗑 이미지 삭제')
        self.btn_delete.setStyleSheet(_S_DEL + ';font-size:11px')
        self.btn_delete.setFixedHeight(24)
        self.btn_delete.clicked.connect(self.delete_current)
        rv.addWidget(self.btn_delete)

        splitter.addWidget(right)
        splitter.setSizes([220, 940, 240])

        self.setStatusBar(QStatusBar())

        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat('%v / %m (%p%)')
        self.progress_bar.setFixedHeight(16)
        self.statusBar().addPermanentWidget(self.progress_bar, 1)
        self.progress_bar.setVisible(False)

        # 받는 동안 추론도 돌릴 수 있어 추론 진행 막대와 따로 둔다
        self.sam_bar = QProgressBar()
        self.sam_bar.setFormat('SAM 모델 받는 중 %p%')
        self.sam_bar.setFixedHeight(16)
        self.statusBar().addPermanentWidget(self.sam_bar, 1)
        self.sam_bar.setVisible(False)

        QShortcut(QKeySequence('Ctrl+S'), self, self.save_current)
        QShortcut(QKeySequence('S'),      self, self.save_current)
        QShortcut(QKeySequence('A'),      self, lambda: self._navigate_safe(-1))
        QShortcut(QKeySequence('D'),      self, lambda: self._navigate_safe(1))
        QShortcut(QKeySequence('Left'),   self, lambda: self._navigate_safe(-1))
        QShortcut(QKeySequence('Right'),  self, lambda: self._navigate_safe(1))
        QShortcut(QKeySequence('1'),      self, lambda: self._set_mode('select'))
        QShortcut(QKeySequence('2'),      self, lambda: self._set_mode('edit'))
        QShortcut(QKeySequence('3'),      self, lambda: self._set_mode('draw'))
        QShortcut(QKeySequence('4'),      self, lambda: self._set_mode('sam'))
        QShortcut(QKeySequence('H'),      self, self._hotkey_toggle_shapes)
        QShortcut(QKeySequence('C'),      self, self._hotkey_toggle_crop_box)
        self._set_mode('select')
        self._update_draw_cls_ui()

    # ── 파일 목록 컨텍스트 메뉴 ─────────────────────────────────────────

    def _file_list_context_menu(self, pos):
        selected = self.file_lw.selectedItems()
        if not selected:
            return
        menu = QMenu(self)
        infer_action  = menu.addAction(f'선택 항목 추론 ({len(selected)}개)')
        infer_action.setEnabled(not self.infer_busy)
        export_action = menu.addAction(f'선택 항목 학습데이터 만들기 ({len(selected)}개)')
        export_action.setEnabled(self.btn_export.isEnabled())
        delete_action = menu.addAction(f'선택 항목 삭제 ({len(selected)}개)')
        result = menu.exec(self.file_lw.mapToGlobal(pos))
        if result == infer_action:
            self.run_inference_selected()
        elif result == export_action:
            self.export_selected()
        elif result == delete_action:
            self.delete_selected()

    def delete_selected(self):
        if self.infer_busy:
            return
        selected_rows = sorted(
            [self.file_lw.row(item) for item in self.file_lw.selectedItems()],
            reverse=True,
        )
        if not selected_rows:
            return
        count = len(selected_rows)
        reply = QMessageBox.question(
            self, '삭제 확인',
            f'{count}개 이미지 및 관련 파일을 모두 삭제합니다.\n계속할까요?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        first_remaining = selected_rows[-1]
        failed = []
        for row in selected_rows:
            img_path = self.file_list[row]
            for target in [t for t in collect_delete_targets(img_path) if t.exists()]:
                try:
                    target.unlink()
                except OSError as e:
                    failed.append(f'{target.name}: {e.strerror}')
            self.shapes_cache.pop(img_path, None)
            self.modified_set.discard(img_path)
            self.session_modified_set.discard(img_path)
            self.file_list.pop(row)
            self.file_lw.blockSignals(True)
            self.file_lw.takeItem(row)
            self.file_lw.blockSignals(False)

        if failed:
            QMessageBox.warning(self, '삭제 오류',
                                '일부 파일 삭제에 실패했습니다:\n' + '\n'.join(failed))

        if not self.file_list:
            self.cur_idx = -1
            self.canvas.clear_state()
            self.lbl_file.setText('이미지 없음')
            self.shape_lw.clear()
            self.lbl_img_count.setText('총 0장')
            self.statusBar().showMessage(f'삭제 완료: {count}개 | 이미지 없음')
            return

        self._renumber_list()
        self.lbl_img_count.setText(f'총 {len(self.file_list)}장')
        next_row = min(first_remaining, len(self.file_list) - 1)
        self.cur_idx = -1
        self.file_lw.setCurrentRow(next_row)
        self.statusBar().showMessage(f'삭제 완료: {count}개')

    # ── UI 헬퍼 ─────────────────────────────────────────────────────────

    def _sep(self):
        w = QWidget(); w.setFixedHeight(1)
        w.setStyleSheet('background:#444')
        return w

    def _renumber_list(self):
        w = len(str(len(self.file_list)))
        for i in range(self.file_lw.count()):
            item = self.file_lw.item(i)
            if item:
                text = item.text()
                dot = text.find('. ')
                rest = text[dot + 2:] if dot >= 0 else text
                item.setText(f'{i+1:{w}}. {rest}')

    def _section_label(self, text):
        lbl = QLabel(text)
        lbl.setStyleSheet('color:#888;font-size:10px;padding:4px 0 1px')
        return lbl

    _HINTS = {
        'select': ('선택 (1)', '클릭: 도형 선택 &nbsp;|&nbsp; Delete: 도형 삭제'),
        'edit':   ('편집 (2)', '드래그: 점 이동 &nbsp;|&nbsp; X: 점 삭제<br>선분 클릭: 점 삽입'),
        'draw':   ('폴리곤 (3)', '클릭: 꼭짓점 추가 &nbsp;|&nbsp; F+드래그: 자유형<br>'
                                 '첫 점 근처 클릭: 완성<br>Backspace: 점 취소 &nbsp;|&nbsp; Esc: 취소'),
        'sam':    ('SAM 박스 (4)', '드래그: 박스 &nbsp;|&nbsp; 좌클릭: 포함 &nbsp;|&nbsp; 우클릭: 제외<br>'
                                  '다음 박스·이동·저장 시 자동 확정<br>'
                                  'Esc: 버림 &nbsp;|&nbsp; Backspace: 점 취소 &nbsp;|&nbsp; F: 채우기'),
    }

    def _update_hint(self, m):
        title, body = self._HINTS[m]
        self.hint.setText(
            '<span style="color:#9a9a9a;font-size:12px">'
            f'<b style="color:#ffb74d">{title}</b><br>{body}<br><br>'
            '<b style="color:#c8c8c8">공통</b><br>'
            '1~4 모드 &nbsp;|&nbsp; S 저장 &nbsp;|&nbsp; A/D 이동<br>'
            'H 오버레이 &nbsp;|&nbsp; C crop_box &nbsp;|&nbsp; Ctrl+Z 되돌리기<br>'
            '휠 줌 &nbsp;|&nbsp; Ctrl+드래그 화면이동</span>')

    def _set_mode(self, m):
        _ON = 'background:#5c3a00;color:#ffb74d;border:1px solid #ffb74d;padding:4px'
        self.canvas.set_mode(m)
        for btn, mode in ((self.btn_sel, 'select'), (self.btn_edit, 'edit'),
                          (self.btn_draw, 'draw'), (self.btn_sam, 'sam')):
            btn.setChecked(mode == m)
            btn.setStyleSheet(_ON if mode == m else '')
        self._update_hint(m)
        if m == 'sam':
            if self.sam.available():
                self.statusBar().showMessage('SAM: 칠할 영역을 박스로 드래그하세요')
            else:
                self._ask_sam_download()
            self.canvas.setFocus()

    def _ask_sam_download(self):
        if self.sam_dl:
            return
        reply = QMessageBox.question(
            self, 'SAM 모델 받기',
            'SAM 모델이 없습니다. 인터넷에서 받을까요? (약 155MB, 한 번만)\n\n'
            f'저장 위치: {self.sam.weight}')
        if reply != QMessageBox.StandardButton.Yes:
            self.statusBar().showMessage('SAM 모델이 없습니다 — 4번을 다시 누르면 받을 수 있습니다')
            return
        self.sam_dl = SamDownload(self.sam.weight)
        self.sam_dl.progress.connect(self.sam_bar.setValue)
        self.sam_dl.done.connect(self._on_sam_downloaded)
        self.sam_bar.setValue(0)
        self.sam_bar.setVisible(True)
        self.sam_dl.start()

    def _on_sam_downloaded(self, err):
        self.sam_dl.wait()
        self.sam_dl = None
        self.sam_bar.setVisible(False)
        if err:
            box = QMessageBox(QMessageBox.Icon.Warning, 'SAM 모델 받기 실패',
                              f'SAM 모델을 받지 못했습니다: {err}\n\n'
                              '4번을 누르면 다시 받습니다. 인터넷이 안 되는 PC라면 다른 PC에서 받아 넣어 주세요.\n'
                              f'주소: {SAM_URL}\n넣을 곳: {self.sam.weight}', parent=self)
            box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            box.exec()
            return
        self.statusBar().showMessage('SAM 모델을 받았습니다 — 칠할 영역을 박스로 드래그하세요')
        self._on_sam_changed()   # 받는 동안 그려 둔 박스가 있으면 바로 칠한다

    def _move_to_screen_center(self):
        screen = self.screen()
        if screen is None:
            screen = QApplication.primaryScreen()
        if screen is None:
            return
        frame = self.frameGeometry()
        frame.moveCenter(screen.availableGeometry().center())
        self.move(frame.topLeft())

    def _set_file_item_text(self, idx, prefix):
        if 0 <= idx < len(self.file_list):
            item = self.file_lw.item(idx)
            if item:
                w = len(str(len(self.file_list)))
                item.setText(f'{idx+1:{w}}. {prefix}{self.file_list[idx].name}')

    # ── 저장 ─────────────────────────────────────────────────────────────

    def _save_shapes_for_index(self, idx, shapes):
        img_path = self.file_list[idx]
        img_path.with_suffix('.txt').write_text(to_txt_content(shapes), encoding='utf-8')
        if self.test_mode:
            save_meta(img_path, shapes)
        self.shapes_cache[img_path] = copy.deepcopy(shapes)
        self.modified_set.discard(img_path)
        self.session_modified_set.add(img_path)
        self._set_file_item_text(idx, '✏️ ' if shapes else '❌ ')

    def _confirm_discard_unsaved(self) -> bool:
        """작업 폴더를 바꾸기 전 미저장 편집 확인. 계속해도 되면 True."""
        self._sync_canvas_to_cache()
        if not self.modified_set:
            return True
        reply = QMessageBox.question(
            self, '저장 확인',
            f'저장하지 않은 변경이 {len(self.modified_set)}개 있습니다.\n'
            '저장하고 계속하려면 Save를 클릭하세요.',
            QMessageBox.StandardButton.Save |
            QMessageBox.StandardButton.Discard |
            QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if reply == QMessageBox.StandardButton.Save:
            self.save_all()
            return not self.modified_set
        return reply == QMessageBox.StandardButton.Discard

    # ── 모델 선택 ────────────────────────────────────────────────────────

    def _selected_model_cfg(self):
        name = self.label_combo.currentText()
        return next((m for m in self.models_cfg if m['name'] == name), None)

    # ── 추론 컨트롤 ──────────────────────────────────────────────────────

    def _set_inference_controls(self, running, batch=False):
        self.btn_infer.setEnabled(not running)
        self.btn_infer_all.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.btn_stop.setVisible(running)
        self.btn_infer_all.setVisible(not running)
        self.btn_open.setEnabled(not running)
        self.label_combo.setEnabled(not running)
        self.btn_delete.setEnabled(not running)
        if running and batch:
            self.btn_infer_all.setText('전체 추론 중...')
            self.btn_infer.setText('▶ 추론 실행')
            self.progress_bar.setMaximum(self.batch_infer_total)
            self.progress_bar.setValue(0)
            self.progress_bar.setVisible(True)
        elif running:
            self.btn_infer.setText('추론 중...')
            self.btn_infer_all.setText('▶▶ 폴더 전체 추론')
        else:
            self.btn_infer.setText('▶ 추론 실행')
            if self.test_mode:
                self.btn_infer_all.setText('▶▶ 전체 재추론 (테스트)')
            else:
                self.btn_infer_all.setText('▶▶ 폴더 전체 추론')
            self.progress_bar.setVisible(False)

    def _ensure_infer_worker(self):
        if self.infer_worker and self.infer_worker.isRunning():
            return
        self.infer_worker = InferWorker(self.weights_dir)
        self.infer_worker.finished.connect(self._on_infer_done)
        self.infer_worker.error.connect(self._on_infer_error)
        self.infer_worker.start()

    @property
    def infer_busy(self):
        return self.infer_pending > 0

    def _start_inference_for_index(self, idx, cfg):
        img_path = self.file_list[idx]
        self._ensure_infer_worker()
        self.infer_txt0[img_path] = self._txt_bytes(img_path)
        self.infer_pending += 1
        self.infer_worker.submit(img_path, cfg)

    def _queue_batch_inference(self, indexes, cfg):
        self._ensure_infer_worker()
        for idx in indexes:
            self._start_inference_for_index(idx, cfg)

    # ── 테스트 워크스페이스 ──────────────────────────────────────────────

    def _ensure_test_workspace(self, cfg) -> bool:
        """테스트 모드 추론 전 이미지를 workspace/test/{class}/ 로 복사 후 전환.
        사용자가 취소하면 False."""
        class_dir = workspace_paths(self.workspace_dir, cfg, test_mode=True)
        if self.image_dir is not None:
            try:
                self.image_dir.resolve().relative_to(class_dir.resolve())
                return True  # 이미 해당 폴더에 있음
            except ValueError:
                pass

        # 복사는 디스크의 txt 기준이라 미저장 편집은 먼저 저장해야 따라간다
        if not self._confirm_discard_unsaved():
            return False

        class_dir.mkdir(parents=True, exist_ok=True)
        cur_name = self.file_list[self.cur_idx].name if self.cur_idx >= 0 and self.file_list else None

        if self.image_dir is not None:
            for src in self.file_list:
                dst = class_dir / src.name
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)
                for ext in ('.txt', '.meta.json'):
                    src_sc = src.with_suffix(ext)
                    dst_sc = dst.with_suffix(ext)
                    if src_sc.resolve() == dst_sc.resolve():
                        continue
                    if src_sc.exists():
                        shutil.copy2(src_sc, dst_sc)
                    elif dst_sc.exists():
                        dst_sc.unlink()

        self._load_image_dir(class_dir)

        if cur_name:
            for i, f in enumerate(self.file_list):
                if f.name == cur_name:
                    self.file_lw.setCurrentRow(i)
                    break

        self.statusBar().showMessage(
            f'[테스트] [{cfg["name"]}] 이미지 복사 완료: {class_dir}'
        )
        return True

    # ── 모델/모드 변경 ───────────────────────────────────────────────────

    def _on_model_changed(self, _index):
        self.canvas.sam_commit()   # 미리보기는 바꾸기 전 세트의 클래스 번호로 확정
        cfg = self._selected_model_cfg()
        if cfg is None:
            return
        if self.test_mode:
            self._try_load_test_workspace()
        else:
            self.statusBar().showMessage(f'모델 선택: {cfg["name"]}')
        self._update_canvas_crop_box()
        self._update_draw_cls_ui()

    def _toggle_test_mode(self):
        self.test_mode = self.btn_test_mode.isChecked()
        if self.test_mode:
            self.btn_test_mode.setStyleSheet(
                'background:#5c3a00;color:#ffb74d;border:1px solid #ffb74d;padding:4px'
            )
            self.btn_infer_all.setText('▶▶ 전체 재추론 (테스트)')
            self._try_load_test_workspace()
        else:
            self.btn_test_mode.setStyleSheet('')
            self.btn_infer_all.setText('▶▶ 폴더 전체 추론')
            self.statusBar().showMessage('테스트 모드 해제')
        self._update_export_button()

    def _try_load_test_workspace(self):
        cfg = self._selected_model_cfg()
        if cfg is None:
            self.statusBar().showMessage('[테스트 모드] 모델을 선택해주세요')
            return
        test_dir = workspace_paths(self.workspace_dir, cfg, test_mode=True)
        if test_dir.exists() and any(f.suffix.lower() in IMG_EXTS for f in test_dir.iterdir()):
            if self.image_dir is not None and self.image_dir.resolve() == test_dir.resolve():
                return
            if not self._confirm_discard_unsaved():
                self.statusBar().showMessage('[테스트 모드] 폴더 전환 취소 — 현재 폴더 유지')
                return
            self._load_image_dir(test_dir)
            self.statusBar().showMessage(
                f'[테스트 모드] [{cfg["name"]}] 기존 결과 로드: {test_dir}'
            )
        else:
            self.statusBar().showMessage(
                f'[테스트 모드] [{cfg["name"]}] 활성화 — 폴더 열기 또는 추론 실행 시 {test_dir} 에 저장'
            )

    # ── crop_box 오버레이 ────────────────────────────────────────────────

    def _toggle_crop_box(self):
        self.show_crop_box = self.btn_crop_box.isChecked()
        _ON = 'background:#1a3010;color:#88cc66;border:1px solid #4a7a2a;padding:3px'
        self.btn_crop_box.setStyleSheet(_ON if self.show_crop_box else '')
        self.canvas.set_show_crop_box(self.show_crop_box)
        if self.show_crop_box:
            self._update_canvas_crop_box()
            cfg = self._selected_model_cfg()
            self.canvas.fit_to_crop_box(cfg.get('crop_box') if cfg else None)
        else:
            self.canvas.fit_view()

    def _toggle_show_shapes(self):
        visible = self.btn_show_shapes.isChecked()
        _ON = 'background:#1a3010;color:#88cc66;border:1px solid #4a7a2a;padding:3px'
        self.btn_show_shapes.setStyleSheet(_ON if visible else '')
        self.canvas.set_show_shapes(visible)

    def _hotkey_toggle_shapes(self):
        self.btn_show_shapes.setChecked(not self.btn_show_shapes.isChecked())
        self._toggle_show_shapes()

    def _hotkey_toggle_crop_box(self):
        self.btn_crop_box.setChecked(not self.btn_crop_box.isChecked())
        self._toggle_crop_box()

    def _update_canvas_crop_box(self):
        if not self.show_crop_box or self.cur_idx < 0:
            self.canvas.set_crop_box(None)
            return
        cfg = self._selected_model_cfg()
        self.canvas.set_crop_box(cfg.get('crop_box') if cfg else None)

    def _update_draw_cls_ui(self, select=None):
        names = class_names(self._selected_model_cfg())
        self.canvas.class_names = names
        cur = self.draw_cls_combo.currentIndex() if select is None else select
        self.draw_cls_combo.blockSignals(True)
        self.draw_cls_combo.clear()
        for i, n in enumerate(names):
            self.draw_cls_combo.addItem(f'{n}  ({i})')
        self.draw_cls_combo.setCurrentIndex(min(max(cur, 0), len(names) - 1))
        self.draw_cls_combo.blockSignals(False)
        self.canvas.draw_cls = max(self.draw_cls_combo.currentIndex(), 0)
        self._refresh_shape_list()
        self.canvas.update()

    def _on_draw_cls_changed(self, idx):
        self.canvas.draw_cls = max(idx, 0)

    def _add_class(self):
        cfg = self._selected_model_cfg()
        if cfg is None:
            return
        name, ok = QInputDialog.getText(self, '클래스 추가', f'[{cfg["name"]}] 새 클래스 이름:')
        name = name.strip()
        if not ok or not name:
            return
        names = class_names(cfg)
        if name in names:
            self.statusBar().showMessage(f'"{name}" 은(는) 이미 있습니다')
            return
        # 끝에만 붙인다: 기존 번호가 바뀌면 이미 만든 txt 가 다른 클래스를 가리키게 된다
        had = 'classes' in cfg
        cfg['classes'] = names + [name]
        if not self._save_config_or_warn():
            if had:
                cfg['classes'] = names
            else:
                cfg.pop('classes')
            return
        self._update_draw_cls_ui(select=len(names))
        self.statusBar().showMessage(f'클래스 추가: {name} ({len(names)})')

    def _new_label_set(self):
        dlg = NewLabelSetDialog([v for m in self.models_cfg
                                 for v in (m['name'], m.get('class_name', m['name']))], self)
        if dlg.exec() != QDialog.DialogCode.Accepted or not dlg.result_cfg:
            return
        self.models_cfg.append(dlg.result_cfg)
        self.config['yolov11_models'] = self.models_cfg
        if not self._save_config_or_warn():
            self.models_cfg.pop()
            return
        self.label_combo.addItem(dlg.result_cfg['name'])
        self.label_combo.setCurrentIndex(self.label_combo.count() - 1)
        self._set_mode('sam')
        self.statusBar().showMessage(
            f'새 라벨 세트 [{dlg.result_cfg["name"]}] — 모델이 없으니 SAM 박스(4)로 칠하세요')

    def _save_config_or_warn(self):
        try:
            save_config(self.config)
            return True
        except OSError as e:
            QMessageBox.warning(self, '설정 저장 실패', f'visionforge.json 을 저장하지 못했습니다:\n{e}')
            return False

    def _weight_missing(self, cfg):
        """추론 가중치가 없으면 상태줄 안내를 띄우고 True."""
        wf = cfg.get('weight_file')
        if not wf:
            self.statusBar().showMessage(
                f'[{cfg["name"]}] 은(는) 모델이 없는 라벨 세트입니다 — SAM 박스(4)로 칠하세요')
            return True
        if not (self.weights_dir / wf).exists():
            self.statusBar().showMessage(f'모델 없음: {self.weights_dir / wf}')
            return True
        return False

    def _on_sam_changed(self):
        c = self.canvas
        if self.cur_idx < 0 or c.sam_box is None:
            return
        if not self.sam.available():
            self.statusBar().showMessage(
                'SAM 모델을 받는 중입니다 — 다 받으면 이 박스를 칠합니다' if self.sam_dl
                else 'SAM 모델이 없습니다 — 4번을 다시 누르면 받을 수 있습니다')
            return
        W, H = c.orig_w, c.orig_h
        box = (c.sam_box[0] * W, c.sam_box[1] * H, c.sam_box[2] * W, c.sam_box[3] * H)
        pts = [(nx * W, ny * H, lb) for nx, ny, lb in c.sam_pts]
        first = self.sam.pred is None
        if first:
            self.statusBar().showMessage('SAM 불러오는 중... (처음 한 번만)')
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            QApplication.processEvents()
        try:
            c.sam_poly = self.sam.segment(self.file_list[self.cur_idx], box, pts)
        except Exception as e:
            c.sam_poly = None
            self.statusBar().showMessage(f'SAM 오류: {e}')
            return
        finally:
            if first:
                QApplication.restoreOverrideCursor()
            c.update()
        if c.sam_poly is None:
            self.statusBar().showMessage('SAM: 잡힌 영역이 없습니다 — 박스를 다시 그려 보세요')
        else:
            self.statusBar().showMessage(
                f'SAM [{c.cls_label(c.draw_cls)}]: 넘친 곳 우클릭, 빠진 곳 좌클릭 — 다음 박스·이미지 이동·저장 시 자동 확정 / Esc 버림')

    def _shape_list_context_menu(self, pos):
        row = self.shape_lw.currentRow()
        if row < 0 or row >= len(self.canvas.shapes):
            return
        current_cls = self.canvas.shapes[row]['cls']
        names = class_names(self._selected_model_cfg())

        menu = QMenu(self)
        cls_menu = menu.addMenu(f'클래스 변경 (현재: {self.canvas.cls_label(current_cls)})')
        for i, n in enumerate(names):
            action = cls_menu.addAction(f'{n}  ({i})')
            if i == current_cls:
                action.setEnabled(False)
            else:
                action.triggered.connect(lambda checked, c=i: self._change_shape_cls(row, c))
        menu.exec(self.shape_lw.mapToGlobal(pos))

    def _change_shape_cls(self, shape_idx, new_cls):
        if not (0 <= shape_idx < len(self.canvas.shapes)):
            return
        self.canvas.shapes[shape_idx]['cls'] = new_cls
        self.canvas.modified = True
        item = self.shape_lw.item(shape_idx)
        if item:
            s = self.canvas.shapes[shape_idx]
            item.setText(f'{self.canvas.cls_label(s["cls"])} (#{shape_idx+1}) — {len(s["pts"])}pt')
        self.canvas.update()
        if self.cur_idx >= 0:
            cur_path = self.file_list[self.cur_idx]
            self.modified_set.add(cur_path)
            self.session_modified_set.add(cur_path)
            list_item = self.file_lw.item(self.cur_idx)
            if list_item and '⚠️' not in list_item.text():
                self._set_file_item_text(self.cur_idx, '⚠️ ')

    # ── 정렬 ─────────────────────────────────────────────────────────────

    def _set_filter(self, mode):
        _ON  = 'background:#1a3a5c;color:#64b5f6;border:1px solid #2a5a8c;padding:3px 4px;font-size:11px'
        _OFF = 'background:#252525;color:#888;border:1px solid #444;padding:3px 4px;font-size:11px'
        self.sort_by_undetected = (mode == 'undetected')
        self.sort_by_modified   = (mode == 'modified')
        self.btn_tab_all.setChecked(mode == 'all')
        self.btn_sort.setChecked(mode == 'undetected')
        self.btn_sort_modified.setChecked(mode == 'modified')
        self.btn_tab_all.setStyleSheet(_ON if mode == 'all' else _OFF)
        self.btn_sort.setStyleSheet(_ON if mode == 'undetected' else _OFF)
        self.btn_sort_modified.setStyleSheet(_ON if mode == 'modified' else _OFF)
        self._apply_sort()

    def _apply_sort(self):
        cur_path = self.file_list[self.cur_idx] if self.cur_idx >= 0 else None
        touched = self.session_modified_set | self.modified_set
        if self.sort_by_undetected:
            self.file_list.sort(key=lambda p: (not is_undetected(p, self.shapes_cache), p.name))
        elif self.sort_by_modified:
            self.file_list.sort(key=lambda p: (p not in touched, p.name))
        else:
            self.file_list.sort(key=lambda p: p.name)

        total = len(self.file_list)
        self.lbl_img_count.setText(f'총 {total}장')
        self.file_lw.blockSignals(True)
        self.file_lw.clear()
        w = len(str(total))
        for i, p in enumerate(self.file_list):
            if p in self.modified_set:
                prefix = '⚠️ '
            elif p in self.session_modified_set:
                if p in self.shapes_cache:
                    prefix = '✏️ ' if self.shapes_cache[p] else '❌ '
                else:
                    txt = p.with_suffix('.txt')
                    prefix = '✏️ ' if (txt.exists() and txt.read_text(encoding='utf-8').strip()) else '❌ '
            elif p in self.shapes_cache:
                prefix = '❌ ' if not self.shapes_cache[p] else '✅ '
            else:
                txt = p.with_suffix('.txt')
                if not txt.exists():
                    prefix = '  '
                elif txt.read_text(encoding='utf-8').strip():
                    prefix = '✅ '
                else:
                    prefix = '❌ '
            self.file_lw.addItem(QListWidgetItem(f'{i+1:{w}}. {prefix}{p.name}'))
        if cur_path is not None and cur_path in self.file_list:
            new_row = self.file_list.index(cur_path)
            self.cur_idx = new_row
            self.file_lw.setCurrentRow(new_row)
        self.file_lw.blockSignals(False)

    # ── 폴더 새로고침 ────────────────────────────────────────────────────

    def _refresh_folder(self):
        if self.image_dir is None:
            return
        cur_path = self.file_list[self.cur_idx] if 0 <= self.cur_idx < len(self.file_list) else None
        old_count = len(self.file_list)
        self.file_list = sorted(
            f for f in self.image_dir.iterdir()
            if f.suffix.lower() in IMG_EXTS
        )
        if cur_path and cur_path in self.file_list:
            self.cur_idx = self.file_list.index(cur_path)
        elif self.file_list:
            self.cur_idx = min(max(self.cur_idx, 0), len(self.file_list) - 1)
        else:
            self.cur_idx = -1
        self._apply_sort()
        added = len(self.file_list) - old_count
        if added > 0:
            self.statusBar().showMessage(f'새로고침 완료 — {added}장 추가됨', 3000)
        else:
            self.statusBar().showMessage('새로고침 완료', 2000)

    # ── 이미지 디렉터리 로드 ─────────────────────────────────────────────

    def _load_image_dir(self, image_dir: Path):
        self.cur_idx = -1
        self.image_dir = image_dir
        self.file_list = sorted(
            f for f in self.image_dir.iterdir()
            if f.suffix.lower() in IMG_EXTS
        )
        self.shapes_cache.clear()
        self.modified_set.clear()
        self.session_modified_set.clear()
        self.canvas.clear_state()
        self.lbl_file.setText('이미지 없음')
        self.shape_lw.clear()
        self.statusBar().clearMessage()

        # 폴더 경로 표시
        path_str = str(image_dir)
        self.lbl_folder.setText(path_str)
        self.lbl_folder.setToolTip(path_str)
        self.setWindowTitle(f'VisionForge Studio — {image_dir.name}')

        total = len(self.file_list)
        self.lbl_img_count.setText(f'총 {total}장')
        self.file_lw.blockSignals(True)
        self.file_lw.clear()
        w = len(str(total))
        for i, f in enumerate(self.file_list):
            txt = f.with_suffix('.txt')
            if not txt.exists():
                prefix = '  '
            elif txt.read_text(encoding='utf-8').strip():
                prefix = '✅ '
            else:
                prefix = '❌ '
            self.file_lw.addItem(QListWidgetItem(f'{i+1:{w}}. {prefix}{f.name}'))
        self.file_lw.blockSignals(False)
        if self.file_list:
            self.file_lw.setCurrentRow(0)
        self._update_export_button()

    def _update_export_button(self):
        in_dataset = False
        if self.image_dir is not None:
            try:
                self.image_dir.resolve().relative_to(self.dataset_dir.resolve())
                in_dataset = True
            except ValueError:
                pass
        disabled = in_dataset or self.test_mode
        self.btn_export.setEnabled(not disabled)
        if in_dataset:
            self.btn_export.setToolTip('dataset/ 직접 편집 중에는 export를 사용할 수 없습니다')
        elif self.test_mode:
            self.btn_export.setToolTip('테스트 모드에서는 export를 사용할 수 없습니다')
        else:
            self.btn_export.setToolTip('')

    # ── 폴더 열기 ────────────────────────────────────────────────────────

    def open_folder(self):
        src_folder = QFileDialog.getExistingDirectory(self, '이미지 폴더 선택')
        if not src_folder:
            return
        src_dir = Path(src_folder)
        images = sorted(f for f in src_dir.iterdir() if f.suffix.lower() in IMG_EXTS)
        if not images:
            self.statusBar().showMessage('선택한 폴더에 이미지가 없습니다')
            return
        if not self._confirm_discard_unsaved():
            return
        self._auto_detect_model(src_dir)
        self._load_image_dir(src_dir)
        self.statusBar().showMessage(f'폴더 열기: {src_dir} ({len(images)}장)')

    def _auto_detect_model(self, src_dir: Path):
        """workspace 내부 폴더면 경로에서 모델을 자동 감지."""
        try:
            rel   = src_dir.resolve().relative_to(self.workspace_dir.resolve())
            parts = rel.parts
        except ValueError:
            return
        # workspace/test/{class}/... → parts[0]='test', parts[1]=class_name
        # workspace/{class}/{date}/... → parts[0]=class_name
        folder_name = parts[1] if len(parts) >= 2 and parts[0] == 'test' else parts[0] if parts else None
        if not folder_name:
            return
        for i, m in enumerate(self.models_cfg):
            if (m.get('class_name') or m.get('name')) == folder_name or m['name'] == folder_name:
                if i != self.label_combo.currentIndex():
                    self.label_combo.blockSignals(True)
                    self.label_combo.setCurrentIndex(i)
                    self.label_combo.blockSignals(False)
                break

    # ── 파일 선택 / 탐색 ─────────────────────────────────────────────────

    def _on_file_select(self, row):
        if row < 0 or row >= len(self.file_list):
            return
        if self.show_crop_box:
            self.show_crop_box = False
            self.btn_crop_box.setChecked(False)
            self.btn_crop_box.setStyleSheet('')
            self.canvas.set_show_crop_box(False)
        self._sync_canvas_to_cache()
        self.cur_idx = row
        path = self.file_list[row]
        self.canvas.load_image(path)
        self.lbl_file.setText(path.name)
        if path in self.shapes_cache:
            self.canvas.set_shapes(copy.deepcopy(self.shapes_cache[path]))
        else:
            txt = path.with_suffix('.txt')
            if self.test_mode:
                meta   = load_meta(path)
                shapes = meta if meta else (parse_txt(txt) if txt.exists() else [])
            else:
                shapes = parse_txt(txt) if txt.exists() else []
            self.canvas.set_shapes(shapes)
        self.canvas.modified = False
        self._refresh_shape_list()
        self.statusBar().showMessage(
            f'{path.name}  |  {self.canvas.orig_w}×{self.canvas.orig_h}px  |  '
            f'폴리곤 {len(self.canvas.shapes)}개'
        )
        self._update_canvas_crop_box()

    def _navigate_safe(self, d):
        if self.canvas.draw_pts:
            self.canvas.draw_pts = []
            self.canvas.update()
        self.navigate(d)

    def navigate(self, d):
        row = self.cur_idx + d
        if 0 <= row < len(self.file_list):
            self.file_lw.setCurrentRow(row)

    def _refresh_shape_list(self):
        self.shape_lw.blockSignals(True)
        self.shape_lw.clear()
        for i, s in enumerate(self.canvas.shapes):
            self.shape_lw.addItem(f'{self.canvas.cls_label(s["cls"])} (#{i+1}) — {len(s["pts"])}pt')
        if 0 <= self.canvas.sel_idx < self.shape_lw.count():
            self.shape_lw.setCurrentRow(self.canvas.sel_idx)
        self.shape_lw.blockSignals(False)

        if self.canvas.modified and self.cur_idx >= 0:
            cur_path = self.file_list[self.cur_idx]
            self.modified_set.add(cur_path)
            self.session_modified_set.add(cur_path)
            item = self.file_lw.item(self.cur_idx)
            if item and '⚠️' not in item.text():
                self._set_file_item_text(self.cur_idx, '⚠️ ')

    def _on_shape_select(self, row):
        if row >= 0:
            self.canvas.sel_idx = row
            self.canvas.update()

    # ── 추론 실행 ────────────────────────────────────────────────────────

    def _confirm_relabel(self, indexes):
        """저장된 라벨이 추론 결과로 바뀌기 전에 묻는다. 추론할 index 목록을 돌려준다(취소면 빈 목록)."""
        if self.test_mode:
            return indexes   # 테스트 폴더의 사본이라 원래 라벨은 그대로다
        # 깨져서 못 읽는 txt 도 내용이 있으면 묻는다
        labeled = [i for i in indexes if self._txt_bytes(self.file_list[i])]
        if not labeled:
            return indexes
        rest = [i for i in indexes if i not in set(labeled)]
        B = QMessageBox.StandardButton
        text = (f'{len(labeled)}장에 이미 저장된 라벨이 있습니다.\n'
                '다시 추론하면 손으로 고친 것까지 추론 결과로 바뀝니다. 덮어쓸까요?')
        if rest:
            text += f'\n\nYes: 모두 추론 (라벨 덮어쓰기)\nNo: 저장된 라벨이 없는 {len(rest)}장만 추론'
        reply = QMessageBox.question(self, '라벨 덮어쓰기 확인', text,
                                     B.Yes | B.No | B.Cancel if rest else B.Yes | B.No, B.No)
        if reply == B.Yes:
            return indexes
        return rest if reply == B.No else []

    def run_inference(self):
        if self.infer_busy:
            return
        if self.cur_idx < 0:
            self.statusBar().showMessage('먼저 이미지를 열어주세요')
            return
        cfg = self._selected_model_cfg()
        if cfg is None:
            return
        if self._weight_missing(cfg):
            return
        if self.test_mode:
            if not self._ensure_test_workspace(cfg):
                return
        if not self._confirm_relabel([self.cur_idx]):
            return
        self.batch_infer_queue = []
        self.batch_infer_cfg   = None
        self.batch_infer_total = 0
        self._set_inference_controls(True, batch=False)
        self.statusBar().showMessage(f'[{cfg["name"]}] 추론 중...')
        self._start_inference_for_index(self.cur_idx, cfg)

    def run_inference_all(self):
        if self.infer_busy:
            return
        if not self.file_list:
            self.statusBar().showMessage('먼저 폴더를 열어주세요')
            return
        cfg = self._selected_model_cfg()
        if cfg is None:
            return
        if self._weight_missing(cfg):
            return
        if self.test_mode:
            if not self._ensure_test_workspace(cfg):
                return
            indexes = list(range(len(self.file_list)))
        else:
            indexes = [
                i for i, f in enumerate(self.file_list)
                if not f.with_suffix('.txt').exists()
            ]
        if not indexes:
            self.statusBar().showMessage('추론할 이미지가 없습니다 (모두 txt 존재)')
            return
        self.batch_infer_cfg   = cfg
        self.batch_infer_total = len(indexes)
        self.batch_infer_done  = 0
        self.batch_infer_miss  = 0
        self.batch_infer_fail  = []
        self._set_inference_controls(True, batch=True)
        self.statusBar().showMessage(
            f'[{cfg["name"]}] 전체 추론 시작: {self.batch_infer_total}장'
        )
        self._queue_batch_inference(indexes, cfg)

    def run_inference_selected(self):
        if self.infer_busy:
            return
        selected_names = {
            self.file_list[self.file_lw.row(item)].name
            for item in self.file_lw.selectedItems()
            if 0 <= self.file_lw.row(item) < len(self.file_list)
        }
        if not selected_names:
            return
        cfg = self._selected_model_cfg()
        if cfg is None:
            return
        if self._weight_missing(cfg):
            return
        if self.test_mode:
            if not self._ensure_test_workspace(cfg):
                return
        indexes = [i for i, f in enumerate(self.file_list) if f.name in selected_names]
        indexes = self._confirm_relabel(indexes)
        if not indexes:
            return
        self.batch_infer_cfg   = cfg
        self.batch_infer_total = len(indexes)
        self.batch_infer_done  = 0
        self.batch_infer_miss  = 0
        self.batch_infer_fail  = []
        self._set_inference_controls(True, batch=True)
        self.statusBar().showMessage(f'[{cfg["name"]}] 선택 추론 시작: {len(indexes)}장')
        self._queue_batch_inference(indexes, cfg)

    # ── 추론 결과 처리 ───────────────────────────────────────────────────

    def _reset_batch_state(self):
        self.batch_infer_queue = []
        self.batch_infer_cfg   = None
        self.batch_infer_total = 0
        self.batch_infer_done  = 0
        self.batch_infer_miss  = 0
        self.batch_infer_fail  = []

    @staticmethod
    def _txt_bytes(img_path):
        txt = img_path.with_suffix('.txt')
        return txt.read_bytes() if txt.exists() else b''

    def _has_unsaved_edits(self, idx):
        if idx == self.cur_idx and self.canvas.modified:
            return True
        return self.file_list[idx] in self.modified_set

    def _confirm_overwrite_edits(self, path):
        reply = QMessageBox.question(
            self, '추론 결과 적용',
            f'"{path.name}" 에 저장하지 않았거나 추론을 기다리는 동안 저장한 편집이 있습니다.\n'
            '추론 결과로 덮어쓸까요?\n(No: 편집 유지, 이 이미지의 추론 결과는 버림)',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _on_infer_done(self, infer_result):
        self.infer_pending = max(0, self.infer_pending - 1)
        new_shapes  = infer_result.get('shapes', [])
        source_path = Path(infer_result.get('source_image_path', ''))
        device      = infer_result.get('device', 'unknown')
        self.infer_last_device = device

        try:
            target_idx = self.file_list.index(source_path)
        except ValueError:
            target_idx = -1

        if target_idx >= 0 and (
            not (self._has_unsaved_edits(target_idx)
                 or self._txt_bytes(source_path) != self.infer_txt0.get(source_path, b''))
            or self._confirm_overwrite_edits(source_path)
        ):
            if self.test_mode:
                model_source = Path(infer_result.get('weight_path', '')).name or 'unknown'
                existing = self.shapes_cache.get(source_path)
                if existing is None:
                    meta = load_meta(source_path)
                    existing = meta if meta else (
                        parse_txt(source_path.with_suffix('.txt'))
                        if source_path.with_suffix('.txt').exists() else []
                    )
                filtered    = [s for s in existing if s.get('source') != model_source]
                tagged      = [{**s, 'source': model_source} for s in new_shapes]
                save_shapes = filtered + tagged
            else:
                save_shapes = new_shapes

            self._save_shapes_for_index(target_idx, save_shapes)
            if self.batch_infer_cfg and not new_shapes:
                self.batch_infer_miss += 1
            if target_idx == self.cur_idx:
                self.canvas.update_shapes(copy.deepcopy(save_shapes))
                self.canvas.modified = False
                self._refresh_shape_list()

        self._on_job_settled(f'추론 완료: {len(new_shapes)}개 폴리곤 | device={device}')

    def _on_infer_error(self, source_path, msg):
        self.infer_pending = max(0, self.infer_pending - 1)
        name = Path(source_path).name
        if self.batch_infer_cfg:
            # 한 장 실패로 배치 전체를 멈추지 않는다. 끝에서 모아 보여준다.
            self.batch_infer_fail.append(f'{name}: {msg}')
        self._on_job_settled(f'추론 오류: {name}: {msg}')

    def _on_job_settled(self, single_msg):
        """작업 하나가 끝날 때(완료/오류 공통) 진행률과 UI 상태를 갱신한다."""
        device = self.infer_last_device
        if self.batch_infer_cfg:
            self.batch_infer_done += 1
            self.progress_bar.setValue(self.batch_infer_done)
            if self.batch_infer_done < self.batch_infer_total:
                self.statusBar().showMessage(
                    f'Batch inference: {self.batch_infer_done}/{self.batch_infer_total} | device={device}'
                )
                return

            total = self.batch_infer_total
            miss  = self.batch_infer_miss
            fail  = self.batch_infer_fail
            self.progress_bar.setValue(total)
            self._reset_batch_state()
            self._set_inference_controls(False)
            msg = f'전체 추론 완료: {total}장 | 미탐: {miss}장'
            if fail:
                msg += f' | 오류: {len(fail)}장'
            self.statusBar().showMessage(f'{msg} | device={device}')
            if fail:
                more = f'\n... 외 {len(fail) - 20}장' if len(fail) > 20 else ''
                QMessageBox.warning(self, '추론 오류',
                                    f'{len(fail)}장 추론에 실패했습니다:\n'
                                    + '\n'.join(fail[:20]) + more)
            return

        if self.infer_pending == 0:
            stop_msg, self.infer_stop_msg = self.infer_stop_msg, None
            self._set_inference_controls(False)
            self.statusBar().showMessage(stop_msg or single_msg)

    def stop_inference(self):
        cancelled = self.infer_worker.cancel_pending() if self.infer_worker else 0
        self.infer_pending = max(0, self.infer_pending - cancelled)
        self._reset_batch_state()
        if self.infer_pending:
            # 진행 중인 한 장이 끝나야 실제로 멈춘다. 그때까지 새 추론은 막아 둔다.
            self.infer_stop_msg = f'추론 중단 완료 ({cancelled}장 취소)'
            self.btn_stop.setEnabled(False)
            self.statusBar().showMessage(
                f'추론 중단 중 — 현재 이미지 완료 대기 ({cancelled}장 취소)'
            )
        else:
            self._set_inference_controls(False)
            self.statusBar().showMessage(f'추론 중단 ({cancelled}장 취소)')

    def _shutdown_infer_worker(self):
        if not self.infer_worker:
            return
        self.infer_worker.stop()
        # 실행 중인 QThread 를 버리면 종료 시 크래시가 난다. 남은 한 장이 끝날 때까지 기다린다.
        self.infer_worker.wait()
        self.infer_worker = None

    def _shutdown_workers(self):
        self._shutdown_infer_worker()
        if self.sam_dl:
            self.sam_dl.done.disconnect()
            self.sam_dl.stop()
            self.sam_dl.wait()
            self.sam_dl = None

    # ── 저장 ─────────────────────────────────────────────────────────────

    def save_current(self):
        if self.cur_idx < 0:
            return
        self.canvas.sam_commit()
        self._save_shapes_for_index(self.cur_idx, self.canvas.shapes)
        self.canvas.modified = False
        path = self.file_list[self.cur_idx].with_suffix('.txt')
        self.statusBar().showMessage(f'저장 완료: {path.name}')

    def save_all(self):
        self.canvas.sam_commit()
        if not self.modified_set:
            self.statusBar().showMessage('저장할 변경사항이 없습니다')
            return
        if self.cur_idx >= 0:
            self.shapes_cache[self.file_list[self.cur_idx]] = copy.deepcopy(self.canvas.shapes)
        targets = list(self.modified_set)
        for path in targets:
            try:
                idx = self.file_list.index(path)
            except ValueError:
                continue
            self._save_shapes_for_index(idx, self.shapes_cache.get(path, []))
        if self.cur_idx >= 0:
            self.canvas.modified = False
        self.statusBar().showMessage(f'전체 저장 완료: {len(targets)}개')

    # ── 삭제 ─────────────────────────────────────────────────────────────

    def delete_current(self):
        if self.cur_idx < 0:
            return
        img_path = self.file_list[self.cur_idx]
        reply = QMessageBox.question(
            self, '삭제 확인',
            f'"{img_path.name}" 및 관련 파일을 모두 삭제합니다.\n계속할까요?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        failed = []
        for target in [t for t in collect_delete_targets(img_path) if t.exists()]:
            try:
                target.unlink()
            except OSError as e:
                failed.append(f'{target.name}: {e.strerror}')
        if failed:
            QMessageBox.warning(self, '삭제 오류',
                                '일부 파일 삭제에 실패했습니다:\n' + '\n'.join(failed))
            return

        self.shapes_cache.pop(img_path, None)
        self.modified_set.discard(img_path)
        self.session_modified_set.discard(img_path)
        del_idx = self.cur_idx
        self.file_list.pop(del_idx)
        self.file_lw.blockSignals(True)
        self.file_lw.takeItem(del_idx)
        self.file_lw.blockSignals(False)

        if not self.file_list:
            self.cur_idx = -1
            self.canvas.clear_state()
            self.lbl_file.setText('이미지 없음')
            self.shape_lw.clear()
            self.lbl_img_count.setText('총 0장')
            self.statusBar().showMessage(f'삭제 완료: {img_path.name} | 이미지 없음')
            return

        self._renumber_list()
        self.lbl_img_count.setText(f'총 {len(self.file_list)}장')
        next_row = min(del_idx, len(self.file_list) - 1)
        self.cur_idx = -1
        self.file_lw.setCurrentRow(next_row)
        self.statusBar().showMessage(f'삭제 완료: {img_path.name}')

    # ── Export ───────────────────────────────────────────────────────────

    def _collect_export_candidates(self, paths=None):
        target = paths if paths is not None else self.file_list
        pairs = []
        for img_path in target:
            if img_path in self.shapes_cache:
                shapes = self.shapes_cache[img_path]
            else:
                txt = img_path.with_suffix('.txt')
                shapes = parse_txt(txt) if txt.exists() else []
            if shapes:
                pairs.append((img_path, shapes))
        return pairs

    def _do_export(self, pairs, cfg):
        preview = ExportPreviewDialog(pairs[:6], cfg, len(pairs), self)
        if preview.exec() != QDialog.DialogCode.Accepted:
            return

        class_name = cfg.get('class_name') or cfg.get('name')
        work_date  = date.today().strftime('%Y-%m-%d')
        ws_dir     = self.workspace_dir / class_name / work_date
        ds_img_dir = self.dataset_dir / class_name / 'images'
        ds_lbl_dir = self.dataset_dir / class_name / 'labels'

        existing = [
            img_path for img_path, _ in pairs
            if (ds_img_dir / img_path.name).exists()
            or (ds_lbl_dir / img_path.with_suffix('.txt').name).exists()
        ]
        overwrite = False
        if existing:
            sample = '\n'.join(p.name for p in existing[:5])
            more   = f'\n... 외 {len(existing) - 5}개' if len(existing) > 5 else ''
            reply = QMessageBox.question(
                self, '덮어쓰기 확인',
                f'{len(existing)}개가 이미 dataset/{class_name}/ 에 있습니다.\n'
                f'{sample}{more}\n\n'
                '덮어쓸까요?\n'
                'Yes: 덮어쓰기 (파일명이 같으면 다른 날짜의 이미지도 교체됨)\n'
                'No: 이미 있는 것은 건너뛰기',
                QMessageBox.StandardButton.Yes |
                QMessageBox.StandardButton.No |
                QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Cancel:
                return
            overwrite = reply == QMessageBox.StandardButton.Yes

        if self.modified_set:
            for path in list(self.modified_set):
                try:
                    idx = self.file_list.index(path)
                except ValueError:
                    continue
                self._save_shapes_for_index(idx, self.shapes_cache.get(path, []))
            if self.cur_idx >= 0:
                self.canvas.modified = False

        ws_dir.mkdir(parents=True, exist_ok=True)
        ds_img_dir.mkdir(parents=True, exist_ok=True)
        ds_lbl_dir.mkdir(parents=True, exist_ok=True)

        crop_box = cfg.get('crop_box', [0, 0, 0, 0])
        ts       = cfg.get('train_size', [0, 0])
        existing = set(existing)
        added, replaced, skipped = 0, 0, 0
        failed = []

        for img_path, shapes in pairs:
            lbl_name = img_path.with_suffix('.txt').name
            ds_img   = ds_img_dir / img_path.name
            ds_lbl   = ds_lbl_dir / lbl_name
            if img_path in existing and not overwrite:
                skipped += 1
                continue

            img = imread(img_path)
            if img is None:
                failed.append(f'{img_path.name}: 이미지를 읽을 수 없음')
                continue
            orig_h, orig_w = img.shape[:2]

            if not all(v == 0 for v in crop_box):
                cx1 = max(0, int(orig_w * crop_box[0] / 100))
                cy1 = max(0, int(orig_h * crop_box[1] / 100))
                cx2 = min(orig_w, int(orig_w * crop_box[2] / 100))
                cy2 = min(orig_h, int(orig_h * crop_box[3] / 100))
                cropped = img[cy1:cy2, cx1:cx2]
            else:
                cropped = img

            if ts[0] and ts[1]:
                cropped = cv2.resize(cropped, (ts[0], ts[1]))

            try:
                ok = imwrite(ds_img, cropped)
            except OSError as e:
                ok = False
                failed.append(f'{img_path.name}: {e.strerror}')
            else:
                if not ok:
                    failed.append(f'{img_path.name}: 이미지 저장 실패')
            if not ok:
                continue

            crop_shapes = to_crop_shapes(shapes, orig_w, orig_h, crop_box)
            ds_lbl.write_text(to_txt_content(crop_shapes), encoding='utf-8')

            ws_img = ws_dir / img_path.name
            ws_txt = ws_dir / lbl_name
            if img_path.resolve() != ws_img.resolve():
                shutil.copy2(img_path, ws_img)
            ws_txt.write_text(to_txt_content(shapes), encoding='utf-8')

            if img_path in existing:
                replaced += 1
            else:
                added += 1

        if failed:
            more = f'\n... 외 {len(failed) - 20}개' if len(failed) > 20 else ''
            QMessageBox.warning(self, 'Export 오류',
                                f'{len(failed)}개 export에 실패했습니다:\n'
                                + '\n'.join(failed[:20]) + more)

        summary = f'{added}개 추가'
        if replaced:
            summary += f', {replaced}개 덮어씀'
        if skipped:
            summary += f', {skipped}개 건너뜀'
        if failed:
            summary += f', {len(failed)}개 실패'
        sb = self.statusBar()
        sb.showMessage(f'✅ Export 완료: {summary} → dataset/{class_name}/')
        sb.setStyleSheet('QStatusBar { background: #2d6a2d; color: white; font-weight: bold; }')
        QTimer.singleShot(3000, lambda: sb.setStyleSheet(''))
        self._update_export_button()

    def _sync_canvas_to_cache(self):
        # 확정 안 한 SAM 결과도 이미지를 넘기거나 저장할 때 자동으로 넣는다
        self.canvas.sam_commit()
        if self.cur_idx >= 0:
            self.shapes_cache[self.file_list[self.cur_idx]] = copy.deepcopy(self.canvas.shapes)
            if self.canvas.modified:
                self.modified_set.add(self.file_list[self.cur_idx])

    def export_session(self):
        cfg = self._selected_model_cfg()
        if cfg is None:
            self.statusBar().showMessage('모델을 선택해주세요')
            return

        self._sync_canvas_to_cache()

        pairs = self._collect_export_candidates()
        if not pairs:
            self.statusBar().showMessage('내보낼 라벨이 없습니다 (라벨 있는 이미지 없음)')
            return

        self._do_export(pairs, cfg)

    def export_selected(self):
        selected_rows = [
            self.file_lw.row(item) for item in self.file_lw.selectedItems()
            if 0 <= self.file_lw.row(item) < len(self.file_list)
        ]
        if not selected_rows:
            return
        cfg = self._selected_model_cfg()
        if cfg is None:
            self.statusBar().showMessage('모델을 선택해주세요')
            return

        self._sync_canvas_to_cache()

        selected_paths = [self.file_list[r] for r in selected_rows]
        pairs = self._collect_export_candidates(selected_paths)
        if not pairs:
            self.statusBar().showMessage('선택한 이미지 중 라벨이 없습니다')
            return

        self._do_export(pairs, cfg)

    # ── 종료 ─────────────────────────────────────────────────────────────

    def closeEvent(self, event):
        if self.infer_busy:
            reply = QMessageBox.question(
                self, '종료 확인',
                '추론이 진행 중입니다. 종료하면 현재 추론이 중단됩니다.\n계속할까요?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.stop_inference()

        self.canvas.sam_commit()   # 확정 전 SAM 결과도 '저장하지 않은 변경'에 넣는다
        if self.cur_idx >= 0 and self.canvas.modified:
            self.modified_set.add(self.file_list[self.cur_idx])

        if not self.modified_set:
            self._shutdown_workers()
            event.accept()
            return
        reply = QMessageBox.question(
            self, '종료 확인',
            f'저장하지 않은 변경이 {len(self.modified_set)}개 있습니다.\n'
            '저장 후 종료하려면 Save를 클릭하세요.',
            QMessageBox.StandardButton.Save |
            QMessageBox.StandardButton.Discard |
            QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if reply == QMessageBox.StandardButton.Save:
            self.save_all()
            if self.modified_set:
                event.ignore()
            else:
                self._shutdown_workers()
                event.accept()
        elif reply == QMessageBox.StandardButton.Discard:
            self._shutdown_workers()
            event.accept()
        else:
            event.ignore()

    # ── 다크 테마 ─────────────────────────────────────────────────────────

    def _apply_dark_palette(self):
        palette = QPalette()
        roles = {
            QPalette.ColorRole.Window:          '#1a1a1a',
            QPalette.ColorRole.WindowText:      '#e0e0e0',
            QPalette.ColorRole.Base:            '#2a2a2a',
            QPalette.ColorRole.AlternateBase:   '#333333',
            QPalette.ColorRole.Text:            '#e0e0e0',
            QPalette.ColorRole.Button:          '#2a2a2a',
            QPalette.ColorRole.ButtonText:      '#e0e0e0',
            QPalette.ColorRole.Highlight:       '#1a3a5c',
            QPalette.ColorRole.HighlightedText: '#64b5f6',
            QPalette.ColorRole.ToolTipBase:     '#2a2a2a',
            QPalette.ColorRole.ToolTipText:     '#e0e0e0',
        }
        for role, color in roles.items():
            palette.setColor(role, QColor(color))
        QApplication.instance().setPalette(palette)
