from pathlib import Path
import random
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)


APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
DEFAULT_TEMPLATE = REPO_ROOT / "assets" / "templates" / "txm.png"
DEFAULT_DEFECT_ROOT = REPO_ROOT / "data" / "defect_patches"
DEFAULT_CLASSES = REPO_ROOT / "assets" / "classes" / "classes.txt"
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "inputs"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs"

DEFAULT_FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/msyhbd.ttc"),
    Path("C:/Windows/Fonts/simsun.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
]

PAD_RATIO = 0.05
AREA_RATIO_MIN = 0.015
AREA_RATIO_MAX = 0.16
ASPECT_MIN = 0.40
ASPECT_MAX = 0.90
SEARCH_X_RANGE = (0.10, 0.90)
SEARCH_Y_RANGE = (0.28, 0.92)
PATCH_W_RATIO = (0.08, 0.22)
PATCH_ALPHA = (0.55, 0.90)
MIN_MARGIN = 3
RANDOM_SEED = 42


@dataclass
class DefectBox:
    cls_id: int
    cls_name: str
    bbox: Tuple[int, int, int, int]
    patch_path: Path


@dataclass
class PreviewItem:
    image_path: Path
    original: np.ndarray
    generated: np.ndarray
    roi_bbox: Tuple[int, int, int, int]
    score: float
    method: str
    original_labels: List[str] = field(default_factory=list)
    defects: List[DefectBox] = field(default_factory=list)

    def labels(self, width: int, height: int) -> List[str]:
        labels = list(self.original_labels)
        for defect in self.defects:
            x1, y1, x2, y2 = defect.bbox
            labels.append(yolo_line_from_xyxy(defect.cls_id, x1, y1, x2, y2, width, height))
        return labels


def read_text_auto(path: Path) -> str:
    for enc in ("utf-8", "gb18030", "gbk", "latin1"):
        try:
            return path.read_text(encoding=enc)
        except Exception:
            pass
    return path.read_text(encoding="utf-8", errors="ignore")


def load_class_names(path: Path) -> List[str]:
    if not path.exists():
        return []
    return [line.strip() for line in read_text_auto(path).splitlines() if line.strip()]


def load_chinese_font(size: int = 18):
    for font_path in DEFAULT_FONT_CANDIDATES:
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_text_unicode(image: np.ndarray, text: str, origin: Tuple[int, int], color=(0, 255, 255), font_size: int = 18):
    if not text:
        return image

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)
    font = load_chinese_font(font_size)

    x, y = origin
    try:
        bbox = draw.textbbox((x, y), text, font=font)
        bx1, by1, bx2, by2 = bbox
        draw.rectangle((bx1 - 2, by1 - 2, bx2 + 2, by2 + 2), fill=(0, 0, 0))
    except Exception:
        pass

    draw.text((x, y), text, font=font, fill=(int(color[2]), int(color[1]), int(color[0])))
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def imread_unicode(path: Path, flags=cv2.IMREAD_UNCHANGED):
    arr = np.fromfile(str(path), dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, flags)


def imwrite_unicode(path: Path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    ok, enc = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"写入失败: {path}")
    enc.tofile(str(path))


def pad_bbox(x, y, w, h, W, H, ratio=PAD_RATIO):
    px = max(2, int(w * ratio))
    py = max(2, int(h * ratio))
    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(W, x + w + px)
    y2 = min(H, y + h + py)
    return x1, y1, max(1, x2 - x1), max(1, y2 - y1)


def bbox_area_ratio(bbox, W, H):
    _, _, w, h = bbox
    return (w * h) / float(max(W * H, 1))


def bbox_aspect(bbox):
    _, _, w, h = bbox
    return w / float(max(h, 1))


def is_reasonable_bbox(bbox, W, H):
    area_ratio = bbox_area_ratio(bbox, W, H)
    aspect = bbox_aspect(bbox)
    return AREA_RATIO_MIN <= area_ratio <= AREA_RATIO_MAX and ASPECT_MIN <= aspect <= ASPECT_MAX


def refine_bbox_by_stripes(gray, bbox):
    x, y, w, h = bbox
    roi = gray[y:y + h, x:x + w]
    if roi.size == 0 or w < 20 or h < 20:
        return bbox

    grad_x = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    grad_x = np.abs(grad_x)
    grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)

    col_energy = grad_x.mean(axis=0)
    row_energy = grad_x.mean(axis=1)

    col_th = max(col_energy.mean() + 0.15 * col_energy.std(), col_energy.max() * 0.40)
    row_th = max(row_energy.mean() + 0.10 * row_energy.std(), row_energy.max() * 0.35)

    col_idx = np.where(col_energy >= col_th)[0]
    row_idx = np.where(row_energy >= row_th)[0]
    if len(col_idx) < max(12, int(w * 0.18)) or len(row_idx) < max(12, int(h * 0.18)):
        return bbox

    cx1, cx2 = int(col_idx[0]), int(col_idx[-1])
    ry1, ry2 = int(row_idx[0]), int(row_idx[-1])
    nw = cx2 - cx1 + 1
    nh = ry2 - ry1 + 1
    if nw < 16 or nh < 16:
        return bbox
    return x + cx1, y + ry1, nw, nh


def roi_similarity(gray, bbox, tpl_gray, tpl_edge):
    x, y, w, h = bbox
    roi = gray[y:y + h, x:x + w]
    if roi.size == 0:
        return -1.0

    roi_r = cv2.resize(roi, (tpl_gray.shape[1], tpl_gray.shape[0]), interpolation=cv2.INTER_AREA)
    roi_r = cv2.equalizeHist(roi_r)
    tpl_eq = cv2.equalizeHist(tpl_gray)
    s1 = float(cv2.matchTemplate(roi_r, tpl_eq, cv2.TM_CCOEFF_NORMED)[0, 0])

    roi_edge = cv2.Canny(roi_r, 60, 180)
    s2 = float(cv2.matchTemplate(roi_edge, tpl_edge, cv2.TM_CCOEFF_NORMED)[0, 0])

    gx = cv2.Sobel(roi_r, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi_r, cv2.CV_32F, 0, 1, ksize=3)
    ex = float(np.mean(np.abs(gx)))
    ey = float(np.mean(np.abs(gy)))
    stripe = ex / (ey + 1e-6)
    stripe_score = min(stripe / 3.0, 1.0)
    return 0.55 * s1 + 0.30 * s2 + 0.15 * stripe_score


def morphology_candidates(gray):
    H, W = gray.shape[:2]
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_x = cv2.convertScaleAbs(grad_x)
    blur = cv2.GaussianBlur(grad_x, (7, 7), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    close1 = cv2.morphologyEx(
        bw,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (31, 9)),
        iterations=2,
    )
    close2 = cv2.morphologyEx(
        close1,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
        iterations=1,
    )

    contours, _ = cv2.findContours(close2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    search_x1 = int(W * SEARCH_X_RANGE[0])
    search_x2 = int(W * SEARCH_X_RANGE[1])
    search_y1 = int(H * SEARCH_Y_RANGE[0])
    search_y2 = int(H * SEARCH_Y_RANGE[1])

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        cx = x + w / 2.0
        cy = y + h / 2.0
        if not (search_x1 <= cx <= search_x2 and search_y1 <= cy <= search_y2):
            continue
        bbox = (x, y, w, h)
        if not is_reasonable_bbox(bbox, W, H):
            continue
        out.append(bbox)
    return out


def template_fallback(gray, tpl_edge):
    H, W = gray.shape[:2]
    edge = cv2.Canny(gray, 60, 180)
    x1 = int(W * SEARCH_X_RANGE[0])
    x2 = int(W * SEARCH_X_RANGE[1])
    y1 = int(H * SEARCH_Y_RANGE[0])
    y2 = int(H * SEARCH_Y_RANGE[1])
    search = edge[y1:y2, x1:x2]

    best_score = -1.0
    best_bbox = None
    scales = np.linspace(0.62, 1.15, 12)
    for s in scales:
        tw = int(tpl_edge.shape[1] * s)
        th = int(tpl_edge.shape[0] * s)
        if tw < 24 or th < 24 or tw >= search.shape[1] or th >= search.shape[0]:
            continue
        tpl = cv2.resize(tpl_edge, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_score:
            sx, sy = max_loc
            best_score = float(max_val)
            best_bbox = (x1 + sx, y1 + sy, tw, th)
    return best_bbox, best_score


def detect_barcode_roi(image, tpl_gray, tpl_edge):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape[:2]
    candidates = [(bbox, "morph") for bbox in morphology_candidates(gray)]
    fb_bbox, fb_raw = template_fallback(gray, tpl_edge)
    if fb_bbox is not None:
        candidates.append((fb_bbox, "template"))

    best_bbox = None
    best_score = -1.0
    best_method = ""
    for bbox, method in candidates:
        refined = refine_bbox_by_stripes(gray, bbox)
        if not is_reasonable_bbox(refined, W, H):
            continue
        padded = pad_bbox(refined[0], refined[1], refined[2], refined[3], W, H)
        score = roi_similarity(gray, padded, tpl_gray, tpl_edge)
        if method == "morph":
            score -= 0.015
        if score > best_score:
            best_bbox = padded
            best_score = score
            best_method = method

    if best_bbox is None and fb_bbox is not None:
        padded = pad_bbox(fb_bbox[0], fb_bbox[1], fb_bbox[2], fb_bbox[3], W, H)
        if is_reasonable_bbox(padded, W, H):
            best_bbox = padded
            best_score = max(fb_raw, roi_similarity(gray, padded, tpl_gray, tpl_edge))
            best_method = "template_raw"

    return best_bbox, best_score, best_method


def yolo_line_from_xyxy(cls_id, x1, y1, x2, y2, width, height):
    xc = ((x1 + x2) / 2.0) / width
    yc = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def overlay_rgba(base, patch_rgba, x, y, alpha_scale):
    ph, pw = patch_rgba.shape[:2]
    roi = base[y:y + ph, x:x + pw].astype(np.float32)
    if patch_rgba.ndim == 2:
        patch_rgb = cv2.cvtColor(patch_rgba, cv2.COLOR_GRAY2BGR)
        patch_alpha = np.ones((ph, pw), dtype=np.float32)
    elif patch_rgba.shape[2] == 4:
        patch_rgb = patch_rgba[:, :, :3].astype(np.float32)
        patch_alpha = patch_rgba[:, :, 3].astype(np.float32) / 255.0
    else:
        patch_rgb = patch_rgba[:, :, :3].astype(np.float32)
        patch_alpha = np.ones((ph, pw), dtype=np.float32)

    patch_alpha = np.clip(patch_alpha * alpha_scale, 0.0, 1.0)
    alpha_3 = patch_alpha[:, :, None]
    out = roi * (1.0 - alpha_3) + patch_rgb * alpha_3
    base[y:y + ph, x:x + pw] = np.clip(out, 0, 255).astype(np.uint8)

    mask = (patch_alpha > 0.08).astype(np.uint8) * 255
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return x, y, x + pw, y + ph
    return x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1


def resize_patch_to_roi(patch, roi_w, roi_h):
    ph, pw = patch.shape[:2]
    if ph < 2 or pw < 2:
        return None
    lo = max(14, int(roi_w * PATCH_W_RATIO[0]))
    hi = max(18, int(roi_w * PATCH_W_RATIO[1]))
    target_w = random.randint(lo, hi)
    scale = target_w / float(pw)
    target_h = max(10, int(round(ph * scale)))
    if target_w >= roi_w - MIN_MARGIN * 2 or target_h >= roi_h - MIN_MARGIN * 2:
        return None
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(patch, (target_w, target_h), interpolation=interp)


def array_to_pixmap(image: np.ndarray) -> QPixmap:
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class BarcodeDefectGeneratorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        random.seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)

        self.template_path = DEFAULT_TEMPLATE
        self.defect_root = DEFAULT_DEFECT_ROOT
        self.classes_path = DEFAULT_CLASSES
        self.input_dir: Optional[Path] = DEFAULT_INPUT_DIR if DEFAULT_INPUT_DIR.exists() else None
        self.output_dir: Optional[Path] = DEFAULT_OUTPUT_DIR

        self.class_names = load_class_names(self.classes_path)
        self.defect_groups = self.load_defect_groups()
        self.tpl_gray = None
        self.tpl_edge = None
        self.middle_rows: List[dict] = []
        self.preview_items: List[PreviewItem] = []
        self.current_item: Optional[PreviewItem] = None

        self.setWindowTitle("条形码缺陷生成器 - Qt5")
        self.resize(1680, 980)
        self.init_ui()
        self.load_template()
        self.refresh_defect_checkboxes()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)

        top_bar = QHBoxLayout()
        self.input_label = QLabel(f"输入图片目录：{self.input_dir}" if self.input_dir else "输入图片目录：未选择")
        self.output_label = QLabel(f"输出目录：{self.output_dir}" if self.output_dir else "输出目录：未选择")
        btn_input = QPushButton("选择输入图片目录")
        btn_output = QPushButton("选择输出目录")
        btn_input.clicked.connect(self.choose_input_dir)
        btn_output.clicked.connect(self.choose_output_dir)
        top_bar.addWidget(btn_input)
        top_bar.addWidget(self.input_label, 1)
        top_bar.addSpacing(16)
        top_bar.addWidget(btn_output)
        top_bar.addWidget(self.output_label, 1)
        root_layout.addLayout(top_bar)

        splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(splitter, 1)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        splitter.addWidget(left_panel)

        pipeline_group = QGroupBox("流程控制")
        pipeline_layout = QVBoxLayout(pipeline_group)
        self.btn_detect = QPushButton("1. 识别并筛选高匹配条形码ROI")
        self.btn_synthesize = QPushButton("2. 生成缺陷预览")
        self.btn_save = QPushButton("3. 保存输出到四个目录")
        self.btn_detect.clicked.connect(self.detect_middle_layer)
        self.btn_synthesize.clicked.connect(self.build_previews)
        self.btn_save.clicked.connect(self.save_outputs)
        pipeline_layout.addWidget(self.btn_detect)
        pipeline_layout.addWidget(self.btn_synthesize)
        pipeline_layout.addWidget(self.btn_save)
        left_layout.addWidget(pipeline_group)

        stats_group = QGroupBox("数量状态")
        stats_form = QFormLayout(stats_group)
        self.lab_total = QLabel("0")
        self.lab_avg = QLabel("-")
        self.lab_kept = QLabel("0")
        self.lab_preview = QLabel("0")
        stats_form.addRow("输入原图数量", self.lab_total)
        stats_form.addRow("平均阈值", self.lab_avg)
        stats_form.addRow("中间层保留数量", self.lab_kept)
        stats_form.addRow("当前预览数量", self.lab_preview)
        left_layout.addWidget(stats_group)

        defect_group = QGroupBox("可选缺陷类型（多选）")
        defect_layout = QVBoxLayout(defect_group)
        self.defect_scroll = QScrollArea()
        self.defect_scroll.setWidgetResizable(True)
        self.defect_widget = QWidget()
        self.defect_grid = QGridLayout(self.defect_widget)
        self.defect_scroll.setWidget(self.defect_widget)
        defect_layout.addWidget(self.defect_scroll)
        left_layout.addWidget(defect_group, 1)

        middle_group = QGroupBox("中间层图片列表")
        middle_layout = QVBoxLayout(middle_group)
        self.image_list = QListWidget()
        self.image_list.currentRowChanged.connect(self.on_image_selected)
        middle_layout.addWidget(self.image_list)
        left_layout.addWidget(middle_group, 1)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        splitter.addWidget(right_panel)

        preview_group = QGroupBox("Preview")
        preview_layout = QVBoxLayout(preview_group)
        self.preview_label = QLabel("请先识别并生成预览")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(900, 680)
        preview_layout.addWidget(self.preview_label)
        right_layout.addWidget(preview_group, 1)

        bottom_row = QHBoxLayout()
        info_group = QGroupBox("当前图片信息")
        info_layout = QFormLayout(info_group)
        self.lab_current = QLabel("-")
        self.lab_roi = QLabel("-")
        self.lab_score = QLabel("-")
        self.lab_defects = QLabel("0")
        info_layout.addRow("图片", self.lab_current)
        info_layout.addRow("ROI", self.lab_roi)
        info_layout.addRow("匹配分数", self.lab_score)
        info_layout.addRow("缺陷数量", self.lab_defects)
        bottom_row.addWidget(info_group, 1)

        defect_box_group = QGroupBox("当前图片缺陷列表")
        defect_box_layout = QVBoxLayout(defect_box_group)
        self.defect_list = QListWidget()
        self.defect_list.setSelectionMode(QAbstractItemView.SingleSelection)
        btn_remove = QPushButton("删除选中缺陷并更新标注")
        btn_remove.clicked.connect(self.remove_selected_defect)
        defect_box_layout.addWidget(self.defect_list)
        defect_box_layout.addWidget(btn_remove)
        bottom_row.addWidget(defect_box_group, 1)

        right_layout.addLayout(bottom_row)
        splitter.setSizes([420, 1160])

        self.status_bar = self.statusBar()
        self.update_status("请选择输入目录和输出目录")

    def update_status(self, text: str):
        self.status_bar.showMessage(text)

    def choose_input_dir(self):
        path = QFileDialog.getExistingDirectory(self, "选择待识别图片目录", str(DEFAULT_INPUT_DIR if DEFAULT_INPUT_DIR.exists() else REPO_ROOT))
        if path:
            self.input_dir = Path(path)
            self.input_label.setText(f"输入图片目录：{self.input_dir}")
            self.update_status("已选择输入目录")

    def choose_output_dir(self):
        path = QFileDialog.getExistingDirectory(self, "选择输出目录", str(self.output_dir or DEFAULT_OUTPUT_DIR))
        if path:
            self.output_dir = Path(path)
            self.output_label.setText(f"输出目录：{self.output_dir}")
            self.update_status("已选择输出目录")

    def load_template(self):
        if not self.template_path.exists():
            raise FileNotFoundError(f"模板不存在: {self.template_path}")
        tpl = imread_unicode(self.template_path, cv2.IMREAD_COLOR)
        if tpl is None:
            raise RuntimeError("模板图读取失败")
        self.tpl_gray = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
        self.tpl_edge = cv2.Canny(self.tpl_gray, 60, 180)

    def load_defect_groups(self) -> Dict[int, Tuple[str, List[Path]]]:
        groups: Dict[int, Tuple[str, List[Path]]] = {}
        if not self.defect_root.exists():
            return groups
        for cls_dir in sorted(self.defect_root.iterdir()):
            if not cls_dir.is_dir():
                continue
            m = re.match(r"^(\d+)_(.+)$", cls_dir.name)
            if not m:
                continue
            cls_id = int(m.group(1))
            cls_name = m.group(2)
            files = sorted(cls_dir.glob("*.png"))
            if files:
                groups[cls_id] = (cls_name, files)
        return groups

    def refresh_defect_checkboxes(self):
        for i in reversed(range(self.defect_grid.count())):
            item = self.defect_grid.itemAt(i)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.defect_checks: Dict[int, QCheckBox] = {}
        row = 0
        col = 0
        for cls_id, (cls_name, files) in sorted(self.defect_groups.items()):
            text = f"{cls_id:02d} {cls_name} ({len(files)})"
            cb = QCheckBox(text)
            if cls_id in {2, 3, 4, 6}:
                cb.setChecked(True)
            self.defect_checks[cls_id] = cb
            self.defect_grid.addWidget(cb, row, col)
            col += 1
            if col >= 2:
                row += 1
                col = 0

    def selected_defect_classes(self) -> List[int]:
        return [cls_id for cls_id, cb in self.defect_checks.items() if cb.isChecked()]

    def ensure_input_dir(self) -> bool:
        if self.input_dir is None or not self.input_dir.exists():
            QMessageBox.warning(self, "提示", "请先选择待识别图片目录")
            return False
        return True

    def detect_middle_layer(self):
        if not self.ensure_input_dir():
            return

        image_paths = sorted(
            [p for p in self.input_dir.iterdir() if p.suffix.lower() in {".bmp", ".jpg", ".jpeg", ".png", ".webp"}]
        )
        if not image_paths:
            QMessageBox.warning(self, "提示", "输入目录下没有可用图片")
            return

        rows = []
        scores = []
        self.update_status("正在识别条形码ROI...")
        QApplication.processEvents()

        for idx, img_path in enumerate(image_paths, start=1):
            img = imread_unicode(img_path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            bbox, score, method = detect_barcode_roi(img, self.tpl_gray, self.tpl_edge)
            if bbox is None:
                continue
            rows.append({
                "image_path": img_path,
                "bbox": bbox,
                "score": float(score),
                "method": method,
            })
            scores.append(float(score))
            if idx % 10 == 0:
                self.update_status(f"正在识别条形码ROI... {idx}/{len(image_paths)}")
                QApplication.processEvents()

        avg_score = float(np.mean(scores)) if scores else 0.0
        self.middle_rows = [row for row in rows if row["score"] >= avg_score]
        self.preview_items = []
        self.current_item = None
        self.image_list.clear()
        self.defect_list.clear()
        self.preview_label.setText("已完成中间层筛选，请继续生成缺陷预览")

        self.lab_total.setText(str(len(image_paths)))
        self.lab_avg.setText(f"{avg_score:.6f}")
        self.lab_kept.setText(str(len(self.middle_rows)))
        self.lab_preview.setText("0")
        self.lab_current.setText("-")
        self.lab_roi.setText("-")
        self.lab_score.setText("-")
        self.lab_defects.setText("0")

        self.update_status(f"识别完成：原图 {len(image_paths)} 张，中间层保留 {len(self.middle_rows)} 张")

    def build_previews(self):
        if not self.middle_rows:
            QMessageBox.warning(self, "提示", "请先完成条形码ROI识别与筛选")
            return

        selected_classes = self.selected_defect_classes()
        if not selected_classes:
            QMessageBox.warning(self, "提示", "请至少选择一种缺陷类型")
            return

        patch_pool = []
        for cls_id in selected_classes:
            cls_name, files = self.defect_groups[cls_id]
            for fp in files:
                patch_pool.append((cls_id, cls_name, fp))
        if not patch_pool:
            QMessageBox.warning(self, "提示", "当前选择的缺陷类型没有可用素材")
            return

        self.preview_items = []
        self.image_list.clear()
        self.defect_list.clear()
        self.update_status("正在生成预览...")
        QApplication.processEvents()

        for idx, row in enumerate(self.middle_rows, start=1):
            img = imread_unicode(row["image_path"], cv2.IMREAD_COLOR)
            if img is None:
                continue
            x, y, w, h = row["bbox"]
            generated = img.copy()
            original_labels = self.load_original_labels(row["image_path"].stem)
            defects = []

            add_n = random.randint(1, 3)
            for _ in range(add_n):
                cls_id, cls_name, patch_path = random.choice(patch_pool)
                patch = imread_unicode(patch_path, cv2.IMREAD_UNCHANGED)
                if patch is None:
                    continue
                patch_r = resize_patch_to_roi(patch, w, h)
                if patch_r is None:
                    continue
                ph, pw = patch_r.shape[:2]
                if x + w - pw - MIN_MARGIN <= x + MIN_MARGIN or y + h - ph - MIN_MARGIN <= y + MIN_MARGIN:
                    continue
                px = random.randint(x + MIN_MARGIN, x + w - pw - MIN_MARGIN)
                py = random.randint(y + MIN_MARGIN, y + h - ph - MIN_MARGIN)
                alpha_scale = random.uniform(*PATCH_ALPHA)
                bbox = overlay_rgba(generated, patch_r, px, py, alpha_scale)
                defects.append(DefectBox(cls_id=cls_id, cls_name=cls_name, bbox=bbox, patch_path=patch_path))

            item = PreviewItem(
                image_path=row["image_path"],
                original=img,
                generated=generated,
                roi_bbox=row["bbox"],
                score=row["score"],
                method=row["method"],
                original_labels=original_labels,
                defects=defects,
            )
            self.preview_items.append(item)
            self.image_list.addItem(f"{row['image_path'].name} | score={row['score']:.3f} | defects={len(defects)}")
            if idx % 10 == 0:
                self.update_status(f"正在生成预览... {idx}/{len(self.middle_rows)}")
                QApplication.processEvents()

        self.lab_preview.setText(str(len(self.preview_items)))
        if self.preview_items:
            self.image_list.setCurrentRow(0)
        self.update_status(f"预览生成完成：共 {len(self.preview_items)} 张")

    def load_original_labels(self, stem: str) -> List[str]:
        if self.input_dir is None:
            return []
        label_path = self.input_dir / f"{stem}.txt"
        if not label_path.exists():
            return []
        return [line.strip() for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]

    def on_image_selected(self, row: int):
        if row < 0 or row >= len(self.preview_items):
            self.current_item = None
            return
        self.current_item = self.preview_items[row]
        self.refresh_current_view()

    def refresh_current_view(self):
        if self.current_item is None:
            return
        item = self.current_item
        preview = item.generated.copy()
        x, y, w, h = item.roi_bbox
        cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 255, 0), 2)
        for idx, defect in enumerate(item.defects):
            x1, y1, x2, y2 = defect.bbox
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 255), 2)
            preview = draw_text_unicode(
                preview,
                f"{idx}:{defect.cls_name}",
                (x1, max(4, y1 - 24)),
                color=(0, 255, 255),
                font_size=20,
            )

        pixmap = array_to_pixmap(preview)
        scaled = pixmap.scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview_label.setPixmap(scaled)

        self.lab_current.setText(item.image_path.name)
        self.lab_roi.setText(str(item.roi_bbox))
        self.lab_score.setText(f"{item.score:.6f} / {item.method}")
        self.lab_defects.setText(str(len(item.defects)))

        self.defect_list.clear()
        for idx, defect in enumerate(item.defects):
            x1, y1, x2, y2 = defect.bbox
            self.defect_list.addItem(f"{idx} | C{defect.cls_id} | {defect.cls_name} | bbox=({x1},{y1},{x2},{y2})")

        current_row = self.image_list.currentRow()
        if current_row >= 0:
            self.image_list.item(current_row).setText(
                f"{item.image_path.name} | score={item.score:.3f} | defects={len(item.defects)}"
            )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.current_item is not None:
            self.refresh_current_view()

    def remove_selected_defect(self):
        if self.current_item is None:
            return
        idx = self.defect_list.currentRow()
        if idx < 0 or idx >= len(self.current_item.defects):
            QMessageBox.information(self, "提示", "请先在缺陷列表中选择一个要删除的缺陷")
            return
        defect = self.current_item.defects.pop(idx)
        self.current_item.generated = self.rebuild_generated(self.current_item)
        self.refresh_current_view()
        self.update_status(f"已删除缺陷：{defect.cls_name}")

    def rebuild_generated(self, item: PreviewItem) -> np.ndarray:
        generated = item.original.copy()
        for defect in item.defects:
            patch = imread_unicode(defect.patch_path, cv2.IMREAD_UNCHANGED)
            if patch is None:
                continue
            x1, y1, x2, y2 = defect.bbox
            target_w = max(1, x2 - x1)
            target_h = max(1, y2 - y1)
            interp = cv2.INTER_AREA if target_w < patch.shape[1] else cv2.INTER_LINEAR
            patch_r = cv2.resize(patch, (target_w, target_h), interpolation=interp)
            overlay_rgba(generated, patch_r, x1, y1, 1.0)
            defect.bbox = (x1, y1, x1 + target_w, y1 + target_h)
        return generated

    def save_outputs(self):
        if self.output_dir is None:
            QMessageBox.warning(self, "提示", "请先选择输出目录")
            return
        if not self.preview_items:
            QMessageBox.warning(self, "提示", "请先生成预览")
            return

        dir_original = self.output_dir / "original"
        dir_generated = self.output_dir / "generated"
        dir_labels = self.output_dir / "labels"
        dir_roi_preview = self.output_dir / "roi_preview"
        for d in (dir_original, dir_generated, dir_labels, dir_roi_preview):
            d.mkdir(parents=True, exist_ok=True)

        meta_lines = ["image,score,method,roi_x,roi_y,roi_w,roi_h,defect_count"]
        for idx, item in enumerate(self.preview_items, start=1):
            stem = item.image_path.stem
            suffix = item.image_path.suffix or ".bmp"
            imwrite_unicode(dir_original / f"{stem}{suffix}", item.original)
            imwrite_unicode(dir_generated / f"{stem}{suffix}", item.generated)

            H, W = item.generated.shape[:2]
            labels = item.labels(W, H)
            (dir_labels / f"{stem}.txt").write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")

            preview = item.generated.copy()
            x, y, w, h = item.roi_bbox
            cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 255, 0), 2)
            for idx2, defect in enumerate(item.defects):
                x1, y1, x2, y2 = defect.bbox
                cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 255), 2)
                preview = draw_text_unicode(
                    preview,
                    f"{idx2}:{defect.cls_name}",
                    (x1, max(4, y1 - 24)),
                    color=(0, 255, 255),
                    font_size=20,
                )
            imwrite_unicode(dir_roi_preview / f"{stem}_roi_preview.jpg", preview)

            meta_lines.append(f"{item.image_path.name},{item.score:.6f},{item.method},{x},{y},{w},{h},{len(item.defects)}")
            if idx % 10 == 0:
                self.update_status(f"正在保存输出... {idx}/{len(self.preview_items)}")
                QApplication.processEvents()

        (self.output_dir / "session_meta.csv").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")
        self.update_status("保存完成：已输出 original / generated / labels / roi_preview 四个目录")
        QMessageBox.information(self, "完成", "输出完成，已保存到四个目录：original、generated、labels、roi_preview")


def main():
    DEFAULT_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_DEFECT_ROOT.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    app = QApplication(sys.argv)
    win = BarcodeDefectGeneratorWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
