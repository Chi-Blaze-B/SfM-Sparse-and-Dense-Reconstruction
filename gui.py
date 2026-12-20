"""视频 / 图片集转 SfM 稀疏/稠密重建 — PySide6 图形界面。"""

import logging
import os
import sys
import threading
import time
import json
from html import escape as _html_escape
from pathlib import Path
from io import BytesIO
from typing import Optional, Dict, Any, List

import cv2
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import psutil

logger = logging.getLogger(__name__)


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def set_affinity_to_all_cores() -> None:
    try:
        p = psutil.Process(os.getpid())
        all_cpus = list(range(psutil.cpu_count()))
        p.cpu_affinity(all_cpus)
        logger.info("CPU 亲和性设置为 %d 个核心", len(all_cpus))
    except Exception as e:
        logger.warning("无法设置 CPU 亲和性: %s", e)


from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QFileDialog, QProgressBar, QTextEdit,
    QScrollArea, QMessageBox, QStackedWidget, QFormLayout, QListWidget,
    QFrame, QCheckBox, QProxyStyle, QStyle, QStyleFactory, QScrollBar,
)
from PySide6.QtCore import (
    Qt, QThread, Signal, QPoint, QPropertyAnimation, QTimer, QRectF, QEvent,
)
from PySide6.QtGui import (
    QPixmap, QImage, QFont, QColor, QPainter, QPen, QPainterPath, QTextCursor,
    QTextBlockFormat, QTextCharFormat,
)

from frames import extract_frames, import_images, list_images, exif_focal_ratio
try:
    from frame_cache import (
        get_image as _cached_get_image,
        configure as _configure_cache,
        cache_stats as _cache_stats,
    )
except ImportError:
    _cached_get_image = None
    _configure_cache = None
    _cache_stats = None
from poses import estimate_poses, CameraPose, FrameStatus
from exporter import (
    intr_from_K,
    check_intrinsics_resolution,
    write_ply,
    write_cameras_txt,
    write_intrinsics_json,
    report_extras,
)
import frame_meta


# ---- 设计系统 ----
# 色板：bg(#0a0c10) → bg_sidebar(#0e1116) → bg_panel(#131822) → bg_card(#161b23) 逐级提亮，
#       输入与日志用最底层；accent(#4c8dff) 是唯一强调色，success / danger / warning 仅作语义状态色。
# 按钮：在卡片底色上再提亮一档的 btn_bg + 明显描边，确保与面板/卡片可区分。
# 间距刻度：4 / 8 / 12 / 16 / 20 / 24（布局 margins / spacing 与 QSS padding 按刻度取值）。
# 圆角刻度：4（勾选指示器）/ 8（按钮、Tab 容器）/ 12（卡片、预览、日志）；
#       输入框与 Tab 按钮 6px、浮层与预览 10px、进度条 2px 属控件内部细节。
# 字体：Inter → Segoe UI Variable → Segoe UI → Microsoft YaHei UI → system-ui；
#       页面标题 18px SemiBold / 卡片标题 13px SemiBold / 正文与输入 12px / 辅助 11px / 日志 11px 等宽。
C = {
    "bg":                 "#0a0c10",
    "bg_sidebar":         "#0e1116",
    "bg_panel":           "#131822",
    "bg_card":            "#161b23",
    "bg_input":           "#0a0c10",
    "bg_hover":           "#1c2431",
    "bg_pressed":         "#0e131c",
    "bg_sunken":          "#141a24",
    "bg_log":             "#080a0e",
    "bg_popup":           "#171d27",
    "bg_item_hover":      "#1f2733",
    "border":             "#222a36",
    "border_light":       "#1a212b",
    "border_hover":       "#2f3947",
    "border_focus":       "#4c8dff",
    "text_primary":       "#e7ecf3",
    "text_secondary":     "#98a2b3",
    "text_muted":         "#5d6675",
    "text_log":           "#b8c2cf",
    "text_disabled":      "#6f7d90",
    "accent":             "#4c8dff",
    "accent_hover":       "#6ba0ff",
    "accent_pressed":     "#3a78e0",
    "accent_focus":       "#a9c8ff",
    "accent_text":        "#6ba0ff",
    "success":            "#34d399",
    "success_bg":         "#1c8a5f",
    "success_hover":      "#25a374",
    "success_pressed":    "#147250",
    "danger":             "#f87171",
    "danger_bg":          "#a12c2c",
    "danger_hover":       "#bb3737",
    "danger_pressed":     "#872323",
    "danger_fg":          "#fff1f1",
    "warning":            "#e5a84b",
    "purple":             "#6b7fa8",
    "point_cloud":        "#6b7fa8",
    "title":              "#e7ecf3",
    "btn_bg":             "#223044",
    "btn_hover":          "#2d3e56",
    "btn_pressed":        "#182333",
    "btn_border":         "#3b4e68",
    "btn_hover_border":   "#56769f",
    "btn_pressed_border": "#2c3b50",
    "btn_disabled_bg":    "#1a2230",
    "btn_disabled_fg":    "#6f7d90",
    "btn_disabled_border":"#2e3a4a",
    "tab_active":         "#283548",
    "tab_active_hover":   "#33445b",
    "tab_active_border":  "#46618a",
    "scrollbar_hover":    "#3a4453",
    "checkbox_disabled":  "#2a3a55",
    "on_accent":          "#ffffff",
}

FONT_SANS = 'Inter, "Segoe UI Variable", "Segoe UI", "Microsoft YaHei UI", system-ui, sans-serif'
FONT_MONO = '"JetBrains Mono", "Consolas", monospace'

RADIUS_XS = 2
RADIUS_SM = 4
RADIUS_INPUT = 6
RADIUS_BTN = 8
RADIUS_LG = 10
RADIUS_CARD = 12

SPACING_1 = 4
SPACING_2 = 8
SPACING_3 = 12
SPACING_4 = 16
SPACING_5 = 20
SPACING_6 = 24
FORM_LABEL_WIDTH = 92

# StyledLabel 的 font_size 语义保持旧调用习惯（9/10 辅助、11 正文、12 卡片标题、14 页内标题、18 页面标题）
_LABEL_PX = {9: 11, 10: 11, 11: 12, 12: 13, 13: 13, 14: 15, 15: 15, 16: 16, 18: 18}


def label_qss(color=None, font_size=11, bold=False) -> str:
    px = _LABEL_PX.get(int(font_size), int(font_size))
    weight = 600 if bold else 400
    tracking = " letter-spacing: 0.2px;" if bold else ""
    return (
        f"color: {color or C['text_secondary']}; font-size: {px}px; "
        f"font-weight: {weight};{tracking} font-family: {FONT_SANS};"
    )


def card_bg():
    return (
        f"RoundedCard {{ background-color: {C['bg_card']}; "
        f"border: 1px solid {C['border']}; border-radius: {RADIUS_CARD}px; }}"
    )


def line_edit_qss(selector="QLineEdit") -> str:
    return f"""
        {selector} {{
            background-color: {C['bg_input']}; color: {C['text_primary']};
            border: 1px solid {C['border']}; border-radius: {RADIUS_INPUT}px;
            padding: 8px 12px; font-size: 12px; font-weight: 400;
            font-family: {FONT_SANS};
            selection-background-color: {C['accent']}; selection-color: {C['on_accent']};
        }}
        {selector}:hover {{ border-color: {C['border_hover']}; }}
        {selector}:focus {{ border: 2px solid {C['border_focus']}; padding: 7px 11px; }}
        {selector}:disabled {{
            color: {C['btn_disabled_fg']}; background-color: {C['btn_disabled_bg']};
            border-color: {C['btn_disabled_border']};
        }}
    """


def _spin_button_qss() -> str:
    return f"""
        QPushButton {{
            background-color: {C['btn_bg']}; color: {C['text_primary']};
            border: 1px solid {C['btn_border']}; border-radius: {RADIUS_SM}px;
            font-size: 12px; font-weight: 500; padding: 0;
            font-family: {FONT_SANS};
        }}
        QPushButton:focus {{ border: 1px solid {C['border_focus']}; color: {C['accent_text']}; }}
        QPushButton:hover {{
            background-color: {C['btn_hover']}; border-color: {C['btn_hover_border']};
            color: {C['accent_text']};
        }}
        QPushButton:pressed {{
            background-color: {C['btn_pressed']}; border-color: {C['btn_pressed_border']};
            color: {C['accent_text']};
        }}
        QPushButton:disabled {{
            color: {C['btn_disabled_fg']}; background-color: {C['btn_disabled_bg']};
            border-color: {C['btn_disabled_border']};
        }}
    """


def _spin_edit_qss() -> str:
    return f"""
        QLineEdit {{
            background-color: {C['bg_input']}; color: {C['text_primary']};
            border: 1px solid {C['border']}; border-radius: {RADIUS_INPUT}px;
            padding: 2px 4px; font-size: 12px; font-weight: 400;
            font-family: {FONT_SANS};
            selection-background-color: {C['accent']}; selection-color: {C['on_accent']};
        }}
        QLineEdit:hover {{ border-color: {C['border_hover']}; }}
        QLineEdit:focus {{ border: 2px solid {C['border_focus']}; padding: 1px 3px; }}
        QLineEdit:disabled {{
            color: {C['btn_disabled_fg']}; background-color: {C['btn_disabled_bg']};
            border-color: {C['btn_disabled_border']};
        }}
    """


def button_qss(bg, fg, border, hover_bg, hover_border, pressed_bg, pressed_border,
               focus_border, fg_hover=None, radius=RADIUS_BTN, font_size=12,
               font_weight=500) -> str:
    fg_hover = fg_hover or fg
    return f"""
        QPushButton {{
            background-color: {bg}; color: {fg};
            border: 1px solid {border}; border-radius: {radius}px;
            padding: 8px 16px; font-size: {font_size}px; font-weight: {font_weight};
            font-family: {FONT_SANS};
        }}
        QPushButton:focus {{ border-color: {focus_border}; }}
        QPushButton:hover {{ background-color: {hover_bg}; border-color: {hover_border}; color: {fg_hover}; }}
        QPushButton:pressed {{ background-color: {pressed_bg}; border-color: {pressed_border}; }}
        QPushButton:disabled {{
            background-color: {C['btn_disabled_bg']}; color: {C['btn_disabled_fg']};
            border-color: {C['btn_disabled_border']};
        }}
    """


COMBO_QSS = f"""
    QWidget#styledCombo {{
        background-color: {C['bg_input']}; border: 1px solid {C['border']};
        border-radius: {RADIUS_INPUT}px;
    }}
    QWidget#styledCombo:hover {{ border-color: {C['border_hover']}; }}
    QWidget#styledCombo[open="true"] {{ border-color: {C['border_focus']}; }}
    QWidget#styledCombo:disabled {{ background-color: {C['bg_panel']}; border-color: {C['border_light']}; }}
    QLabel#comboDisplay {{
        background-color: transparent; color: {C['text_primary']};
        border: none; padding: 8px 4px 8px 12px; font-size: 12px;
        font-weight: 400; font-family: {FONT_SANS};
    }}
    QLabel#comboDisplay:disabled {{ color: {C['text_disabled']}; }}
    QPushButton#comboArrow {{
        background-color: transparent; color: {C['text_secondary']};
        border: none; border-radius: {RADIUS_SM}px;
        font-size: 11px; font-weight: 400; padding: 0; font-family: {FONT_SANS};
    }}
    QPushButton#comboArrow:focus {{ border: 1px solid {C['border_focus']}; color: {C['text_primary']}; }}
    QPushButton#comboArrow:hover {{
        background-color: {C['bg_item_hover']}; color: {C['text_primary']};
    }}
    QPushButton#comboArrow:pressed {{ background-color: {C['bg_pressed']}; color: {C['accent_text']}; }}
    QPushButton#comboArrow:disabled {{ color: {C['text_disabled']}; }}
"""

TAB_QSS = f"""
    QFrame#tabPill {{
        background-color: {C['bg_panel']};
        border: 1px solid {C['border_light']};
        border-radius: {RADIUS_BTN}px;
    }}
    QPushButton#tabBtnActive {{
        background-color: {C['tab_active']}; color: {C['text_primary']};
        border: 1px solid {C['tab_active_border']}; border-radius: {RADIUS_INPUT}px;
        padding: 6px 14px; font-size: 12px; font-weight: 600;
        font-family: {FONT_SANS};
    }}
    QPushButton#tabBtnActive:focus {{ border-color: {C['border_focus']}; }}
    QPushButton#tabBtnActive:hover {{ background-color: {C['tab_active_hover']}; }}
    QPushButton#tabBtnActive:pressed {{ background-color: {C['bg_pressed']}; }}
    QPushButton#tabBtnActive:disabled {{ color: {C['text_disabled']}; border-color: {C['border_light']}; }}
    QPushButton#tabBtnInactive {{
        background-color: transparent; color: {C['text_secondary']};
        border: 1px solid transparent; border-radius: {RADIUS_INPUT}px;
        padding: 6px 14px; font-size: 12px; font-weight: 500;
        font-family: {FONT_SANS};
    }}
    QPushButton#tabBtnInactive:focus {{ border-color: {C['border_focus']}; }}
    QPushButton#tabBtnInactive:hover {{
        background-color: {C['btn_bg']}; color: {C['text_primary']};
        border-color: {C['btn_border']};
    }}
    QPushButton#tabBtnInactive:pressed {{ background-color: {C['bg_pressed']}; }}
    QPushButton#tabBtnInactive:disabled {{ color: {C['text_disabled']}; }}
"""

SPIN_BTN_QSS = _spin_button_qss()
SPIN_EDIT_QSS = _spin_edit_qss()


# 全局代理样式：QSS 无图片资源时无法在 checked 指示器上绘制勾选标记，
# 因此复选框指示器由 QPainter 自绘（尺寸、hover / focus / disabled / checked 全部显式处理）。
class AppStyle(QProxyStyle):
    """Fusion 代理样式，仅自绘 QCheckBox 指示器。"""

    def __init__(self):
        super().__init__(QStyleFactory.create("Fusion"))

    def pixelMetric(self, metric, option=None, widget=None):
        if metric in (QStyle.PM_IndicatorWidth, QStyle.PM_IndicatorHeight):
            return 14
        if metric == QStyle.PM_CheckBoxLabelSpacing:
            return SPACING_2
        return super().pixelMetric(metric, option, widget)

    def drawPrimitive(self, element, option, painter, widget=None):
        if element in (QStyle.PE_IndicatorCheckBox,
                       QStyle.PE_IndicatorItemViewItemCheck):
            self._draw_check(option, painter)
            return
        super().drawPrimitive(element, option, painter, widget)

    def _draw_check(self, option, painter):
        st = option.state
        enabled = bool(st & QStyle.State_Enabled)
        hover = bool(st & QStyle.State_MouseOver)
        on = bool(st & QStyle.State_On)
        down = bool(st & QStyle.State_Sunken)
        focus = bool(st & QStyle.State_HasFocus)

        size = 14.0
        x = option.rect.x() + (option.rect.width() - size) / 2.0
        y = option.rect.y() + (option.rect.height() - size) / 2.0
        box = QRectF(x + 0.5, y + 0.5, size - 1.0, size - 1.0)

        if not enabled:
            bg = QColor(C["checkbox_disabled"]) if on else QColor(C["bg_sidebar"])
            border = QColor(C["checkbox_disabled"]) if on else QColor(C["border_light"])
        elif on:
            bg = QColor(C["accent_pressed"] if down else
                        (C["accent_hover"] if hover else C["accent"]))
            border = QColor(C["accent_focus"]) if focus else bg
        else:
            bg = QColor(C["bg_sunken"] if down else C["bg_input"])
            if focus or hover:
                border = QColor(C["border_focus"])
            else:
                border = QColor(C["border_hover"])

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(QPen(border, 1.0))
        painter.setBrush(bg)
        painter.drawRoundedRect(box, RADIUS_SM, RADIUS_SM)
        if on:
            pen = QPen(QColor(C["text_log"]) if not enabled else QColor(C["on_accent"]), 1.8)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            path = QPainterPath()
            path.moveTo(x + 3.6, y + 7.3)
            path.lineTo(x + 5.9, y + 9.6)
            path.lineTo(x + 10.5, y + 4.4)
            painter.drawPath(path)
        painter.restore()


# ---- 自定义控件 ----
class RoundedCard(QFrame):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(card_bg())
        self.setContentsMargins(0, 0, 0, 0)


class StyledLabel(QLabel):
    def __init__(self, text="", font_size=11, color=None, bold=False, parent=None):
        super().__init__(text, parent)
        self.setStyleSheet(label_qss(color or C["text_secondary"], font_size, bold))


class StyledSpinBox(QWidget):

    valueChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._value = 0
        self._min_val = 0
        self._max_val = 9999
        self._single_step = 1

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SPACING_1)

        self._btn_down = QPushButton("−", self)
        self._btn_down.setFixedSize(22, 26)
        self._btn_down.setCursor(Qt.PointingHandCursor)
        self._btn_down.setStyleSheet(SPIN_BTN_QSS)
        self._btn_down.clicked.connect(self._decrement)

        self._edit = QLineEdit(self)
        self._edit.setAlignment(Qt.AlignCenter)
        self._edit.setMaxLength(12)
        self._edit.setText(str(self._value))
        self._edit.setStyleSheet(SPIN_EDIT_QSS)
        self._edit.returnPressed.connect(self._commit_value)

        self._btn_up = QPushButton("+", self)
        self._btn_up.setFixedSize(22, 26)
        self._btn_up.setCursor(Qt.PointingHandCursor)
        self._btn_up.setStyleSheet(SPIN_BTN_QSS)
        self._btn_up.clicked.connect(self._increment)

        layout.addWidget(self._btn_down)
        layout.addWidget(self._edit)
        layout.addWidget(self._btn_up)
        layout.addStretch(1)

        self._apply_edit_width()

    def _apply_edit_width(self):
        lo_txt = str(self._min_val)
        hi_txt = str(self._max_val)
        widest = lo_txt if len(lo_txt) > len(hi_txt) else hi_txt
        fm = self._edit.fontMetrics()
        text_w = fm.horizontalAdvance(widest)
        self._edit.setFixedWidth(max(int(text_w + 22), 56))

    def _increment(self):
        self._set_value(min(self._value + self._single_step, self._max_val))

    def _decrement(self):
        self._set_value(max(self._value - self._single_step, self._min_val))

    def _set_value(self, val):
        if val != self._value:
            self._value = val
            self._edit.setText(str(val))
            self.valueChanged.emit(val)

    def _commit_value(self):
        try:
            val = int(self._edit.text())
            self._set_value(max(self._min_val, min(self._max_val, val)))
        except ValueError:
            self._edit.setText(str(self._value))

    def setValue(self, val):
        self._set_value(max(self._min_val, min(self._max_val, val)))

    def value(self):
        return self._value

    def setRange(self, lo, hi):
        self._min_val = lo
        self._max_val = hi
        self._apply_edit_width()

    def setSingleStep(self, step):
        self._single_step = step


class StyledDoubleSpinBox(QWidget):

    valueChanged = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._value = 0.0
        self._min_val = 0.0
        self._max_val = 9999.0
        self._single_step = 1.0

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SPACING_1)

        self._btn_down = QPushButton("−")
        self._btn_down.setFixedSize(22, 26)
        self._btn_down.setCursor(Qt.PointingHandCursor)
        self._btn_down.setStyleSheet(SPIN_BTN_QSS)
        self._btn_down.clicked.connect(self._decrement)

        self._edit = QLineEdit()
        self._edit.setAlignment(Qt.AlignCenter)
        self._edit.setMaxLength(12)
        self._edit.setText(str(self._value))
        self._edit.setStyleSheet(SPIN_EDIT_QSS)
        self._edit.returnPressed.connect(self._commit_value)

        self._btn_up = QPushButton("+")
        self._btn_up.setFixedSize(22, 26)
        self._btn_up.setCursor(Qt.PointingHandCursor)
        self._btn_up.setStyleSheet(SPIN_BTN_QSS)
        self._btn_up.clicked.connect(self._increment)

        layout.addWidget(self._btn_down)
        layout.addWidget(self._edit)
        layout.addWidget(self._btn_up)
        layout.addStretch(1)

        self._apply_edit_width()

    def _apply_edit_width(self):
        def _fmt(v):
            return f"{v:g}"
        lo_txt = _fmt(self._min_val)
        hi_txt = _fmt(self._max_val)
        widest = lo_txt if len(lo_txt) > len(hi_txt) else hi_txt
        fm = self._edit.fontMetrics()
        text_w = fm.horizontalAdvance(widest)
        self._edit.setFixedWidth(max(int(text_w + 22), 56))

    def _increment(self):
        self._set_value(min(self._value + self._single_step, self._max_val))

    def _decrement(self):
        self._set_value(max(self._value - self._single_step, self._min_val))

    def _set_value(self, val):
        if abs(val - self._value) > 1e-10:
            self._value = val
            self._edit.setText(f"{val:g}")
            self.valueChanged.emit(val)

    def _commit_value(self):
        try:
            val = float(self._edit.text())
            self._set_value(max(self._min_val, min(self._max_val, val)))
        except ValueError:
            self._edit.setText(str(self._value))

    def setValue(self, val):
        self._set_value(max(self._min_val, min(self._max_val, val)))

    def value(self):
        return self._value

    def setRange(self, lo, hi):
        self._min_val = lo
        self._max_val = hi
        self._apply_edit_width()

    def setSingleStep(self, step):
        self._single_step = step


class StyledComboBox(QWidget):
    """自绘下拉框，弹出独立 QFrame 列表。"""

    currentTextChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items = []
        self._current_index = -1
        self.setObjectName("styledCombo")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(COMBO_QSS)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._display = QLabel("—")
        self._display.setObjectName("comboDisplay")
        self._display.setAlignment(Qt.AlignVCenter)
        layout.addWidget(self._display, stretch=1)

        self._arrow_btn = QPushButton("▼")
        self._arrow_btn.setObjectName("comboArrow")
        self._arrow_btn.setFixedSize(28, 30)
        self._arrow_btn.setCursor(Qt.PointingHandCursor)
        self._arrow_btn.clicked.connect(self._toggle_popup)
        layout.addWidget(self._arrow_btn)

        self._popup = QFrame(None, Qt.Popup | Qt.FramelessWindowHint)
        self._popup.setWindowFlags(Qt.Popup | Qt.FramelessWindowHint)
        self._popup.setAttribute(Qt.WA_TranslucentBackground, True)
        self._popup.setStyleSheet("QFrame { background: transparent; border: none; }")
        self._popup.installEventFilter(self)
        pl = QVBoxLayout(self._popup)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(0)

        self._list_widget = QListWidget()
        self._list_widget.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._list_widget.setStyleSheet(f"""
            QListWidget {{
                background-color: {C['bg_popup']}; color: {C['text_primary']};
                border: 1px solid {C['border']}; border-radius: {RADIUS_LG}px;
                padding: 4px; font-size: 12px; font-family: {FONT_SANS};
                outline: none;
            }}
            QListWidget::item {{
                min-height: 26px; padding: 6px 10px; border-radius: {RADIUS_INPUT}px;
                color: {C['text_primary']};
            }}
            QListWidget::item:selected {{ background-color: {C['accent']}; color: {C['on_accent']}; }}
            QListWidget::item:hover:!selected {{ background-color: {C['bg_item_hover']}; color: {C['text_primary']}; }}
            QListWidget::item:disabled {{ color: {C['text_muted']}; }}
        """)
        self._list_widget.currentRowChanged.connect(self._on_select)
        pl.addWidget(self._list_widget)

        self._anim = QPropertyAnimation(self._popup, b"windowOpacity")
        self._anim.setDuration(120)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._is_open = False

    def addItems(self, items):
        self._items = list(items)
        self._list_widget.clear()
        for item in items:
            self._list_widget.addItem(item)
        if items:
            self.setCurrentIndex(0)

    def setCurrentIndex(self, idx):
        if 0 <= idx < len(self._items):
            self._current_index = idx
            self._display.setText(self._items[idx])
            self._list_widget.setCurrentRow(idx)

    def currentIndex(self):
        return self._current_index

    def currentText(self):
        return self._items[self._current_index] if 0 <= self._current_index < len(self._items) else ""

    def _toggle_popup(self):
        if self._is_open:
            self._close_popup()
        else:
            self._open_popup()

    def _open_popup(self):
        scr = QApplication.primaryScreen().geometry()
        pos = self.mapToGlobal(QPoint(0, self.height()))
        self._popup.show()
        self._popup.raise_()
        self._popup.activateWindow()

        ih = self._list_widget.sizeHintForRow(0) + 4
        v = min(len(self._items), 5)
        ph = v * ih + 8
        self._popup.resize(self._display.width() + 28, ph)

        x, y = pos.x(), pos.y()
        if x + self._popup.width() > scr.right():
            x = scr.right() - self._popup.width()
        if y + self._popup.height() > scr.bottom():
            y = pos.y() - self._popup.height()
        if y < scr.top():
            y = pos.y()
        self._popup.move(x, y)

        self._popup.setWindowOpacity(0.0)
        self._anim.start()
        self._is_open = True
        self.setProperty("open", True)
        self.style().unpolish(self)
        self.style().polish(self)
        self._list_widget.setFocus(Qt.PopupFocusReason)

    def _close_popup(self):
        self._popup.hide()
        self._is_open = False
        self.setProperty("open", False)
        self.style().unpolish(self)
        self.style().polish(self)

    def eventFilter(self, obj, event):
        # 点外部或 Esc 时 Qt::Popup 会被系统直接隐藏，不走 _close_popup，这里同步复位边框态
        if obj is self._popup and event.type() in (QEvent.Hide, QEvent.Close):
            self._is_open = False
            if self.property("open"):
                self.setProperty("open", False)
                self.style().unpolish(self)
                self.style().polish(self)
        return super().eventFilter(obj, event)

    def _on_select(self, row):
        if 0 <= row < len(self._items):
            self._current_index = row
            self._display.setText(self._items[row])
            self.currentTextChanged.emit(self._items[row])
            self._close_popup()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape and self._is_open:
            self._close_popup()
        elif e.key() in (Qt.Key_Down, Qt.Key_Up, Qt.Key_Enter, Qt.Key_Space) and not self._is_open:
            self._open_popup()
        else:
            super().keyPressEvent(e)


class StyledButton(QPushButton):
    def __init__(self, text, bg_color=C["btn_bg"], hover_color=None, radius=RADIUS_BTN,
                 font_size=12, parent=None, *, border_color=None,
                 hover_border_color=None, pressed_color=None,
                 pressed_border_color=None, text_color=None,
                 hover_text_color=None, focus_border_color=None,
                 font_weight=500):
        super().__init__(text, parent)
        self.setCursor(Qt.PointingHandCursor)
        fg = text_color or C["text_primary"]
        self.setStyleSheet(button_qss(
            bg=bg_color,
            fg=fg,
            border=border_color or C["btn_border"],
            hover_bg=hover_color or C["btn_hover"],
            hover_border=hover_border_color or C["btn_hover_border"],
            pressed_bg=pressed_color or C["btn_pressed"],
            pressed_border=pressed_border_color or C["btn_pressed_border"],
            focus_border=focus_border_color or C["border_focus"],
            fg_hover=hover_text_color or fg,
            radius=radius,
            font_size=font_size,
            font_weight=font_weight,
        ))


class AccentButton(StyledButton):
    def __init__(self, text, parent=None):
        super().__init__(
            text, C["accent"], C["accent_hover"], parent=parent,
            border_color=C["accent"], hover_border_color=C["accent_hover"],
            pressed_color=C["accent_pressed"],
            pressed_border_color=C["accent_pressed"],
            text_color=C["on_accent"], hover_text_color=C["on_accent"],
            focus_border_color=C["accent_focus"], font_weight=600,
        )


class SuccessButton(StyledButton):
    def __init__(self, text, parent=None):
        super().__init__(
            text, C["success_bg"], C["success_hover"], parent=parent,
            border_color=C["success_hover"],
            hover_border_color=C["success"],
            pressed_color=C["success_pressed"],
            pressed_border_color=C["success_pressed"],
            text_color=C["on_accent"], hover_text_color=C["on_accent"],
            focus_border_color=C["success"], font_weight=600,
        )


class DangerButton(StyledButton):
    def __init__(self, text, parent=None):
        super().__init__(
            text, C["danger_bg"], C["danger_hover"], parent=parent,
            border_color=C["danger_hover"], hover_border_color=C["danger"],
            pressed_color=C["danger_pressed"],
            pressed_border_color=C["danger_pressed"],
            text_color=C["danger_fg"], hover_text_color=C["danger_fg"],
            focus_border_color=C["danger"], font_weight=600,
        )


class ThinProgressBar(QProgressBar):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(4)
        self.setTextVisible(False)
        self.setValue(0)
        self.setStyleSheet(f"""
            QProgressBar {{
                background-color: {C["border_light"]}; border: none;
                border-radius: {RADIUS_XS}px;
            }}
            QProgressBar::chunk {{
                background-color: {C["accent"]}; border-radius: {RADIUS_XS}px;
            }}
        """)


class StatusDot(QWidget):
    """状态圆点：idle 灰，running/done 绿，error 红；非 idle 时带 20% 透明度光环。"""

    def __init__(self, status="idle", parent=None):
        super().__init__(parent)
        self.setFixedSize(10, 10)
        self.status = status
        self._colors = {"idle": C["text_muted"], "running": C["success"], "error": C["danger"], "done": C["success"]}
        self.color = self._colors[status]

    def set_status(self, s):
        self.status = s
        self.color = self._colors.get(s, C["text_muted"])
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        if self.status != "idle":
            glow = QColor(self.color)
            glow.setAlpha(48)
            p.setBrush(glow)
            p.drawEllipse(0, 0, 10, 10)
        p.setBrush(QColor(self.color))
        p.drawEllipse(2, 2, 6, 6)


class LogViewer(QTextEdit):
    _LINE_COLORS = (
        ("[ERR]", C["danger"]),
        ("[ERROR]", C["danger"]),
        ("[WARN]", C["warning"]),
        ("[OK]", C["success"]),
        ("[DONE]", C["success"]),
        ("[STOP]", C["text_secondary"]),
    )
    _LINE_HEIGHT = 155.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        f = QFont()
        f.setFamilies(["JetBrains Mono", "Consolas", "monospace"])
        f.setPixelSize(11)
        self.setFont(f)
        self.setStyleSheet(f"""
            QTextEdit {{
                background-color: {C["bg_log"]}; color: {C["text_log"]};
                border: 1px solid {C["border_light"]}; border-radius: {RADIUS_LG}px;
                padding: 12px 14px; font-family: {FONT_MONO}; font-size: 11px;
                selection-background-color: {C["accent"]}; selection-color: {C["on_accent"]};
            }}
            QTextEdit:focus {{ border-color: {C["border_hover"]}; }}
        """)

    def _line_color(self, msg):
        stripped = msg.lstrip()
        for prefix, color in self._LINE_COLORS:
            if stripped.startswith(prefix):
                return color
        return None

    def _apply_line_height(self, start_block: int) -> None:
        """给新插入的段落设置 1.55 倍行距（QSS 不支持 line-height）。"""
        block = self.document().findBlockByNumber(max(0, start_block))
        height_type = QTextBlockFormat.ProportionalHeight.value
        while block.isValid():
            fmt = block.blockFormat()
            fmt.setLineHeight(self._LINE_HEIGHT, height_type)
            QTextCursor(block).setBlockFormat(fmt)
            block = block.next()

    def append_log(self, msg):
        color = self._line_color(msg)
        doc = self.document()
        if color is None:
            start_block = doc.lastBlock().blockNumber()
            plain_fmt = QTextCharFormat()
            plain_fmt.setForeground(QColor(C["text_log"]))
            self.setCurrentCharFormat(plain_fmt)
            self.append(msg)
            self._apply_line_height(start_block)
        else:
            cur = self.textCursor()
            cur.movePosition(QTextCursor.End)
            if not doc.isEmpty():
                cur.insertBlock()
            lead = len(msg) - len(msg.lstrip(" "))
            body = "&nbsp;" * lead + _html_escape(msg[lead:]).replace("\n", "<br>")
            cur.insertHtml(
                f'<span style="color:{color}; white-space:pre-wrap;">{body}</span>')
            self.setTextCursor(cur)
            self._apply_line_height(doc.lastBlock().blockNumber())
        sb = self.verticalScrollBar()
        sb.setValue(sb.maximum())


class PreviewImage(QLabel):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 260)
        self.setMaximumSize(560, 380)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(f"""
            QLabel {{
                background-color: {C['bg']}; border: 1px solid {C['border_light']};
                border-radius: {RADIUS_LG}px; color: {C['text_muted']};
                font-size: 12px; font-family: {FONT_SANS};
            }}
        """)
        self.setText("选择视频或图片集以预览")

    def set_image(self, img):
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, c = img.shape
        qimg = QImage(img.tobytes(), w, h, w * c, QImage.Format_RGB888)
        self.setPixmap(QPixmap.fromImage(qimg).scaled(self.width() - 4, self.height() - 4, Qt.KeepAspectRatio, Qt.SmoothTransformation))


# ---- 轨迹与点云可视化 ----
class TrajectoryPage(QWidget):
    """相机轨迹与稀疏点云两幅 matplotlib 图。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(SPACING_3)

        header = QHBoxLayout()
        header.addWidget(StyledLabel("重建结果", font_size=14, bold=True, color=C["title"]))
        header.addStretch()
        self.stat_label = StyledLabel("等待重建…", font_size=11, color=C["text_muted"])
        header.addWidget(self.stat_label)
        layout.addLayout(header)

        tc = RoundedCard()
        tl = QVBoxLayout(tc)
        tl.setContentsMargins(16, 14, 16, 14)
        tl.setSpacing(SPACING_2)
        tl.addWidget(StyledLabel("相机轨迹（XZ 平面，俯视）", font_size=12, bold=True, color=C["text_primary"]))
        self.traj_image = QLabel()
        self.traj_image.setAlignment(Qt.AlignCenter)
        self.traj_image.setMinimumHeight(240)
        self.traj_image.setStyleSheet(f"""
            QLabel {{
                background-color: {C['bg']}; border: 1px solid {C['border_light']};
                border-radius: {RADIUS_LG}px; color: {C['text_muted']};
                font-size: 12px; font-family: {FONT_SANS};
            }}
        """)
        self.traj_image.setText("暂无数据")
        tl.addWidget(self.traj_image, stretch=1)
        layout.addWidget(tc, stretch=1)

        pc = RoundedCard()
        pl = QVBoxLayout(pc)
        pl.setContentsMargins(16, 14, 16, 14)
        pl.setSpacing(SPACING_2)
        pl.addWidget(StyledLabel("稀疏点云（XZ 平面投影）", font_size=12, bold=True, color=C["text_primary"]))
        self.pc_image = QLabel()
        self.pc_image.setAlignment(Qt.AlignCenter)
        self.pc_image.setMinimumHeight(240)
        self.pc_image.setStyleSheet(f"""
            QLabel {{
                background-color: {C['bg']}; border: 1px solid {C['border_light']};
                border-radius: {RADIUS_LG}px; color: {C['text_muted']};
                font-size: 12px; font-family: {FONT_SANS};
            }}
        """)
        self.pc_image.setText("暂无数据")
        pl.addWidget(self.pc_image, stretch=1)
        layout.addWidget(pc, stretch=1)

        self._mpl_style = {
            "figure.facecolor": C["bg"],
            "axes.facecolor": C["bg"],
            "axes.edgecolor": C["border"],
            "axes.labelcolor": C["text_secondary"],
            "axes.titlecolor": C["title"],
            "text.color": C["text_secondary"],
            "xtick.color": C["text_muted"],
            "ytick.color": C["text_muted"],
            "grid.color": C["border_light"],
            "grid.alpha": 0.9,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei UI", "Segoe UI", "DejaVu Sans"],
            "font.size": 10,
            "lines.linewidth": 2.2,
            "lines.markersize": 4,
        }

    def update_from_sfm(self, poses: List[Optional[CameraPose]],
                        xyz: Optional[np.ndarray],
                        keyframes: Optional[List[int]] = None,
                        loop_closures: Optional[List] = None,
                        frame_status: Optional[List[str]] = None):
        centers = []
        for p in poses:
            if p is None:
                continue
            centers.append(p.center)
        centers = np.asarray(centers, dtype=np.float64) if centers else np.empty((0, 3))

        n_cam = len(centers)
        n_pts = 0 if xyz is None else int(xyz.shape[0])
        n_kf = len(keyframes) if keyframes else 0
        n_loop = len(loop_closures) if loop_closures else 0
        n_lost = 0
        if frame_status:
            n_lost = sum(1 for s in frame_status
                         if s in (FrameStatus.LOST, FrameStatus.INVALID))
        self.stat_label.setText(
            f"相机 {n_cam} · 关键帧 {n_kf} · 点 {n_pts} · 回环 {n_loop} · 丢失 {n_lost}"
        )

        self._render_trajectory_chart(centers)
        self._render_pointcloud_chart(centers, xyz)

    def _render_trajectory_chart(self, centers: np.ndarray):
        with plt.style.context(self._mpl_style):
            fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
            fig.patch.set_facecolor(C["bg"])
            ax.set_facecolor(C["bg"])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if centers.shape[0] < 2:
                ax.text(0.5, 0.5, "暂无数据", transform=ax.transAxes,
                        ha="center", va="center", color=C["text_muted"], fontsize=12)
            else:
                xs = centers[:, 0]
                zs = centers[:, 2]
                ax.plot(xs, zs, color=C["accent"], linewidth=1.6, alpha=0.9,
                        marker="o", markersize=3, markeredgewidth=0)
                ax.scatter([xs[0]], [zs[0]], c=C["success"], s=42, zorder=5,
                           edgecolors=C["bg"], linewidths=1.0, label="起点")
                ax.scatter([xs[-1]], [zs[-1]], c=C["danger"], s=42, zorder=5,
                           edgecolors=C["bg"], linewidths=1.0, label="终点")
                ax.set_xlabel("X", color=C["text_secondary"], fontsize=11, labelpad=8)
                ax.set_ylabel("Z", color=C["text_secondary"], fontsize=11, labelpad=8)
                ax.set_title(f"相机轨迹 · {centers.shape[0]} 个位姿",
                             color=C["title"], fontsize=13, pad=12)
                ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.9)
                ax.set_aspect("equal", adjustable="datalim")
                ax.legend(facecolor=C["bg_card"], edgecolor=C["border"],
                          labelcolor=C["text_secondary"], fontsize=9, loc="best")

            fig.tight_layout()
            self._set_pixmap(self.traj_image, fig)
            plt.close(fig)

    def _render_pointcloud_chart(self, centers: np.ndarray, xyz: Optional[np.ndarray]):
        with plt.style.context(self._mpl_style):
            fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
            fig.patch.set_facecolor(C["bg"])
            ax.set_facecolor(C["bg"])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if xyz is None or xyz.shape[0] == 0:
                ax.text(0.5, 0.5, "暂无数据", transform=ax.transAxes,
                        ha="center", va="center", color=C["text_muted"], fontsize=12)
            else:
                pts = np.asarray(xyz, dtype=np.float64)
                # 超过 20000 点先采样，避免散点拖慢渲染
                if pts.shape[0] > 20000:
                    idx = np.linspace(0, pts.shape[0] - 1, 20000).astype(int)
                    pts_plot = pts[idx]
                else:
                    pts_plot = pts
                ax.scatter(pts_plot[:, 0], pts_plot[:, 2],
                           s=1.6, c=C["point_cloud"], alpha=0.55,
                           edgecolors="none", marker=".")
                if centers.shape[0] >= 1:
                    ax.plot(centers[:, 0], centers[:, 2],
                            color=C["accent"], linewidth=1.2, alpha=0.9,
                            marker="o", markersize=3, markeredgewidth=0)
                ax.set_xlabel("X", color=C["text_secondary"], fontsize=11, labelpad=8)
                ax.set_ylabel("Z", color=C["text_secondary"], fontsize=11, labelpad=8)
                ax.set_title(f"稀疏点云 · {pts.shape[0]} 点",
                             color=C["title"], fontsize=13, pad=12)
                ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.9)
                ax.set_aspect("equal", adjustable="datalim")

            fig.tight_layout()
            self._set_pixmap(self.pc_image, fig)
            plt.close(fig)

    def _set_pixmap(self, label, fig):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor(), edgecolor='none')
        buf.seek(0)
        img = QImage()
        if img.loadFromData(buf.read(), "PNG"):
            label.setPixmap(QPixmap.fromImage(img).scaled(
                label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            label.setText("图片加载失败")
        buf.close()


# ---- 工作线程 ----
class PipelineWorker(QThread):
    """后台执行 SfM 流水线（抽帧 → 位姿估计 → 稠密重建 → 导出）。"""

    log_signal = Signal(str)
    progress_signal = Signal(int, str)
    finished_signal = Signal(bool, str)
    frame_paths_signal = Signal(list)
    sfm_result_signal = Signal(object)

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self._running = True
        self._stop_event = threading.Event()

    def stop(self):
        self._running = False
        self._stop_event.set()

    def _log(self, msg):
        if self._running:
            self.log_signal.emit(msg)

    def _set_progress(self, pct, msg):
        if self._running:
            self.progress_signal.emit(pct, msg)

    def run(self):
        try:
            self._run_pipeline()
        except Exception as e:
            import traceback
            # _log 只进界面文本框；同时写一份到 logging，否则日志文件里查不到失败原因
            logger.exception("SfM 流程异常终止: %s", e)
            self._log(f"错误: {e}")
            self._log(traceback.format_exc())
            self.finished_signal.emit(False, str(e))

    def _run_pipeline(self):
        c = self.config
        run_mode = c.get("run_mode", "sparse")
        enable_dense = (run_mode == "dense")
        n_steps = 4 if enable_dense else 3
        image_mode = c.get("source_type") == "images"

        workdir = Path(c["workdir"])
        workdir.mkdir(parents=True, exist_ok=True)
        frame_dir = workdir / "frames"
        poses_dir = workdir / "poses"
        output_dir = Path(c["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)

        has_frames = frame_meta.can_reuse_frames(workdir)
        has_poses = (
            (workdir / "intrinsics.npy").exists()
            and (workdir / "poses.npy").exists()
            and (workdir / "sparse_points.npy").exists()
        )

        # ---- 步骤 1：抽帧 / 导入 ----
        _step1_msg = "正在导入图片集..." if image_mode else "正在提取视频帧..."
        self._log(f"[1/{n_steps}] {_step1_msg}")
        self._set_progress(2, _step1_msg)

        meta_path = workdir / "frame_meta.json"
        current_meta = {
            "source_type": "images" if image_mode else "video",
            "video": None if image_mode else os.path.abspath(c["video"]),
            "image_dir": os.path.abspath(c["image_dir"]) if image_mode else None,
            "scale": c["scale"],
            "fps": c["fps"],
            "sampling_mode": c["sampling_mode"],
            "feature_type": c.get("feature_type", "orb"),
            "min_frames": c["min_frames"],
            "max_frames": c["max_frames"],
        }

        if has_frames and meta_path.exists():
            _mismatch = frame_meta.check_meta(meta_path, current_meta)
            if _mismatch:
                self._log(
                    f"  [WARN] 提取参数变化（{'; '.join(_mismatch)}），"
                    f"重新提取帧并作废下游缓存"
                )
                has_frames = False
                has_poses = False
                for _name in frame_meta.invalidate_downstream(workdir):
                    self._log(f"  [INFO] 已删除过期文件 {_name}")
        elif has_frames:
            self._log("  提示: 复用旧帧缓存（无 frame_meta.json，未校验提取参数）")

        if has_frames:
            frame_paths = [p.strip() for p in (workdir / "frame_paths.txt").read_text().splitlines()]
            self._log(f"  已加载 {len(frame_paths)} 帧（跳过抽帧）")
        elif image_mode:
            frame_paths = import_images(
                c["image_dir"],
                output_dir=str(frame_dir),
                scale=c["scale"],
                max_frames=c["max_frames"],
            )
            (workdir / "frame_paths.txt").write_text("\n".join(frame_paths))
            frame_meta.write_meta(meta_path, current_meta)
            self._log(f"  已导入 {len(frame_paths)} 张图片")
        else:
            smart_sampling = c["sampling_mode"] != "uniform"
            two_stage = c["sampling_mode"] == "two-stage"

            frame_paths = extract_frames(
                video_path=c["video"],
                output_dir=str(frame_dir),
                fps=c["fps"],
                scale=c["scale"],
                min_frames=c["min_frames"],
                max_frames=c["max_frames"],
                smart_sampling=smart_sampling,
                two_stage=two_stage,
                poses_output_dir=str(poses_dir / "coarse_poses") if two_stage else None,
                optical_flow_method="farneback",
                feature_type=c.get("feature_type", "orb"),
            )
            (workdir / "frame_paths.txt").write_text("\n".join(frame_paths))
            frame_meta.write_meta(meta_path, current_meta)
            self._log(f"  已提取 {len(frame_paths)} 帧")

        if len(frame_paths) < 2:
            self._log("  错误: 至少需要 2 帧。")
            self.finished_signal.emit(False, "帧数不足")
            return

        # ---- 帧缓存初始化 ----
        _cache_mb = int(c.get("frame_cache_mb", 1500))
        if _configure_cache is not None and _cache_mb > 0:
            _configure_cache(max_bytes=_cache_mb * 1024 * 1024)

        # 经缓存读首帧，顺带测分辨率
        if _cached_get_image is not None:
            _img = _cached_get_image(frame_paths[0])
        else:
            _img = cv2.imread(frame_paths[0])
        if _img is None:
            self._log("  错误: 无法读取首帧。")
            self.finished_signal.emit(False, "无法读取帧")
            return
        h, w = _img.shape[:2]
        self._log(f"  分辨率: {w}x{h}")

        # ---- 帧缓存：这里只设上限，预加载推迟到稠密重建之前 ----
        # 位姿估计每帧只解码一次，预加载省不到工作量，还会挤占特征提取的并行预算。
        if _configure_cache is not None and _cache_mb <= 0:
            _configure_cache(max_bytes=0)
            self._log("  帧缓存已禁用（逐次读盘）")

        self.frame_paths_signal.emit(frame_paths)

        if self._stop_event.is_set():
            self._log("  用户已取消")
            self.finished_signal.emit(False, "已取消")
            return

        self._set_progress(15, f"{len(frame_paths)} 帧就绪")

        # ---- 步骤 2：位姿估计 ----
        self._log(f"\n[2/{n_steps}] 正在估算相机位姿...")
        self._set_progress(20, "正在估算相机位姿...")

        sfm_result = None
        K = None
        cached_keyframes = None
        cached_dist = None
        cached_loop_closures = []
        cached_frame_status = None

        sfm_meta_path = workdir / "sfm_meta.json"

        if has_poses:
            try:
                K = np.load(workdir / "intrinsics.npy")
                poses_data = np.load(workdir / "poses.npy")
                sparse_points = np.load(workdir / "sparse_points.npy")
                poses = []
                for p in poses_data:
                    if np.isnan(p).any():
                        poses.append(None)
                    else:
                        poses.append(CameraPose(R=p[:3, :3].copy(), t=p[:3, 3].copy()))
                if len(poses) > len(frame_paths):
                    poses = poses[:len(frame_paths)]
                while len(poses) < len(frame_paths):
                    poses.append(None)

                if sfm_meta_path.exists():
                    try:
                        _m = json.loads(sfm_meta_path.read_text())
                        cached_keyframes = _m.get("keyframes")
                        cached_loop_closures = [tuple(x)
                                                for x in _m.get("loop_closures", [])]
                        cached_frame_status = _m.get("frame_status")
                        cached_dist = _m.get("dist")
                    except Exception as e:
                        self._log(f"  [WARN] 读取 sfm_meta.json 失败: {e}")

                n_loaded_valid = sum(1 for p in poses if p is not None)
                self._log(
                    f"  已加载 SfM 快照（intrinsics / poses / sparse_points）："
                    f"{len(poses)} 帧（有效 {n_loaded_valid}），跳过位姿估计"
                )
            except Exception as e:
                self._log(f"  [WARN] 读取 SfM 快照失败: {e}，重新估算")
                has_poses = False

        if not has_poses:
            # 内参优先级：手动指定 > EXIF > 启发式（1.2×长边；勾选焦距猜测时 1.0×）
            camera_matrix = None
            dist_coeffs = None
            if c.get("intrinsics_mode") == "manual":
                _kp = c.get("camera_matrix_path") or ""
                _dp = c.get("dist_coeffs_path") or ""
                if _kp:
                    try:
                        camera_matrix = np.load(_kp)
                    except Exception as e:
                        self._log(f"  [WARN] 读取相机矩阵失败: {e}")
                if _dp:
                    try:
                        dist_coeffs = np.load(_dp)
                    except Exception as e:
                        self._log(f"  [WARN] 读取畸变系数失败: {e}")
                if camera_matrix is None:
                    self._log("  [WARN] 手动内参模式但没有可用的相机矩阵，退回自动")
                    if dist_coeffs is not None:
                        self._log(
                            "  [WARN] 畸变系数缺少相机矩阵，已忽略；"
                            "两者必须成对提供")
                        dist_coeffs = None

            focal_guess = None
            if camera_matrix is not None:
                self._log(
                    f"  使用给定内参: fx={camera_matrix[0, 0]:.1f} "
                    f"fy={camera_matrix[1, 1]:.1f} cx={camera_matrix[0, 2]:.1f} "
                    f"cy={camera_matrix[1, 2]:.1f}")
                if dist_coeffs is not None:
                    self._log(f"  使用给定畸变系数: {np.asarray(dist_coeffs).size} 个")
                _kmsg = check_intrinsics_resolution(camera_matrix, w, h)
                if _kmsg is not None:
                    self._log(f"  [WARN] {_kmsg}")
            elif c.get("use_focal_guess"):
                focal_guess = float(max(w, h))
                fov_deg = 2.0 * np.degrees(np.arctan(max(w, h) / (2.0 * focal_guess)))
                axis = "水平" if w >= h else "垂直"
                self._log(f"  初始焦距猜测: {focal_guess:.1f}px（约 {fov_deg:.0f}° {axis} FOV）")
            elif image_mode:
                _src = list_images(c.get("image_dir") or "")
                _ratio = exif_focal_ratio(_src[0]) if _src else None
                if _ratio is not None:
                    focal_guess = _ratio * w
                    self._log(f"  按 EXIF 估计初始焦距: {focal_guess:.1f}px"
                              f"（{_ratio:.2f}×宽度）")
                else:
                    self._log("  图片无 EXIF 焦距，使用默认启发式（1.2×长边）")
            else:
                self._log("  视频输入无 EXIF 焦距，使用默认启发式（1.2×长边）")

            feature_type = c.get("feature_type", "orb")
            label = {"orb": "ORB", "sift": "SIFT",
                     "rootsift": "RootSIFT（实验）"}.get(feature_type,
                                                         feature_type.upper())
            self._log(
                f"  使用 {label} 进行增量式重建"
                f"（E 初始化 → PnP 跟踪 → 局部/全局 BA → 回环 / PGO）...")
            if feature_type == "rootsift":
                self._log(
                    "  提示：RootSIFT 的匹配阈值没有按新管线重新标定，"
                    "不确定时建议改用 SIFT。")
            try:
                sfm_result = estimate_poses(
                    frame_paths,
                    feature_type,
                    focal_guess=focal_guess,
                    aspect_ratio=1.0,
                    dist_coeffs=dist_coeffs,
                    camera_matrix=camera_matrix,
                    enable_loop=c.get("enable_loop", True),
                    enable_pgo=c.get("enable_pgo", True),
                    enable_global_matching=c.get("enable_global_matching", False),
                    self_calibrate=c.get("self_calibrate", True),
                    self_calib_iter=bool(c.get("self_calib_iter", False)),
                    rot_edge_weight=float(c.get("rot_edge_weight", 100.0)),
                    pose_outlier_deg=float(c.get("pose_outlier_deg", 12.0)),
                    ba_threads=int(c.get("ba_threads", 1)),
                    feat_workers=(int(c.get("feat_workers", 0)) or None),
                    use_accel=bool(c.get("use_accel", True)),
                    pnp_probe=bool(c.get("pnp_probe", False)),
                )
                K = sfm_result.intrinsics.K
                poses = sfm_result.poses
                sparse_points = sfm_result.xyz
            except RuntimeError as e:
                self._log(f"  [ERROR] 位姿估算失败: {e}")
                self._log("  建议更换素材（提高平移、减少纯旋转、增加纹理）。")
                self.finished_signal.emit(False, f"位姿估算失败: {e}")
                return

            if sfm_result.frame_status is not None:
                from collections import Counter as _Counter
                _st = _Counter(sfm_result.frame_status)
                self._log(f"  SfM 帧状态: {dict(_st)}")
                self._log(f"  SfM 关键帧: {len(sfm_result.keyframes)} / {len(frame_paths)}")
                self._log(f"  SfM 回环: {len(sfm_result.loop_closures)} 处")
                _n_lost = _st.get(FrameStatus.LOST, 0) + _st.get(FrameStatus.INVALID, 0)
                if _n_lost > len(frame_paths) * 0.4:
                    self._log(
                        f"  [WARN] 超过 40% 的帧丢失/无效（{_n_lost} / {len(frame_paths)}），"
                        f"建议更换素材。"
                    )

            np.save(workdir / "intrinsics.npy", K)
            poses_arr = np.full((len(poses), 4, 4), np.nan, dtype=np.float32)
            for i, p in enumerate(poses):
                if p is not None:
                    poses_arr[i] = p.RT
            np.save(workdir / "poses.npy", poses_arr)

            if sparse_points is None:
                sparse_points = np.zeros((0, 3), dtype=np.float32)
            np.save(workdir / "sparse_points.npy", sparse_points)

            try:
                sfm_meta_path.write_text(json.dumps({
                    "keyframes": list(sfm_result.keyframes),
                    "loop_closures": [[int(a), int(b)]
                                      for a, b in sfm_result.loop_closures],
                    "frame_status": (list(sfm_result.frame_status)
                                     if sfm_result.frame_status else None),
                    # 自标定 / 用户给定的畸变模型必须落盘，复用目录时稠密要靠它反畸变
                    "dist": (None if sfm_result.intrinsics.dist is None
                             else [float(v) for v in
                                   np.asarray(sfm_result.intrinsics.dist).ravel()]),
                }, ensure_ascii=False))
            except Exception as e:
                self._log(f"  [WARN] 写入 sfm_meta.json 失败: {e}")

        while len(poses) < len(frame_paths):
            poses.append(None)

        if sfm_result is not None and sfm_result.frame_status is not None:
            _lost_or_invalid = sum(
                1 for _st in sfm_result.frame_status
                if _st in (FrameStatus.LOST, FrameStatus.INVALID)
            )
            valid_count = len(frame_paths) - _lost_or_invalid
        else:
            valid_count = sum(1 for p in poses if p is not None)
        self._log(f"  {valid_count} 个有效位姿 (共 {len(frame_paths)} 帧)")

        if valid_count < 3:
            self._log("  错误: 有效位姿太少，请检查视频质量")
            self.finished_signal.emit(False, "有效位姿过少")
            return

        # 通知 GUI 绘制轨迹与点云
        self.sfm_result_signal.emit({
            "poses": list(poses),
            "xyz": np.asarray(sparse_points),
            "keyframes": list(sfm_result.keyframes) if sfm_result else [],
            "loop_closures": list(sfm_result.loop_closures) if sfm_result else [],
            "frame_status": list(sfm_result.frame_status) if (sfm_result and sfm_result.frame_status) else None,
            "switch_tab": True,
        })

        if self._stop_event.is_set():
            self._log("  用户已取消")
            self.finished_signal.emit(False, "已取消")
            return

        # ---- 步骤 3：稠密（可选） ----
        dense_result = None
        if enable_dense:
            self._log(f"\n[3/{n_steps}] 正在稠密重建...")
            self._set_progress(55, "正在稠密重建...")
            # 稠密重建跨帧对反复解码同一帧，这里才需要缓存。
            if _configure_cache is not None and _cache_mb > 0:
                t_cache = time.time()
                _configure_cache(max_bytes=_cache_mb * 1024 * 1024,
                                 preload=frame_paths)
                self._log(
                    f"  帧图像已预加载到内存（上限 {_cache_mb} MiB，"
                    f"耗时 {time.time() - t_cache:.1f}s）"
                )

            dense_path = str(output_dir / "dense_points.ply")
            _dp = Path(dense_path)
            if _dp.exists():
                try:
                    _dp.unlink()
                    self._log(f"  已删除旧的稠密点云: {dense_path}")
                except OSError as e:
                    self._log(f"  [WARN] 无法删除旧的稠密点云 {dense_path}: {e}")

            try:
                from dense import dense_reconstruct, DenseConfig, DenseAbortedError
            except ImportError as e:
                self._log(f"  [WARN] 无法导入稠密模块 dense.py: {e}，跳过稠密重建")
                enable_dense = False
                n_steps = 3
            else:
                if sfm_result is not None and sfm_result.keyframes:
                    _kf = list(sfm_result.keyframes)
                else:
                    _kf = cached_keyframes
                _intr = sfm_result.intrinsics if sfm_result else intr_from_K(K)
                if sfm_result is None and cached_dist:
                    _intr.dist = np.asarray(cached_dist, dtype=np.float64)

                dense_cfg = DenseConfig(
                    downscale=int(c.get("dense_downscale", 2)),
                    max_pairs=int(c.get("dense_max_pairs", 60)),
                    voxel_ratio=float(c.get("dense_voxel_ratio", 0.005)),
                    fusion_min_views=int(c.get("dense_min_views", 1)),
                )
                def _dense_prog(i, total, msg):
                    if total > 0:
                        pct = 55 + int(i / total * 35)
                        self._set_progress(min(pct, 90), f"稠密 {i}/{total}：{msg}")
                        if i % 5 == 0 or i == total:
                            self._log(f"  稠密 {i}/{total} · {msg}")

                try:
                    dense_result = dense_reconstruct(
                        frame_paths, _intr, poses, dense_path,
                        keyframes=_kf,
                        config=dense_cfg,
                        progress_callback=_dense_prog,
                        cache_dir=str(workdir / "dense_pairs"),
                        stop_event=self._stop_event,
                    )
                    self._log(
                        f"  [OK] 稠密点云: {dense_path}"
                        f"（{dense_result.num_points} 点，"
                        f"{dense_result.num_pairs_used}/{dense_result.num_pairs_total} 对成功，"
                        f"缓存命中 {dense_result.num_pairs_cached}，"
                        f"耗时 {dense_result.elapsed_sec:.1f}s）"
                    )
                except DenseAbortedError:
                    # 稠密中断不丢弃稀疏成果：继续走导出流程
                    self._log("  [STOP] 稠密重建已中断，缓存已保存（下次将跳过已算的帧对）")
                    self._log("  继续导出稀疏结果……")
                    dense_result = None
                except Exception as e:
                    self._log(f"  [WARN] 稠密重建失败: {e}")

        # ---- 步骤 4：导出 ----
        self._log(f"\n[{n_steps}/{n_steps}] 正在导出...")
        self._set_progress(92, "正在导出...")

        ply_path = output_dir / "sparse_points.ply"
        cam_path = output_dir / "cameras.txt"
        intr_path = output_dir / "intrinsics.json"
        report_path = output_dir / "sfm_report.json"

        try:
            write_ply(str(ply_path), np.asarray(sparse_points))
            self._log(f"  [OK] 稀疏点云: {ply_path}")
        except Exception as e:
            self._log(f"  [WARN] 稀疏点云导出失败: {e}")

        try:
            write_cameras_txt(str(cam_path), poses)
            self._log(f"  [OK] 相机位姿: {cam_path}")
        except Exception as e:
            self._log(f"  [WARN] 相机导出失败: {e}")

        try:
            write_intrinsics_json(str(intr_path), K, w, h)
            self._log(f"  [OK] 内参: {intr_path}")
        except Exception as e:
            self._log(f"  [WARN] 内参导出失败: {e}")

        try:
            report = {
                "source_type": c.get("source_type", "video"),
                "video": (None if c.get("source_type") == "images"
                          else os.path.abspath(c["video"])),
                "image_dir": (os.path.abspath(c["image_dir"])
                              if c.get("source_type") == "images" else None),
                "run_mode": run_mode,
                "num_frames": len(frame_paths),
                "num_valid_poses": int(valid_count),
                "num_sparse_points": int(np.asarray(sparse_points).shape[0]),
                "num_dense_points": int(dense_result.num_points) if dense_result else 0,
                "dense_pairs_used": int(dense_result.num_pairs_used) if dense_result else 0,
                "num_keyframes": (len(sfm_result.keyframes) if sfm_result else 0),
                "num_loop_closures": (len(sfm_result.loop_closures) if sfm_result else 0),
                "feature_type": c.get("feature_type", "orb"),
                "image_width": int(w),
                "image_height": int(h),
            }
            report.update(report_extras(
                poses, K, sparse_points,
                (sfm_result.obs_per_point if sfm_result is not None else None),
                (sfm_result.frame_status if sfm_result is not None
                 else cached_frame_status)))
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
            self._log(f"  [OK] 报告: {report_path}")
        except Exception as e:
            self._log(f"  [WARN] 报告导出失败: {e}")

        self._log(f"\n[DONE] 完成！输出目录: {os.path.abspath(output_dir)}")
        if _cache_stats is not None:
            try:
                _st = _cache_stats()
                self._log(
                    f"[INFO] 帧缓存统计: 命中 {_st['hits']} / 未命中 {_st['misses']}"
                    f"（命中率 {_st['hit_rate'] * 100:.1f}%），"
                    f"驱逐 {_st['evictions']}，"
                    f"占用 {_st['bytes'] / 1048576:.1f} / "
                    f"{_st['max_bytes'] / 1048576:.1f} MiB"
                )
            except Exception:
                pass
        self._set_progress(100, "完成！")
        self.finished_signal.emit(True, "成功")


# ---- 主窗口 ----
class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        app = QApplication.instance()
        if app is not None and not isinstance(app.style(), AppStyle):
            app.setStyle(AppStyle())
        self.worker = None
        self.setWindowTitle("视频 / 图片集 → SfM 稀疏/稠密重建")
        self.resize(1300, 820)
        self._preview_paths = []
        self._preview_page = 0
        self._preview_per_page = 24
        self._preview_cols = 3
        self._preview_rows = 8
        self._resize_timer = None
        self._build_ui()
        self._apply_theme()
        self._install_scrollbar_hover()

    def _install_scrollbar_hover(self) -> None:
        for sb in self.findChildren(QScrollBar):
            sb.installEventFilter(self)

    def eventFilter(self, obj, event):
        # 悬停滚动条时点亮滑块（QSS 的 QScrollBar:hover 后代写法在 Qt 中不生效，改用动态属性）
        if (isinstance(obj, QScrollBar)
                and event.type() in (QEvent.Enter, QEvent.Leave)):
            obj.setProperty("hovered", event.type() == QEvent.Enter)
            obj.style().unpolish(obj)
            obj.style().polish(obj)
        return super().eventFilter(obj, event)

    def _build_ui(self):
        central = QWidget()
        central.setObjectName("centralRoot")
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(0, 0, 0, 0)

        sidebar = RoundedCard()
        sidebar.setFixedWidth(410)
        sidebar.setStyleSheet(
            f"RoundedCard {{ background-color: {C['bg_sidebar']}; "
            f"border: none; border-right: 1px solid {C['border']}; border-radius: 0; }}")
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(0)

        header_widget = QWidget()
        header_layout = QVBoxLayout(header_widget)
        header_layout.setContentsMargins(20, 20, 20, 0)
        header_layout.setSpacing(SPACING_1)

        self.title_label = StyledLabel("SfM Reconstruction", font_size=18, bold=True, color=C["title"])
        header_layout.addWidget(self.title_label)
        header_layout.addWidget(StyledLabel("SfM 稀疏 / 稠密点云重建", font_size=11, color=C["text_secondary"]))

        sr = QHBoxLayout()
        self.status_dot = StatusDot("idle")
        self.status_text = StyledLabel("就绪", font_size=10, color=C["text_muted"])
        sr.addWidget(self.status_dot)
        sr.addWidget(self.status_text)
        sr.addStretch()
        header_layout.addLayout(sr)

        sep_top = QFrame()
        sep_top.setFixedHeight(1)
        sep_top.setStyleSheet(f"background-color: {C['border_light']}; margin: 8px 0;")
        header_layout.addWidget(sep_top)
        sidebar_layout.addWidget(header_widget)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.verticalScrollBar().setStyleSheet(f"""
            QScrollBar:vertical {{ background: transparent; width: 6px; border: none; margin: 0; }}
            QScrollBar::handle:vertical {{ background: transparent; border-radius: 3px; min-height: 24px; }}
            QScrollBar[hovered="true"]::handle:vertical {{ background: {C['tab_active_border']}; }}
            QScrollBar::handle:vertical:hover {{ background: {C['scrollbar_hover']}; }}
            QScrollBar::handle:vertical:pressed {{ background: {C['scrollbar_hover']}; }}
            QScrollBar::handle:vertical:disabled {{ background: transparent; }}
            QScrollBar::add-line, QScrollBar::sub-line {{ height: 0px; width: 0px; border: none; background: none; }}
            QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
        """)

        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(20, 12, 20, 20)
        scroll_layout.setSpacing(SPACING_4)

        self._add_input_section(scroll_layout)
        self._add_param_section(scroll_layout)

        sep2 = QFrame()
        sep2.setFixedHeight(1)
        sep2.setStyleSheet(f"background-color: {C['border_light']}; margin: 4px 0;")
        scroll_layout.addWidget(sep2)

        btn_area = QWidget()
        bl = QVBoxLayout(btn_area)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(SPACING_2)

        self.start_btn = SuccessButton("▶ 开始重建")
        self.start_btn.setFixedHeight(42)
        self.start_btn.clicked.connect(self._on_start)
        bl.addWidget(self.start_btn)

        self.stop_btn = DangerButton("■ 停止")
        self.stop_btn.setFixedHeight(42)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop)
        bl.addWidget(self.stop_btn)

        scroll_layout.addWidget(btn_area)

        prog_area = QWidget()
        pl = QVBoxLayout(prog_area)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(SPACING_1)
        self.progress_label = StyledLabel("就绪", font_size=10, color=C["text_muted"])
        self.progress_bar = ThinProgressBar()
        pl.addWidget(self.progress_label)
        pl.addWidget(self.progress_bar)
        scroll_layout.addWidget(prog_area)
        scroll_layout.addStretch()

        scroll.setWidget(scroll_content)
        sidebar_layout.addWidget(scroll)
        main_layout.addWidget(sidebar)

        ma = QWidget()
        rl = QVBoxLayout(ma)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)

        tab_bar = QWidget()
        tbl = QHBoxLayout(tab_bar)
        tbl.setContentsMargins(20, 12, 20, 0)
        tbl.setSpacing(0)

        tab_pill = QFrame()
        tab_pill.setObjectName("tabPill")
        pill_layout = QHBoxLayout(tab_pill)
        pill_layout.setContentsMargins(3, 3, 3, 3)
        pill_layout.setSpacing(SPACING_1)

        self.tab_btn_preview = StyledButton("帧预览", font_size=12)
        self.tab_btn_preview.setObjectName("tabBtnActive")
        self.tab_btn_preview.setStyleSheet("")
        self.tab_btn_preview.clicked.connect(lambda: self._switch_tab(0))

        self.tab_btn_logs = StyledButton("运行日志", font_size=12)
        self.tab_btn_logs.setObjectName("tabBtnInactive")
        self.tab_btn_logs.setStyleSheet("")
        self.tab_btn_logs.clicked.connect(lambda: self._switch_tab(1))

        self.tab_btn_traj = StyledButton("重建结果", font_size=12)
        self.tab_btn_traj.setObjectName("tabBtnInactive")
        self.tab_btn_traj.setStyleSheet("")
        self.tab_btn_traj.clicked.connect(lambda: self._switch_tab(2))

        pill_layout.addWidget(self.tab_btn_preview)
        pill_layout.addWidget(self.tab_btn_logs)
        pill_layout.addWidget(self.tab_btn_traj)
        tbl.addWidget(tab_pill)
        tbl.addStretch()
        rl.addWidget(tab_bar)

        ts = QFrame()
        ts.setFixedHeight(1)
        ts.setStyleSheet(f"background-color: {C['border']};")
        rl.addWidget(ts)

        self.stacked = QStackedWidget()
        self.stacked.setStyleSheet("background-color: transparent; border: none;")

        preview_page = QWidget()
        ppl = QVBoxLayout(preview_page)
        ppl.setContentsMargins(20, 16, 20, 16)
        ppl.setSpacing(SPACING_3)
        self.preview_widget = PreviewImage()
        ppl.addWidget(self.preview_widget, alignment=Qt.AlignCenter)

        self.thumb_scroll = QScrollArea()
        self.thumb_scroll.setWidgetResizable(True)
        self.thumb_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.thumb_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.thumb_scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self.thumb_inner = QWidget()
        self.thumb_layout = QVBoxLayout(self.thumb_inner)
        self.thumb_layout.setAlignment(Qt.AlignCenter)
        self.thumb_layout.setSpacing(SPACING_2)
        self.thumb_scroll.setWidget(self.thumb_inner)
        ppl.addWidget(self.thumb_scroll)

        pager = QHBoxLayout()
        pager.setSpacing(SPACING_3)
        pager.setAlignment(Qt.AlignCenter)

        self.prev_page_btn = StyledButton("◀ 上一页", font_size=12)
        self.prev_page_btn.setFixedWidth(96)
        self.prev_page_btn.clicked.connect(self._preview_prev_page)

        self.page_label = StyledLabel("帧 0-0 / 0", font_size=11, color=C["text_muted"])
        self.page_label.setAlignment(Qt.AlignCenter)

        self.next_page_btn = StyledButton("下一页 ▶", font_size=12)
        self.next_page_btn.setFixedWidth(96)
        self.next_page_btn.clicked.connect(self._preview_next_page)

        pager.addWidget(self.prev_page_btn)
        pager.addWidget(self.page_label)
        pager.addWidget(self.next_page_btn)
        ppl.addLayout(pager)
        self.stacked.addWidget(preview_page)

        log_page = QWidget()
        ll = QVBoxLayout(log_page)
        ll.setContentsMargins(20, 16, 20, 16)
        ll.setSpacing(0)
        self.log_viewer = LogViewer()
        ll.addWidget(self.log_viewer)
        self.stacked.addWidget(log_page)

        self.trajectory_page = TrajectoryPage()
        self.stacked.addWidget(self.trajectory_page)

        rl.addWidget(self.stacked)
        rl.setStretchFactor(self.stacked, 1)
        main_layout.addWidget(ma, stretch=1)

    def _make_path_row(self, name, default="", browse_kind=None):
        edit = QLineEdit(default)
        btn = AccentButton("浏览")
        btn.setFixedWidth(64)
        btn.clicked.connect(lambda _, e=edit, k=browse_kind or name: self._browse_file(k, e))
        row = QHBoxLayout()
        row.addWidget(edit)
        row.addWidget(btn)
        row.setSpacing(SPACING_2)
        setattr(self, f"{name}_edit", edit)
        setattr(self, f"{name}_btn", btn)
        return row

    def _make_step_header(self, title: str) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, SPACING_2, 0, 0)
        lay.setSpacing(SPACING_2)

        lay.addWidget(StyledLabel(title, font_size=11, bold=True, color=C["accent_text"]))

        line = QFrame()
        line.setFixedHeight(1)
        line.setStyleSheet(f"background-color: {C['border_light']};")
        lay.addWidget(line, stretch=1)
        return w

    def _make_form(self) -> QFormLayout:
        form = QFormLayout()
        form.setSpacing(SPACING_2)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFormAlignment(Qt.AlignLeft)
        form.setContentsMargins(0, 0, 0, 0)
        return form

    def _apply_form_label_width(self, form: QFormLayout) -> None:
        """统一表单标签最小宽度，让所有控件左缘对齐同一条竖线。"""
        for row in range(form.rowCount()):
            item = form.itemAt(row, QFormLayout.LabelRole)
            if item is not None and item.widget() is not None:
                item.widget().setMinimumWidth(FORM_LABEL_WIDTH)

    def _add_input_section(self, parent_layout):
        card = RoundedCard()
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 14, 16, 14)
        cl.setSpacing(SPACING_3)
        cl.addWidget(StyledLabel("输入 / 输出 · 开始前设置", font_size=12, bold=True, color=C["title"]))

        form = self._make_form()

        self.source_combo = StyledComboBox()
        self.source_combo.addItems(["视频文件", "图片集目录"])
        self.source_combo.setToolTip(
            "视频文件：按帧率/采样策略从视频中抽帧。\n"
            "图片集目录：直接使用目录中的图片（按文件名自然排序）。\n"
            "  顶层没有图片时会自动递归查找子目录，\n"
            "  因此也可以直接选 ETH3D 的 <scene> 或 <scene>/images。\n"
            "图片集模式下采样模式/帧率/最少帧数不生效。"
        )
        form.addRow(StyledLabel("输入类型:", font_size=11, color=C["text_secondary"]),
                    self.source_combo)

        self._input_label = StyledLabel("视频文件:", font_size=11, color=C["text_secondary"])
        form.addRow(self._input_label,
                    self._make_path_row("source", browse_kind="source"))

        form.addRow(StyledLabel("输出目录:", font_size=11, color=C["text_secondary"]),
                    self._make_path_row("output_dir", default="./sfm_output", browse_kind="dir"))
        form.addRow(StyledLabel("工作目录:", font_size=11, color=C["text_secondary"]),
                    self._make_path_row("workdir", default="./workdir", browse_kind="dir"))

        self._apply_form_label_width(form)
        cl.addLayout(form)

        self.cache_hint = StyledLabel("", font_size=10, color=C["text_muted"])
        self.cache_hint.setWordWrap(True)
        cl.addWidget(self.cache_hint)

        parent_layout.addWidget(card)

        self.workdir_edit.textChanged.connect(self._refresh_cache_hint)
        self._refresh_cache_hint()
        self.source_combo.currentTextChanged.connect(self._on_source_changed)

    def _is_image_mode(self) -> bool:
        return "图片集" in self.source_combo.currentText()

    def _on_source_changed(self, text: str):
        image_mode = "图片集" in text
        prev = getattr(self, "_image_mode", False)
        self._image_mode = image_mode

        self._input_label.setText("图片集目录:" if image_mode else "视频文件:")
        self.source_edit.setPlaceholderText(
            "选择包含图片的文件夹（顶层无图片时自动递归查找）"
            if image_mode else "选择视频文件"
        )

        # 采样模式 / 帧率 / 最少帧数仅视频有效
        if hasattr(self, "_frame_form"):
            for row in self._video_only_rows:
                self._frame_form.setRowVisible(row, not image_mode)
        if hasattr(self, "_max_frames_label"):
            self._max_frames_label.setText(
                "最多图片数:" if image_mode else "最多帧数:")

        if hasattr(self, "max_frames_spin"):
            if image_mode and not prev:
                # 0 = 全部图片
                self.max_frames_spin.setRange(0, 5000)
                self.max_frames_spin.setValue(0)
            elif not image_mode and prev:
                self.max_frames_spin.setRange(10, 500)
                self.max_frames_spin.setValue(200)

        # 与 CLI 保持一致：视频默认 0.5，图片集默认 1.0（直接引用原图，不解码缩放）
        if hasattr(self, "scale_spin") and prev != image_mode:
            self.scale_spin.setValue(1.0 if image_mode else 0.5)

        # 切换类型后原路径多半失效，清掉避免误用
        if prev != image_mode:
            self.source_edit.clear()
            self.preview_widget.setText("选择视频或图片集以预览")

    def _refresh_cache_hint(self):
        wd = self.workdir_edit.text().strip() or "./workdir"
        has_poses = (
            Path(wd, "intrinsics.npy").exists()
            and Path(wd, "poses.npy").exists()
            and Path(wd, "sparse_points.npy").exists()
        )
        has_frames = Path(wd, "frame_paths.txt").exists() and Path(wd, "frames").exists()
        if has_poses:
            self.cache_hint.setText("检测到 SfM 快照（intrinsics / poses / sparse_points）：将跳过位姿估计")
            self.cache_hint.setStyleSheet(label_qss(C["success"], 10))
        elif has_frames:
            self.cache_hint.setText("检测到帧缓存：将跳过抽帧")
            self.cache_hint.setStyleSheet(label_qss(C["accent_text"], 10))
        else:
            self.cache_hint.setText("○ 未检测到缓存：将从头开始")
            self.cache_hint.setStyleSheet(label_qss(C["text_muted"], 10))

    def _sync_global_match_enabled(self, *_):
        """全局匹配依赖回环 BoW；回环关闭时词袋不训练，勾了也不会执行。"""
        on = self.loop_cb.isChecked()
        self.global_match_cb.setEnabled(on)
        tip = (
            "启用全局词袋检索匹配：除相邻帧外，还会在历史关键帧中检索共视候选做匹配。\n"
            "更稳（尤其长序列、宽基线、回环场景），但耗时明显增加。\n"
            "默认关闭。"
        )
        if not on:
            tip += "\n（当前不可用：需先启用「回环检测」，全局匹配复用它的词袋）"
        self.global_match_cb.setToolTip(tip)

    def _sync_intrinsics_ui(self, *_):
        """自动模式下内参由 EXIF / 启发式决定，手动文件输入置灰。"""
        manual = self.intr_mode_combo.currentIndex() == 1
        for n in ("camera_matrix", "dist_coeffs"):
            getattr(self, f"{n}_edit").setEnabled(manual)
            getattr(self, f"{n}_btn").setEnabled(manual)
        # 自标定只在「没有提供标定」时有意义
        if hasattr(self, "self_calib_cb"):
            self.self_calib_cb.setEnabled(not manual)
        if hasattr(self, "self_calib_iter_cb"):
            self._sync_self_calib_ui()

    def _sync_self_calib_ui(self, *_):
        """k1 迭代只在自动内参 + 开启自标定时才有意义。"""
        on = (self.self_calib_cb.isChecked()
              and self.intr_mode_combo.currentIndex() == 0)
        self.self_calib_iter_cb.setEnabled(on)

    def _add_param_section(self, parent_layout):
        card = RoundedCard()
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 14, 16, 14)
        cl.setSpacing(SPACING_3)
        cl.addWidget(StyledLabel("重建参数", font_size=12, bold=True, color=C["title"]))

        # ---- 运行模式 ----
        cl.addWidget(self._make_step_header("运行模式"))

        self.mode_combo = StyledComboBox()
        self.mode_combo.addItems([
            "稀疏重建（只跑 SfM）",
            "稀疏 + 稠密（全程）",
        ])
        self.mode_combo.setCurrentIndex(0)
        self.mode_combo.setToolTip(
            "稀疏重建：只输出 SfM 位姿 + 稀疏点云。\n"
            "稀疏 + 稠密：在稀疏基础上再跑 SGBM 立体匹配，输出 dense_points.ply。\n"
            "稠密重建耗时较长，但点云密度通常高 1~2 个数量级。"
        )

        f0 = self._make_form()
        f0.addRow(StyledLabel("模式:", font_size=11, color=C["text_secondary"]),
                  self.mode_combo)
        self._apply_form_label_width(f0)
        cl.addLayout(f0)

        # ---- 帧提取 ----
        self.sampling_combo = StyledComboBox()
        self.sampling_combo.addItems(["均匀采样", "智能采样", "两阶段采样"])
        self.sampling_combo.setCurrentIndex(0)

        self.fps_spin = StyledDoubleSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(15)
        self.fps_spin.setSingleStep(1)

        self.scale_spin = StyledDoubleSpinBox()
        self.scale_spin.setRange(0.1, 1.0)
        self.scale_spin.setValue(0.5)
        self.scale_spin.setSingleStep(0.05)

        self.min_frames_spin = StyledSpinBox()
        self.min_frames_spin.setRange(10, 500)
        self.min_frames_spin.setValue(30)

        self.max_frames_spin = StyledSpinBox()
        self.max_frames_spin.setRange(10, 500)
        self.max_frames_spin.setValue(200)

        cl.addWidget(self._make_step_header("帧提取 / 图片集导入"))
        f1 = self._make_form()
        f1.addRow(StyledLabel("采样模式:", font_size=11, color=C["text_secondary"]), self.sampling_combo)
        f1.addRow(StyledLabel("采样帧率:", font_size=11, color=C["text_secondary"]), self.fps_spin)
        f1.addRow(StyledLabel("画面缩放:", font_size=11, color=C["text_secondary"]), self.scale_spin)
        f1.addRow(StyledLabel("最少帧数:", font_size=11, color=C["text_secondary"]), self.min_frames_spin)
        self._max_frames_label = StyledLabel("最多帧数:", font_size=11, color=C["text_secondary"])
        f1.addRow(self._max_frames_label, self.max_frames_spin)
        self._apply_form_label_width(f1)
        cl.addLayout(f1)

        # 记录"仅视频有效"的行，供输入类型切换时显隐
        self._frame_form = f1
        self._video_only_rows = (0, 1, 3)
        self.scale_spin.setToolTip(
            "视频：抽帧后的缩放比例，默认 0.5。\n"
            "图片集：默认 1.0，直接引用原图；<1 时会解码缩放并写入工作目录。\n"
            "手动内参必须与最终帧分辨率对应（缩放后需同步缩放 fx/fy/cx/cy）。"
        )

        # ---- 相机位姿估算 ----
        self.feature_type_label = StyledLabel("特征描述子:", font_size=11, color=C["text_secondary"])
        self.feature_type_combo = StyledComboBox()
        self.feature_type_combo.addItems(["ORB（快）", "SIFT（稳）", "RootSIFT（实验）"])
        self.feature_type_combo.setToolTip(
            "ORB：二进制描述子，Hamming 距离，速度最快；纹理丰富时默认够用。\n"
            "SIFT：浮点描述子，L2 距离，低纹理 / 短序列更稳，速度较慢。\n"
            "RootSIFT：SIFT 的归一化版本，对曝光变化更鲁棒。\n"
            "        但本项目的匹配阈值没有按新管线重新标定，暂时没有对比数据，\n"
            "        不确定时优先用 SIFT。\n"
            "\n"
            "建点与补观测现在都带几何校验（F/H 验证 + 3 px 重投影门槛），\n"
            "描述子主要影响匹配数量与耗时，不再是外点的主要来源。"
        )

        self.focal_guess_label = StyledLabel("初始焦距:", font_size=11, color=C["text_secondary"])

        self.focal_guess_cb = QCheckBox("使用初始焦距猜测")
        self.focal_guess_cb.setChecked(True)
        self.focal_guess_cb.setToolTip(
            "以 1.0×图像长边作为初始像素焦距（约 53° 长边方向 FOV）。"
        )

        self.loop_cb = QCheckBox("启用回环检测")
        self.loop_cb.setChecked(True)
        self.loop_cb.setToolTip(
            "基于词袋（BoW）+ PnP RANSAC 几何验证检测回环。\n"
            "短序列或纯前向拍摄可关闭以加速。"
        )
        self.loop_label = StyledLabel("回环检测:", font_size=11, color=C["text_secondary"])

        self.pgo_cb = QCheckBox("启用位姿图优化")
        self.pgo_cb.setChecked(True)
        self.pgo_cb.setToolTip("在全局 BA 之后对关键帧位姿做位姿图优化（Huber 核）。")
        self.pgo_label = StyledLabel("位姿图优化:", font_size=11, color=C["text_secondary"])

        self.global_match_cb = QCheckBox("启用全局匹配")
        self.global_match_cb.setChecked(False)
        self.global_match_cb.setToolTip(
            "启用全局词袋检索匹配：除相邻帧外，还会在历史关键帧中检索共视候选做匹配。\n"
            "更稳（尤其长序列、宽基线、回环场景），但耗时明显增加。\n"
            "默认关闭。"
        )
        self.global_match_label = StyledLabel("全局匹配:", font_size=11, color=C["text_secondary"])
        # 全局匹配复用回环的 BoW 词袋，回环关掉时勾了也不会执行，这里做联动
        self.loop_cb.stateChanged.connect(self._sync_global_match_enabled)
        self._sync_global_match_enabled()

        self.intr_mode_combo = StyledComboBox()
        self.intr_mode_combo.addItems(["自动（EXIF → 启发式）", "手动指定"])
        self.intr_mode_combo.setToolTip(
            "相机内参来源。\n"
            "自动：勾选「初始焦距猜测」时用 1.0×长边；否则优先读 EXIF 的 35mm 等效焦距，"
            "没有 EXIF 时用 1.2×长边的启发值。\n"
            "手动：指定内参矩阵 .npy；畸变系数 .npy 可选，但必须同时提供内参矩阵。")
        self.intr_mode_combo.currentTextChanged.connect(self._sync_intrinsics_ui)

        cl.addWidget(self._make_step_header("相机位姿估算"))
        f2 = self._make_form()
        f2.addRow(self.feature_type_label, self.feature_type_combo)
        f2.addRow(self.focal_guess_label, self.focal_guess_cb)
        f2.addRow(self.loop_label, self.loop_cb)
        f2.addRow(self.pgo_label, self.pgo_cb)
        f2.addRow(self.global_match_label, self.global_match_cb)
        f2.addRow(StyledLabel("内参来源:", font_size=11, color=C["text_secondary"]),
                  self.intr_mode_combo)
        f2.addRow(StyledLabel("相机矩阵:", font_size=11, color=C["text_secondary"]),
                  self._make_path_row("camera_matrix"))
        f2.addRow(StyledLabel("畸变系数:", font_size=11, color=C["text_secondary"]),
                  self._make_path_row("dist_coeffs"))
        self.self_calib_cb = QCheckBox("自标定径向畸变 k1")
        self.self_calib_cb.setChecked(True)
        self.self_calib_cb.setToolTip(
            "仅在「自动」内参模式下生效（没有相机矩阵 / 畸变系数时）。\n"
            "BA 里把 k1 当共享参数估计；若 |k1| 显著，会用去畸变后的特征\n"
            "再跑一遍，耗时约翻倍。有标定数据时请直接填畸变系数，不要依赖它。")
        f2.addRow(StyledLabel("径向畸变:", font_size=11, color=C["text_secondary"]),
                  self.self_calib_cb)

        self.self_calib_iter_cb = QCheckBox("残余 k1 迭代（第三遍）")
        self.self_calib_iter_cb.setChecked(False)
        self.self_calib_iter_cb.setToolTip(
            "第二遍之后再估一次残余 k1，显著时用合成值跑第三遍。\n"
            "south-building 实测：k1 误差 40%→14%、中心 17%→9%、整圈形变减半，\n"
            "但相邻帧旋转变差、耗时约 +22%。默认关闭。")
        f2.addRow(StyledLabel("k1 迭代:", font_size=11, color=C["text_secondary"]),
                  self.self_calib_iter_cb)
        self.self_calib_cb.stateChanged.connect(self._sync_self_calib_ui)

        self.rot_edge_spin = StyledSpinBox()
        self.rot_edge_spin.setRange(0, 10000)
        self.rot_edge_spin.setValue(100)
        self.rot_edge_spin.setSingleStep(50)
        self.rot_edge_spin.setToolTip(
            "最终全局 BA 中两视图旋转约束的权重（残差单位弧度）。\n"
            "来自 E 矩阵、独立于地图，用来抑制累积旋转漂移；0 表示关闭。\n"
            "实测收益有限（朝向对齐 3.50°→3.26°），默认 100。")
        f2.addRow(StyledLabel("旋转约束:", font_size=11, color=C["text_secondary"]),
                  self.rot_edge_spin)

        self.pose_outlier_spin = StyledDoubleSpinBox()
        self.pose_outlier_spin.setRange(0.0, 60.0)
        self.pose_outlier_spin.setValue(12.0)
        self.pose_outlier_spin.setSingleStep(1.0)
        self.pose_outlier_spin.setToolTip(
            "位姿校验阈值：与最近邻居的最小相对旋转偏差超过该角度，\n"
            "该帧会被标记为 LOST、不出现在输出里。0 表示关闭。")
        f2.addRow(StyledLabel("位姿校验:", font_size=11, color=C["text_secondary"]),
                  self.pose_outlier_spin)

        self.pnp_probe_cb = QCheckBox("PnP 失败探针（只读诊断）")
        self.pnp_probe_cb.setChecked(False)
        self.pnp_probe_cb.setToolTip(
            "对 PnP 失败的帧只读重试多种求解器 / 迭代 / 阈值并输出 [pnp-probe] 日志。\n"
            "不参与解算，不改变任何输出产物，仅用于排查注册失败原因。")
        f2.addRow(StyledLabel("PnP 诊断:", font_size=11, color=C["text_secondary"]),
                  self.pnp_probe_cb)

        self._apply_form_label_width(f2)
        self._sync_intrinsics_ui()
        cl.addLayout(f2)

        # ---- 稠密参数（仅稠密模式） ----
        self.dense_param_widget = QWidget()
        dp = QVBoxLayout(self.dense_param_widget)
        dp.setContentsMargins(0, 0, 0, 0)
        dp.setSpacing(SPACING_3)

        self.dense_downscale_spin = StyledSpinBox()
        self.dense_downscale_spin.setRange(1, 4)
        self.dense_downscale_spin.setValue(2)
        self.dense_downscale_spin.setToolTip("帧降采样倍数，越大越快，精度越低")

        self.dense_pairs_spin = StyledSpinBox()
        self.dense_pairs_spin.setRange(4, 500)
        self.dense_pairs_spin.setValue(60)
        self.dense_pairs_spin.setToolTip("最多处理的帧对数量")

        self.dense_voxel_spin = StyledDoubleSpinBox()
        self.dense_voxel_spin.setRange(0.0005, 0.05)
        self.dense_voxel_spin.setValue(0.005)
        self.dense_voxel_spin.setSingleStep(0.001)
        self.dense_voxel_spin.setToolTip("体素大小 / 场景尺度（越小越密，也越慢）")

        dp.addWidget(self._make_step_header("稠密参数"))
        f3 = self._make_form()
        f3.addRow(StyledLabel("降采样倍数:", font_size=11, color=C["text_secondary"]),
                  self.dense_downscale_spin)
        f3.addRow(StyledLabel("最多帧对:", font_size=11, color=C["text_secondary"]),
                  self.dense_pairs_spin)
        f3.addRow(StyledLabel("体素比例:", font_size=11, color=C["text_secondary"]),
                  self.dense_voxel_spin)

        self.dense_min_views_spin = StyledSpinBox()
        self.dense_min_views_spin.setRange(1, 5)
        self.dense_min_views_spin.setValue(1)
        self.dense_min_views_spin.setToolTip(
            "一个体素至少被多少个帧对命中才保留。\n"
            "1 = 不过滤（默认）；2 去掉单帧对产生的重复点，点云会更稀疏。")
        f3.addRow(StyledLabel("融合最小帧对:", font_size=11, color=C["text_secondary"]),
                  self.dense_min_views_spin)
        self._apply_form_label_width(f3)
        dp.addLayout(f3)
        cl.addWidget(self.dense_param_widget)

        # ---- 性能 ----
        cl.addWidget(self._make_step_header("性能"))

        self.frame_cache_spin = StyledSpinBox()
        self.frame_cache_spin.setRange(0, 16384)
        self.frame_cache_spin.setValue(1500)
        self.frame_cache_spin.setSingleStep(256)
        self.frame_cache_spin.setToolTip(
            "帧图像内存缓存上限（MiB）。\n"
            "GUI 预览和稠密重建会反复解码同一帧，缓存省的是这部分开销。\n"
            "位姿估计阶段不预加载：特征提取每帧只读一次，预加载没有收益，\n"
            "还会挤占特征提取的并行内存预算。\n"
            "设为 0 表示禁用缓存（退回逐次 cv2.imread）。\n"
            "参考：scale=0.5 的 1080p 帧约 1.5 MiB/帧，1500 MiB 约可缓存 1000 帧。"
        )

        self.use_accel_cb = QCheckBox("启用 Cython 加速")
        self.use_accel_cb.setChecked(True)
        self.use_accel_cb.setToolTip(
            "使用 sfm_accel.pyd 加速匹配 / 投影 / BA 残差等内核。\n"
            "关闭后全部走纯 Python，结果完全一致但慢约 1/3。\n"
            "本机没有可用的加速模块时会自动回退，无需手动关闭。")

        self.ba_threads_spin = StyledSpinBox()
        self.ba_threads_spin.setRange(1, 64)
        self.ba_threads_spin.setValue(1)
        self.ba_threads_spin.setToolTip(
            "Ceres 求解线程数。默认 1；Python 回调下单线程最快，\n"
            "多线程通常更慢，且求解顺序变化可能使结果与默认不同。")

        self.feat_workers_spin = StyledSpinBox()
        self.feat_workers_spin.setRange(0, 64)
        self.feat_workers_spin.setValue(0)
        self.feat_workers_spin.setToolTip(
            "特征提取并行进程数；0 表示按物理核与可用内存自动决定。")

        f4 = self._make_form()
        f4.addRow(
            StyledLabel("帧缓存上限(MiB):", font_size=11, color=C["text_secondary"]),
            self.frame_cache_spin,
        )
        f4.addRow(
            StyledLabel("Cython 加速:", font_size=11, color=C["text_secondary"]),
            self.use_accel_cb,
        )
        f4.addRow(
            StyledLabel("BA 线程数:", font_size=11, color=C["text_secondary"]),
            self.ba_threads_spin,
        )
        f4.addRow(
            StyledLabel("特征并行度:", font_size=11, color=C["text_secondary"]),
            self.feat_workers_spin,
        )
        self._apply_form_label_width(f4)
        cl.addLayout(f4)

        self.frame_cache_hint = StyledLabel("", font_size=10, color=C["text_muted"])
        self.frame_cache_hint.setWordWrap(True)
        cl.addWidget(self.frame_cache_hint)

        self.frame_cache_spin.valueChanged.connect(self._refresh_frame_cache_hint)
        self._refresh_frame_cache_hint(self.frame_cache_spin.value())

        parent_layout.addWidget(card)

        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        self._on_mode_changed(self.mode_combo.currentText())

    def _on_mode_changed(self, text: str):
        is_dense = "稠密" in text
        self.dense_param_widget.setVisible(is_dense)

    def _refresh_frame_cache_hint(self, val: int):
        if val <= 0:
            self.frame_cache_hint.setText(
                "○ 缓存已禁用：每帧将逐次从磁盘读取（省内存，慢）"
            )
            self.frame_cache_hint.setStyleSheet(label_qss(C["text_muted"], 10))
        elif val < 512:
            self.frame_cache_hint.setText(
                f"⚠ 缓存偏小（{val} MiB）：长序列会频繁淘汰，命中率下降"
            )
            self.frame_cache_hint.setStyleSheet(label_qss(C["warning"], 10))
        elif val < 1024:
            self.frame_cache_hint.setText(
                f"○ 缓存 {val} MiB：约可容纳 340 帧 1080p（scale=0.5）"
            )
            self.frame_cache_hint.setStyleSheet(label_qss(C["text_secondary"], 10))
        else:
            self.frame_cache_hint.setText(
                f"✓ 缓存 {val} MiB：约可容纳 {int(val / 1.5)} 帧 1080p（scale=0.5）"
            )
            self.frame_cache_hint.setStyleSheet(label_qss(C["success"], 10))

    def _apply_theme(self):
        # QCheckBox 指示器由 AppStyle 自绘（QSS 在无图片资源时无法画勾选标记）
        self.setStyleSheet(f"""
            QMainWindow, QWidget#centralRoot {{ background-color: {C["bg"]}; }}
            QWidget {{
                background-color: transparent; color: {C["text_primary"]};
                font-family: {FONT_SANS}; font-size: 12px;
            }}
            {line_edit_qss("QLineEdit")}
            QCheckBox {{
                color: {C["text_primary"]}; font-size: 12px; font-weight: 500;
                spacing: 8px; font-family: {FONT_SANS}; background: transparent;
            }}
            /* 指示器尺寸在此声明；颜色、勾选与各伪状态由 AppStyle 自绘 */
            QCheckBox::indicator {{ width: 14px; height: 14px; }}
            QCheckBox:hover {{ color: {C["on_accent"]}; }}
            QCheckBox:pressed {{ color: {C["text_primary"]}; }}
            QCheckBox:focus {{ color: {C["text_primary"]}; }}
            QCheckBox:disabled {{ color: {C["text_disabled"]}; }}
            QMessageBox {{ background-color: {C["bg_panel"]}; }}
            QMessageBox QLabel {{
                color: {C["text_primary"]}; background-color: transparent;
                font-family: {FONT_SANS}; font-size: 12px;
            }}
            QMessageBox QPushButton {{
                background-color: {C["btn_bg"]}; color: {C["text_primary"]};
                border: 1px solid {C["btn_border"]}; border-radius: {RADIUS_BTN}px;
                padding: 8px 16px; font-size: 12px; font-weight: 600;
                font-family: {FONT_SANS}; min-width: 72px;
            }}
            QMessageBox QPushButton:focus {{ border-color: {C["border_focus"]}; }}
            QMessageBox QPushButton:hover {{
                background-color: {C["btn_hover"]}; border-color: {C["btn_hover_border"]};
            }}
            QMessageBox QPushButton:pressed {{ background-color: {C["btn_pressed"]}; }}
            QMessageBox QPushButton:disabled {{
                background-color: {C["btn_disabled_bg"]}; color: {C["btn_disabled_fg"]};
                border-color: {C["btn_disabled_border"]};
            }}
            QScrollBar:vertical {{
                background: transparent; width: 6px; margin: 0; border: none;
            }}
            QScrollBar::handle:vertical {{
                background: transparent; border-radius: 3px; min-height: 24px;
            }}
            QScrollBar[hovered="true"]::handle:vertical {{ background: {C["tab_active_border"]}; }}
            QScrollBar::handle:vertical:hover {{ background: {C["scrollbar_hover"]}; }}
            QScrollBar::handle:vertical:pressed {{ background: {C["scrollbar_hover"]}; }}
            QScrollBar::handle:vertical:disabled {{ background: transparent; }}
            QScrollBar:horizontal {{
                background: transparent; height: 6px; margin: 0; border: none;
            }}
            QScrollBar::handle:horizontal {{
                background: transparent; border-radius: 3px; min-width: 24px;
            }}
            QScrollBar[hovered="true"]::handle:horizontal {{ background: {C["tab_active_border"]}; }}
            QScrollBar::handle:horizontal:hover {{ background: {C["scrollbar_hover"]}; }}
            QScrollBar::handle:horizontal:pressed {{ background: {C["scrollbar_hover"]}; }}
            QScrollBar::handle:horizontal:disabled {{ background: transparent; }}
            QScrollBar::add-line, QScrollBar::sub-line {{
                border: none; background: none; width: 0px; height: 0px;
            }}
            QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
            QSplitter::handle {{ background-color: {C["border"]}; }}
            {TAB_QSS}
        """)

    def _switch_tab(self, idx):
        self.stacked.setCurrentIndex(idx)
        btns = [self.tab_btn_preview, self.tab_btn_logs, self.tab_btn_traj]
        for i, btn in enumerate(btns):
            btn.setObjectName("tabBtnActive" if i == idx else "tabBtnInactive")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _browse_file(self, kind, target_edit):
        if kind == "source":
            if self._is_image_mode():
                path = QFileDialog.getExistingDirectory(self, "选择图片集目录")
                if path:
                    target_edit.setText(path)
                    self._show_images_preview(path)
            else:
                path, _ = QFileDialog.getOpenFileName(
                    self, "选择视频", "",
                    "视频文件 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*)")
                if path:
                    target_edit.setText(path)
                    self._show_single_preview(path)
            return
        if kind == "video":
            path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "视频文件 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*)")
        elif kind == "dir":
            path = QFileDialog.getExistingDirectory(self, "选择目录")
        elif kind in ("camera_matrix", "dist_coeffs"):
            path, _ = QFileDialog.getOpenFileName(
                self, "选择 .npy 文件", "", "NumPy 数组 (*.npy);;所有文件 (*)")
        else:
            path, _ = QFileDialog.getSaveFileName(self, "保存文件", "")
        if path:
            target_edit.setText(path)
            if kind == "video":
                self._show_single_preview(path)

    def _show_images_preview(self, image_dir):
        try:
            files = list_images(image_dir)
            if not files:
                return
            img = cv2.imread(files[len(files) // 2], cv2.IMREAD_COLOR)
            if img is not None:
                self.preview_widget.set_image(img)
        except Exception:
            pass

    def _show_single_preview(self, vp):
        """取视频中间帧作预览，失败回退第 0 帧。"""
        cap = None
        try:
            cap = cv2.VideoCapture(vp)
            if not cap.isOpened():
                return
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            if ok:
                self.preview_widget.set_image(frame)
        except Exception:
            pass
        finally:
            if cap is not None:
                cap.release()

    def _on_start(self):
        image_mode = self._is_image_mode()
        source_path = self.source_edit.text().strip()
        output_dir = self.output_dir_edit.text().strip() or "./sfm_output"
        workdir = self.workdir_edit.text().strip() or "./workdir"

        if image_mode:
            if not source_path or not os.path.isdir(source_path):
                QMessageBox.warning(self, "提示", "请选择有效的图片集目录。")
                return
        elif not source_path or not os.path.isfile(source_path):
            QMessageBox.warning(self, "提示", "请选择有效的视频文件。")
            return

        mode_map = {"均匀采样": "uniform", "智能采样": "smart", "两阶段采样": "two-stage"}
        sampling_mode = mode_map.get(self.sampling_combo.currentText(), "uniform")

        _ft_idx = self.feature_type_combo.currentIndex()
        feature_type = {0: "orb", 1: "sift", 2: "rootsift"}.get(_ft_idx, "orb")
        run_mode = "dense" if "稠密" in self.mode_combo.currentText() else "sparse"

        config = {
            "source_type": "images" if image_mode else "video",
            "video": None if image_mode else source_path,
            "image_dir": source_path if image_mode else None,
            "output_dir": output_dir,
            "workdir": workdir,
            "run_mode": run_mode,
            "sampling_mode": sampling_mode,
            "fps": self.fps_spin.value(),
            "scale": self.scale_spin.value(),
            "min_frames": self.min_frames_spin.value(),
            "max_frames": self.max_frames_spin.value(),
            "use_focal_guess": self.focal_guess_cb.isChecked(),
            "enable_loop": self.loop_cb.isChecked(),
            "enable_pgo": self.pgo_cb.isChecked(),
            "enable_global_matching": self.global_match_cb.isChecked(),
            "intrinsics_mode": ("manual" if self.intr_mode_combo.currentIndex() == 1
                                else "auto"),
            "camera_matrix_path": self.camera_matrix_edit.text().strip(),
            "dist_coeffs_path": self.dist_coeffs_edit.text().strip(),
            "self_calibrate": self.self_calib_cb.isChecked(),
            "self_calib_iter": self.self_calib_iter_cb.isChecked(),
            "rot_edge_weight": float(self.rot_edge_spin.value()),
            "pose_outlier_deg": float(self.pose_outlier_spin.value()),
            "ba_threads": int(self.ba_threads_spin.value()),
            "feat_workers": int(self.feat_workers_spin.value()),
            "use_accel": self.use_accel_cb.isChecked(),
            "pnp_probe": self.pnp_probe_cb.isChecked(),
            "feature_type": feature_type,
            "dense_downscale": self.dense_downscale_spin.value(),
            "dense_max_pairs": self.dense_pairs_spin.value(),
            "dense_voxel_ratio": self.dense_voxel_spin.value(),
            "dense_min_views": self.dense_min_views_spin.value(),
            "frame_cache_mb": self.frame_cache_spin.value(),
        }

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status_dot.set_status("running")
        self.status_text.setText("运行中…")
        self.status_text.setStyleSheet(label_qss(C["text_secondary"], 10))
        self.progress_bar.setValue(0)
        self.progress_label.setText("准备启动…")
        self.progress_label.setStyleSheet(label_qss(C["text_secondary"], 10))
        self.log_viewer.clear()

        self._log("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        self._log("  SfM 重建 启动")
        self._log("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        if image_mode:
            self._log(f"[INFO] 图片集:    {config['image_dir']}")
        else:
            self._log(f"[INFO] 视频:      {config['video']}")
        self._log(f"[INFO] 输出目录:  {config['output_dir']}")
        self._log(f"[INFO] 工作目录:  {config['workdir']}")
        self._log(f"[INFO] 运行模式:  {'稀疏 + 稠密' if run_mode == 'dense' else '稀疏重建'}")
        if image_mode:
            self._log(f"[INFO] 缩放比例:  {config['scale']:.2f}"
                      f"{'（直接引用原图）' if config['scale'] >= 0.999 else '（解码缩放后写盘）'}")
            self._log(f"[INFO] 图片数量:  "
                      f"{'全部' if config['max_frames'] <= 0 else config['max_frames']}")
        else:
            self._log(f"[INFO] 采样模式:  {config['sampling_mode']}")
            self._log(f"[INFO] 帧率:      {config['fps']} FPS")
            self._log(f"[INFO] 缩放比例:  {config['scale']:.2f}")
            self._log(f"[INFO] 帧数范围:  {config['min_frames']}–{config['max_frames']}")
        _ft_txt = {"orb": "ORB", "sift": "SIFT",
                   "rootsift": "RootSIFT（实验）"}.get(config["feature_type"],
                                                       config["feature_type"].upper())
        self._log(f"[INFO] 特征描述子: {_ft_txt}")
        self._log(f"[INFO] 初始焦距猜测: {'开（1.0×长边）' if config['use_focal_guess'] else '关'}")
        self._log(f"[INFO] 回环检测:  {'开' if config['enable_loop'] else '关'}")
        self._log(f"[INFO] 位姿图优化: {'开' if config['enable_pgo'] else '关'}")
        self._log(f"[INFO] 全局匹配:  {'开' if config['enable_global_matching'] else '关'}")
        _fw = config["feat_workers"]
        self._log(
            f"[INFO] 加速/并行: {'Cython' if config['use_accel'] else '纯 Python'}，"
            f"BA 线程 {config['ba_threads']}，特征并行 {'自动' if _fw == 0 else _fw}")
        if config["pnp_probe"]:
            self._log("[INFO] PnP 失败探针: 开（只读诊断）")
        _fcmb = config["frame_cache_mb"]
        if _fcmb <= 0:
            self._log("[INFO] 帧缓存:     已禁用")
        else:
            self._log(f"[INFO] 帧缓存:     {_fcmb} MiB（稠密阶段预加载）")
        # 界面的 _log 只进文本框，日志文件里看不到参数；这里同步写一份到 logging
        logger.info(
            "[配置] 模式=%s 输入=%s 特征=%s scale=%.2f 焦距猜测=%s "
            "回环=%s PGO=%s 全局匹配=%s 缓存=%dMiB",
            run_mode, config["image_dir"] or config["video"],
            config["feature_type"], config["scale"],
            config["use_focal_guess"], config["enable_loop"],
            config["enable_pgo"], config["enable_global_matching"], _fcmb)
        logger.info(
            "[配置] 加速=%s BA线程=%d 特征并行=%s PnP探针=%s",
            config["use_accel"], config["ba_threads"],
            config["feat_workers"] if config["feat_workers"] > 0 else "自动",
            config["pnp_probe"])
        logger.info("[配置] 输出=%s 工作目录=%s",
                    config["output_dir"], config["workdir"])
        if run_mode == "dense":
            self._log(
                f"[INFO] 稠密参数:  降采样 ×{config['dense_downscale']}，"
                f"最多 {config['dense_max_pairs']} 对，"
                f"体素 {config['dense_voxel_ratio']:.4f}"
            )

        self.worker = PipelineWorker(config)
        self.worker.log_signal.connect(self._append_log)
        self.worker.progress_signal.connect(self._update_progress)
        self.worker.finished_signal.connect(self._on_finished)
        self.worker.frame_paths_signal.connect(self._show_preview_frames)
        self.worker.sfm_result_signal.connect(self._on_sfm_result)
        self.worker.start()

    def _on_stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self._log("\n[STOP] 正在停止…")

    def _on_finished(self, success, message):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

        canceled = (not success) and message == "已取消"

        if success:
            self.status_dot.set_status("done")
            self.status_text.setText("完成")
            self.status_text.setStyleSheet(label_qss(C["success"], 10))
            self.progress_bar.setValue(100)
            self.progress_label.setText("重建完成！")
            self.progress_label.setStyleSheet(label_qss(C["success"], 10))
            self._log(f"[OK] {message}")
            self._log("[DONE] SfM 重建完成！请在输出目录查看结果。")
        elif canceled:
            self.status_dot.set_status("idle")
            self.status_text.setText("已取消")
            self.status_text.setStyleSheet(label_qss(C["text_muted"], 10))
            self.progress_label.setText("已取消")
            self.progress_label.setStyleSheet(label_qss(C["text_muted"], 10))
            self._log(f"[STOP] {message}")
        else:
            self.status_dot.set_status("error")
            self.status_text.setText("失败")
            self.status_text.setStyleSheet(label_qss(C["danger"], 10))
            self.progress_label.setText("重建失败")
            self.progress_label.setStyleSheet(label_qss(C["danger"], 10))
            self._log(f"[ERR] {message}")

        self._refresh_cache_hint()

    def _append_log(self, msg):
        self.log_viewer.append_log(msg)

    def _log(self, msg):
        self.log_viewer.append_log(msg)

    def _update_progress(self, pct, text):
        self.progress_bar.setValue(pct)
        self.progress_label.setText(text)

    def _on_sfm_result(self, payload):
        try:
            self.trajectory_page.update_from_sfm(
                payload.get("poses", []),
                payload.get("xyz"),
                payload.get("keyframes"),
                payload.get("loop_closures"),
                payload.get("frame_status"),
            )
            # 只有最终结果才切到重建结果页
            if payload.get("switch_tab", True):
                self._switch_tab(2)
        except Exception as e:
            logger.warning("绘制重建结果失败: %s", e)

    # ---- 帧预览 ----

    def _show_preview_frames(self, frame_paths):
        self._preview_paths = list(frame_paths)
        self._preview_page = 0
        self._render_preview_page()

    def _preview_available_width(self) -> int:
        return max(0, self.thumb_scroll.viewport().width())

    def _preview_available_height(self) -> int:
        return max(0, self.thumb_scroll.viewport().height())

    def _compute_preview_cols(self) -> int:
        avail = self._preview_available_width()
        card_w = 192
        cols = max(1, (avail + 8) // card_w)
        return min(cols, 10)

    def _compute_preview_rows(self) -> int:
        avail = self._preview_available_height()
        card_h = 166
        rows = max(1, (avail + 8) // card_h)
        return min(rows, 10)

    def _clear_thumbnails(self):
        while self.thumb_layout.count():
            item = self.thumb_layout.takeAt(0)
            layout = item.layout() if item else None
            if layout is not None:
                while layout.count():
                    li = layout.takeAt(0)
                    w = li.widget() if li else None
                    if w is not None:
                        w.hide()
                        w.setParent(None)
                        w.deleteLater()

    def _preview_total_pages(self) -> int:
        n = len(self._preview_paths)
        return max(1, (n + self._preview_per_page - 1) // self._preview_per_page)

    def _render_preview_page(self):
        self._preview_cols = self._compute_preview_cols()
        self._preview_rows = self._compute_preview_rows()
        self._preview_per_page = self._preview_cols * self._preview_rows

        scroll_pos = self.thumb_scroll.verticalScrollBar().value()
        self._clear_thumbnails()

        n = len(self._preview_paths)
        total_pages = self._preview_total_pages()
        self._preview_page = max(0, min(self._preview_page, total_pages - 1))
        start = self._preview_page * self._preview_per_page
        end = min(start + self._preview_per_page, n)
        page_paths = self._preview_paths[start:end]

        for i, fp in enumerate(page_paths):
            global_idx = start + i
            if i % self._preview_cols == 0:
                row = QHBoxLayout()
                row.setSpacing(SPACING_2)
                row.setAlignment(Qt.AlignCenter)
                self.thumb_layout.addLayout(row)

            try:
                if _cached_get_image is not None:
                    img = _cached_get_image(fp)
                else:
                    img = cv2.imread(fp)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                pix = QPixmap.fromImage(QImage(
                    img.tobytes(), img.shape[1], img.shape[0],
                    img.shape[1] * 3, QImage.Format_RGB888,
                ))
                pix = pix.scaled(180, 130, Qt.KeepAspectRatio, Qt.SmoothTransformation)

                lbl = QLabel()
                lbl.setPixmap(pix)
                lbl.setAlignment(Qt.AlignCenter)
                lbl.setStyleSheet(f"""
                    QLabel {{
                        background-color: {C['bg']}; border: 1px solid {C['border_light']};
                        border-radius: {RADIUS_INPUT}px;
                    }}
                """)

                card = QWidget()
                card.setObjectName("thumbCard")
                card.setAttribute(Qt.WA_StyledBackground, True)
                cl = QVBoxLayout(card)
                cl.setContentsMargins(4, 4, 4, 4)
                cl.setSpacing(SPACING_1)
                cl.addWidget(lbl)

                fl = StyledLabel(f"帧 {global_idx}", font_size=9, color=C["text_muted"])
                fl.setAlignment(Qt.AlignCenter)
                cl.addWidget(fl)

                card.setStyleSheet(
                    f"QWidget#thumbCard {{ background-color: {C['bg_card']}; "
                    f"border: 1px solid {C['border_light']}; "
                    f"border-radius: {RADIUS_BTN}px; }}")
                row.addWidget(card)
            except Exception:
                pass

        self.prev_page_btn.setEnabled(self._preview_page > 0)
        self.next_page_btn.setEnabled(self._preview_page < total_pages - 1)
        if n > 0:
            self.page_label.setText(f"帧 {start}–{end - 1} / {n}  （第 {self._preview_page + 1}/{total_pages} 页，每页 {self._preview_per_page}）")
        else:
            self.page_label.setText("无帧可预览")
        self.thumb_scroll.verticalScrollBar().setValue(min(scroll_pos, self.thumb_scroll.verticalScrollBar().maximum()))

    def _preview_prev_page(self):
        if self._preview_page > 0:
            self._preview_page -= 1
            self._render_preview_page()

    def _preview_next_page(self):
        total_pages = self._preview_total_pages()
        if self._preview_page < total_pages - 1:
            self._preview_page += 1
            self._render_preview_page()

    def _schedule_preview_relayout(self):
        if not self._preview_paths:
            return
        if self._resize_timer is None:
            self._resize_timer = QTimer(self)
            self._resize_timer.setSingleShot(True)
            self._resize_timer.timeout.connect(self._on_preview_resize_timeout)
        self._resize_timer.start(150)

    def _on_preview_resize_timeout(self):
        new_cols = self._compute_preview_cols()
        new_rows = self._compute_preview_rows()
        if new_cols != self._preview_cols or new_rows != self._preview_rows:
            self._render_preview_page()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule_preview_relayout()

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3000)
        event.accept()


# ---- 入口 ----
def main():
    setup_logging()
    set_affinity_to_all_cores()
    app = QApplication(sys.argv)
    app.setStyle(AppStyle())
    app.setApplicationName("SfM Reconstruction")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
