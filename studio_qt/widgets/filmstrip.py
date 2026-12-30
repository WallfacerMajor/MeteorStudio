"""Virtual filmstrip whose delegate requests only visible, uncached thumbnails."""
from __future__ import annotations

from collections import OrderedDict
from html import escape
from pathlib import Path

from PySide6.QtCore import (QAbstractListModel, QEasingCurve, QEvent, QItemSelection, QItemSelectionModel, QModelIndex, QObject, QPoint,
                            QPropertyAnimation, QPointF, QRectF, QThreadPool, QRunnable, QTimer,
                            QSize, QSizeF, QSignalBlocker, Qt, Signal)
from PySide6.QtGui import QColor, QIcon, QImage, QImageReader, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListView, QMenu, QSizePolicy, QStyle, QStyledItemDelegate, QToolButton,
                               QVBoxLayout, QWidget, QWidgetAction)

from studio_qt.asset_annotations import (COLOR_LABELS, COLOR_SHORTCUTS, FLAG_LABELS, FLAG_SHORTCUTS, LABEL_COLORS,
                                         asset_path_key, normalize_annotation)
from studio_qt.theme import CANVAS, LINE, MUTED, STATE_COLORS, TEXT


def rgb_image(rgb) -> QImage:
    height, width = rgb.shape[:2]
    return QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()


def color_label_icon(color):
    swatch = QPixmap(14, 14)
    swatch.fill(QColor(LABEL_COLORS[color]))
    return QIcon(swatch)


class ThumbnailSignals(QObject):
    ready = Signal(object, QImage)


class ThumbnailTask(QRunnable):
    def __init__(self, key, signals, proxy_cache, cached_only=False, fallback_on_miss=False, item=None):
        super().__init__()
        self.key = key
        self.signals = signals
        self.proxy_cache = proxy_cache
        self.cached_only = cached_only
        self.fallback_on_miss = fallback_on_miss
        self.item = item

    def run(self):
        path, proxy, *_ = self.key
        try:
            source = Path(proxy or path)
            if self.item is not None and self.item.get("kind") in ("video", "video_clip"):
                image = self._read_video_clip_thumbnail()
                self.signals.ready.emit(self.key, image)
                return
            cached_only = self.cached_only
            image = QImage()
            if cached_only:
                from studio_qt.modules.composite_cache import patch_store

                store = patch_store([source])
                cached_only = store is not None and store.reason == "ready"
            if cached_only:
                from studio_qt.modules.composite_cache import cached_thumbnail

                pixels = cached_thumbnail(source)
                if pixels is not None:
                    image = rgb_image(pixels)
            if image.isNull() and (not cached_only or self.fallback_on_miss):
                image = self._read_thumbnail(path, proxy, source)
        except Exception:
            image = QImage()
        try:
            self.signals.ready.emit(self.key, image)
        except RuntimeError:
            pass  # The workbench closed during a decode.

    def _read_video_clip_thumbnail(self):
        """Seek one representative source frame only for a visible clip card."""
        import cv2
        from video_meteor_core import read_video_frame

        item = self.item
        pixels = read_video_frame(Path(item.get("video_clip_source", item["path"])),
                                  int(item.get("video_clip_frame", 0)))
        crop = item.get("video_clip_crop")
        if crop:
            height, width = pixels.shape[:2]
            x0, y0, x1, y1 = crop
            left, top = max(0, int(x0 * width)), max(0, int(y0 * height))
            right, bottom = min(width, int(x1 * width)), min(height, int(y1 * height))
            if right > left and bottom > top:
                pixels = pixels[top:bottom, left:right]
        height, width = pixels.shape[:2]
        factor = min(1., 192 / width, 134 / height)
        if factor < 1:
            pixels = cv2.resize(pixels, (max(1, round(width * factor)), max(1, round(height * factor))),
                                interpolation=cv2.INTER_AREA)
        return rgb_image(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))

    def _read_thumbnail(self, path, proxy, source):
        if self.proxy_cache is not None:
            pixels = self.proxy_cache.display(path, proxy)
            return rgb_image(pixels).scaled(
                192, 134, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        reader = QImageReader(str(source))
        reader.setAutoTransform(True)
        size = reader.size()
        if size.isValid():
            reader.setScaledSize(size.scaled(192, 134, Qt.AspectRatioMode.KeepAspectRatio))
        image = reader.read()
        if not image.isNull():
            return image
        import numpy as np
        from meteor_screening_core import screening_fast_preview

        return rgb_image(np.ascontiguousarray(screening_fast_preview(Path(path), 192, source)))


class FilmstripModel(QAbstractListModel):
    def __init__(self, parent):
        super().__init__(parent)
        self.items: list[dict] = []
        self.rows: dict[str, int] = {}

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.items)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        item = self.items[index.row()]
        if role == Qt.ItemDataRole.UserRole:
            return item
        if role == Qt.ItemDataRole.AccessibleTextRole:
            return item.get("accessible_title", item.get("display_name", Path(item["path"]).name))
        if role == Qt.ItemDataRole.DisplayRole:
            return item.get("list_label") or item.get("title") or Path(item["path"]).name
        if role == Qt.ItemDataRole.ToolTipRole:
            return item.get("tooltip", item["path"])
        return None

    def set_items(self, items):
        rows = {item["path"]: index for index, item in enumerate(items)}
        if rows != self.rows:
            self.beginResetModel()
            self.items = items
            self.rows = rows
            self.endResetModel()
        elif items != self.items:
            self.items = items
            self.dataChanged.emit(self.index(0), self.index(len(items) - 1))


class FilmstripDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return self.parent().card_size

    def _geometry(self, rect, item, font_metrics):
        card = QRectF(rect.adjusted(3, 3, -3, -3))
        short = self.parent()._short
        line_height = font_metrics.height()
        detail = item.get("detail")
        if short:
            photo = QRectF(card.left() + 3, card.top() + 2, 46, card.height() - 5)
            footer = QRectF(photo.right() + 4, card.top(), max(0., card.right() - photo.right() - 7),
                            card.height() - 2)
        else:
            # Keep a usable image even when the user drags the strip down to one caption line.
            footer_height = (2 if detail and card.height() >= 2 * line_height + 30 else 1) * line_height
            photo = card.adjusted(3, 3, -3, -footer_height - 6)
            footer = QRectF(card.left() + 5, photo.bottom() + 2, card.width() - 10, footer_height)
        badge = item.get("badge")
        badge_rect = QRectF()
        if badge:
            area = footer if short else photo
            width = min(area.width(), font_metrics.horizontalAdvance(str(badge)) + 8)
            height = min(17, line_height + 2) if not short else min(15, max(8., footer.height() - line_height))
            badge_rect = QRectF(area.right() - width, area.top(), width, height)
            if short:
                footer.adjust(0, min(height, max(0., footer.height() - line_height)), 0, 0)
        marker = QRectF()
        label_right = photo.right() - 2 if short or not badge else badge_rect.left() - 2
        if item["annotation_flag"] != "none" or item["annotation_color"] != "none":
            marker_width, marker_height = (12, 10) if short else (19, 15)
            marker = QRectF(label_right - marker_width, photo.top() + 1, marker_width, marker_height)
            label_right = marker.left() - 2
        label = QRectF(photo.left() + 1, photo.top(), max(0., label_right - photo.left() - 1),
                       min(photo.height(), line_height + 2))
        return card, photo, footer, badge_rect, marker, label

    def label_rect(self, rect, item, font_metrics):
        return self._geometry(rect, item, font_metrics)[-1]

    def label_hit(self, rect, item, pos, font_metrics):
        return self._label_chip(self.label_rect(rect, item, font_metrics), item, font_metrics)[0].contains(QPointF(pos))

    @staticmethod
    def _label_chip(label, item, font_metrics):
        text = font_metrics.elidedText(item["display_name"], Qt.TextElideMode.ElideRight,
                                       max(0, int(label.width()) - 4))
        label.setWidth(min(label.width(), font_metrics.horizontalAdvance(text) + 4))
        return label, text

    def paint(self, painter, option, index):
        item = index.data(Qt.ItemDataRole.UserRole)
        blocked = item.get("selection_blocked", False)
        selected = not blocked and bool(option.state & QStyle.StateFlag.State_Selected)
        strip = self.parent()
        metrics = painter.fontMetrics()
        card, photo, footer, badge_rect, marker, label = self._geometry(option.rect, item, metrics)
        painter.save()
        painter.fillRect(card, QColor("#26394c" if selected else "#212730"))
        painter.fillRect(photo, QColor(CANVAS))
        if blocked:
            painter.setOpacity(.68)
        image = self.parent().thumbnail(item)
        if image is not None and not image.isNull():
            size = image.size().scaled(photo.size().toSize(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRectF(QPointF(), QSizeF(size))
            target.moveCenter(photo.center())
            painter.drawImage(target, image)
        badge = item.get("badge")
        if badge:
            painter.fillRect(badge_rect, QColor(16, 19, 24, 218))
            painter.save()
            if strip._short and badge_rect.height() < metrics.height():
                font = painter.font()
                font.setPixelSize(max(7, int(badge_rect.height()) - 1))
                painter.setFont(font)
            painter.setPen(QColor(TEXT))
            badge_text = painter.fontMetrics().elidedText(str(badge), Qt.TextElideMode.ElideRight,
                                                          int(badge_rect.width()))
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge_text)
            painter.restore()
        flag, color = item["annotation_flag"], item["annotation_color"]
        if not marker.isEmpty():
            painter.save()
            self._paint_annotation_mark(painter, marker, flag, color)
            painter.restore()
        stars = item["annotation_rating"]
        if stars and photo.height() >= label.height() + 12:
            annotation = f"{stars}★" if strip._short else "★" * stars
            width = min(photo.width(), painter.fontMetrics().horizontalAdvance(annotation) + 8)
            box = QRectF(photo.left(), photo.bottom() - 15, width, 15)
            painter.fillRect(box, QColor(16, 19, 24, 225))
            painter.setPen(QColor(TEXT))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, annotation)
        chip, text = self._label_chip(label, item, metrics)
        painter.fillRect(chip, QColor(16, 19, 24, 218))
        painter.setPen(QColor(TEXT))
        painter.drawText(chip.adjusted(2, 0, -2, 0), Qt.AlignmentFlag.AlignVCenter, text)
        self._paint_footer(painter, footer, item, selected)
        state = STATE_COLORS.get(None if blocked else item.get("state"), STATE_COLORS["neutral"])
        painter.fillRect(QRectF(card.left(), card.bottom() - 2, card.width(), 3), QColor(state))
        primary = strip.multi_select and selected and index == strip.view.currentIndex()
        painter.setPen(QPen(QColor("#a4d5ff" if primary else "#5aa9f0" if selected else LINE), 2 if primary else 1))
        painter.drawRect(card.adjusted(0.5, 0.5, -0.5, -0.5))
        painter.restore()

    @staticmethod
    def _paint_footer(painter, footer, item, selected):
        metrics = painter.fontMetrics()
        height = metrics.height()
        title, detail = item["list_label"], item.get("detail")
        first = QRectF(footer)
        if detail and footer.height() >= 2 * height:
            first.setHeight(height)
            second = QRectF(footer.left(), first.bottom(), footer.width(), height)
            painter.setPen(QColor(MUTED))
            painter.drawText(second, Qt.AlignmentFlag.AlignVCenter,
                             metrics.elidedText(detail, Qt.TextElideMode.ElideRight, int(second.width())))
        elif detail and metrics.horizontalAdvance(f"{title} · {detail}") <= footer.width():
            title = f"{title} · {detail}"
        painter.setPen(QColor(TEXT if selected else MUTED))
        painter.drawText(first, Qt.AlignmentFlag.AlignVCenter,
                         metrics.elidedText(title, Qt.TextElideMode.ElideRight, int(first.width())))

    @staticmethod
    def _paint_annotation_mark(painter, marker, flag, color):
        painter.translate(marker.topLeft())
        painter.scale(marker.width() / 19, marker.height() / 15)
        x, y = 0, 0
        ink = QColor(LABEL_COLORS.get(color, "#ff6472" if flag == "rejected" else "#eef2f5"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(16, 19, 24, 235))
        painter.drawRoundedRect(QRectF(x, y, 19, 15), 2, 2)
        painter.setBrush(ink)
        if flag == "none":
            painter.drawRoundedRect(QRectF(x + 3, y + 3, 13, 9), 1, 1)
            return
        painter.drawRect(QRectF(x + 3, y + 2, 2, 11))
        painter.drawPolygon(QPolygonF([QPointF(x + 5, y + 2), QPointF(x + 16, y + 2),
                                       QPointF(x + 14, y + 6), QPointF(x + 16, y + 10),
                                       QPointF(x + 5, y + 10)]))
        if flag == "rejected":
            painter.setPen(QPen(QColor("#22242a"), 1.4))
            painter.drawLine(QPointF(x + 8, y + 4), QPointF(x + 12, y + 8))
            painter.drawLine(QPointF(x + 8, y + 8), QPointF(x + 12, y + 4))


class FilmstripView(QListView):
    contextRequested = Signal(str, QPoint)
    cardClicked = Signal(QModelIndex, Qt.KeyboardModifier)
    cardRangeDragged = Signal(QModelIndex, QModelIndex, Qt.KeyboardModifier)
    labelClicked = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.multi_select = False
        self._pressed_card = QModelIndex()
        self._pressed_label = None
        self._pressed_position = QPoint()
        self._drag_position = None
        self._range_scroll = QTimer(self)
        self._range_scroll.setInterval(42)
        self._range_scroll.timeout.connect(self._scroll_drag_edge)

    def mousePressEvent(self, event):
        if self.multi_select and event.button() == Qt.MouseButton.LeftButton:
            self._pressed_position = event.position().toPoint()
            self._pressed_card = self.indexAt(self._pressed_position)
        if event.button() == Qt.MouseButton.LeftButton and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            self._pressed_label = self._label_path_at(event.position().toPoint())
            if self._pressed_label is not None:
                event.accept()
                return
        if self._keep_context_selection(event):
            event.accept()
            return
        if self.multi_select and event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.multi_select and self._pressed_card.isValid() and event.buttons() & Qt.MouseButton.LeftButton:
            point = event.position().toPoint()
            if (point - self._pressed_position).manhattanLength() >= QApplication.startDragDistance():
                self._drag_position = point
                if not self._range_scroll.isActive():
                    self._range_scroll.start()
                event.accept()
                return
        super().mouseMoveEvent(event)

    def focusOutEvent(self, event):
        self._range_scroll.stop()
        self._pressed_card = QModelIndex()
        self._pressed_label = self._drag_position = None
        super().focusOutEvent(event)

    def _scroll_drag_edge(self):
        if self._drag_position is not None:
            x = self._drag_position.x()
            edge = 20
            delta = min(0, x - edge) + max(0, x - self.viewport().width() + edge)
            if delta:
                bar = self.horizontalScrollBar()
                bar.setValue(bar.value() + max(-28, min(28, delta)))

    def _range_target_index(self, position):
        rect = self.viewport().rect()
        point = QPoint(min(rect.right(), max(rect.left(), position.x())),
                       min(rect.bottom(), max(rect.top(), position.y())))
        index = self.indexAt(point)
        if not index.isValid():
            for delta in (4, 8, 14):
                for x in (point.x() - delta, point.x() + delta):
                    index = self.indexAt(QPoint(x, rect.center().y()))
                    if index.isValid():
                        return index
        return index

    def mouseReleaseEvent(self, event):
        if self.multi_select and event.button() == Qt.MouseButton.LeftButton:
            self._range_scroll.stop()
            point = event.position().toPoint()
            dragged = (self._drag_position is not None or
                       (point - self._pressed_position).manhattanLength() >= QApplication.startDragDistance())
            self._drag_position = None
            start = self._pressed_card
            if dragged and start.isValid():
                end = self._range_target_index(point)
                self._pressed_card, self._pressed_label = QModelIndex(), None
                if end.isValid():
                    self.cardRangeDragged.emit(start, end, event.modifiers())
                event.accept()
                return
        if event.button() == Qt.MouseButton.LeftButton and self._pressed_label is not None:
            path, self._pressed_label = self._pressed_label, None
            self._pressed_card = QModelIndex()
            if path == self._label_path_at(event.position().toPoint()):
                self.labelClicked.emit(path)
            event.accept()
            return
        if self._keep_context_selection(event):
            event.accept()
            return
        if self.multi_select and event.button() == Qt.MouseButton.LeftButton:
            pressed, self._pressed_card = self._pressed_card, QModelIndex()
            index = self.indexAt(event.position().toPoint())
            if index.isValid() and index == pressed:
                self.cardClicked.emit(index, event.modifiers())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _keep_context_selection(self, event):
        return event.button() == Qt.MouseButton.RightButton and (
            self.multi_select or (self.selectionMode() == QAbstractItemView.SelectionMode.ExtendedSelection and
                                  self.selectionModel().isSelected(self.indexAt(event.position().toPoint()))))

    def _label_path_at(self, point):
        index = self.indexAt(point)
        if index.isValid():
            item = index.data(Qt.ItemDataRole.UserRole)
            if self.itemDelegate().label_hit(self.visualRect(index), item, point, self.fontMetrics()):
                return item["path"]
        return None

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._label_path_at(event.position().toPoint()) is not None:
            event.accept()
            return
        if self.multi_select and event.button() == Qt.MouseButton.LeftButton:
            # The first click already handled the selection and preview.
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event):
        if self.parent().handle_annotation_key(event):
            return
        if self.multi_select and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            step = -1 if event.key() == Qt.Key.Key_Left else 1
            self.parent().move_selection(step, event.modifiers())
            event.accept()
            return
        super().keyPressEvent(event)

    def contextMenuEvent(self, event):
        index = self.indexAt(event.pos())
        if index.isValid():
            self.contextRequested.emit(index.data(Qt.ItemDataRole.UserRole)["path"], event.globalPos())
            event.accept()
        else:
            super().contextMenuEvent(event)

    def wheelEvent(self, event):
        delta = event.pixelDelta()
        amount = delta.x() or delta.y()
        if not amount:
            angle = event.angleDelta()
            amount = (angle.x() or angle.y()) * 2 // 3
        if amount:
            bar = self.horizontalScrollBar()
            bar.setValue(bar.value() - amount)
            event.accept()
        else:
            super().wheelEvent(event)


class FilmstripLabelEdit(QLineEdit):
    cancelled = Signal()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()
            event.accept()
        else:
            super().keyPressEvent(event)


class Filmstrip(QWidget):
    pathSelected = Signal(str)
    selectionChanged = Signal(object)
    allSelected = Signal(object)
    contextRequested = Signal(str, QPoint)
    countChanged = Signal(str)
    annotationRequested = Signal(object, object)
    _UNFILTERED = ("", "", "", 0, "")

    def __init__(self, parent=None, *, docked=False):
        super().__init__(parent)
        self.setObjectName("filmstrip")
        self.setProperty("panel", True)
        self._short = False
        self._view_height = None
        self._label_editor = None
        self._editing_label = None
        self.card_size = QSize()
        self.model = FilmstripModel(self)
        self.view = FilmstripView(self)
        self.view.setObjectName("filmstripView")
        self.view.contextRequested.connect(self._context_menu)
        self.view.labelClicked.connect(self.edit_label)
        self.view.setModel(self.model)
        self.view.setItemDelegate(FilmstripDelegate(self))
        self.view.setFlow(QListView.Flow.LeftToRight)
        self.view.setWrapping(False)
        self.view.setUniformItemSizes(True)
        self.view.setResizeMode(QListView.ResizeMode.Fixed)
        self.view.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        scrollbar = self.view.horizontalScrollBar()
        scrollbar.rangeChanged.connect(lambda minimum, maximum: scrollbar.setEnabled(maximum > minimum))
        scrollbar.valueChanged.connect(self._place_label_editor)
        scrollbar.setEnabled(scrollbar.maximum() > scrollbar.minimum())
        self.view.setStyleSheet("QListView { border:0; background:#181c22; }")
        self.collapse = QToolButton(self)
        self.collapse.setText("收起胶片")
        self.collapse.clicked.connect(self.toggle)
        self.count = QLabel(self)
        self.count.setProperty("muted", True)
        self.count.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._workspace = ""
        self._edge_centering = False
        self._multi_paths = ()
        self._primary_path = None
        self._range_anchor = None
        self._range_order = ()
        self._video_range_source = None
        self._navigation_path = None
        self._navigation_order = ()
        self._filters = {}
        self._raw_items = []
        self._raw_by_path = {}
        self._current_path = None
        self._annotations = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 0, 8, 2)
        layout.setSpacing(0)
        self.controls = QWidget(self)
        bar = QHBoxLayout(self.controls)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(8)
        if docked:
            self.collapse.hide()
        else:
            bar.addWidget(self.collapse)
        bar.addWidget(self.count)
        bar.addStretch()
        self._build_filters(bar)
        compact = "QToolButton { min-height:16px; padding:0 5px; border:0; }"
        for tool in (self.collapse, self.filter_button, self.clear_filter_button):
            tool.setStyleSheet(compact)
        if not docked:
            layout.addWidget(self.controls)
        layout.addWidget(self.view)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(3)
        self._signals = ThumbnailSignals(self)
        self._signals.ready.connect(self._thumbnail_ready, Qt.ConnectionType.QueuedConnection)
        self._pending: set[tuple] = set()
        self._video_sources = {}
        self._cache = OrderedDict()
        self._setting_items = False
        self._suppress_click_path = None
        self._animation = QPropertyAnimation(self.view.horizontalScrollBar(), b"value", self)
        self._animation.setDuration(145)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.view.selectionModel().currentChanged.connect(self._changed)
        self.view.clicked.connect(self._clicked)
        self.view.cardClicked.connect(self._select_card)
        self.view.cardRangeDragged.connect(self._select_dragged_cards)
        self.set_view_height(110)
        self.set_items([])

    def _build_filters(self, bar):
        self.search = QLineEdit(self)
        self.search.setObjectName("filmstripSearch")
        self.search.setPlaceholderText("搜索标签或素材")
        self.search.setAccessibleName("搜索标签或原始素材名称")
        self.search.setClearButtonEnabled(True)
        self.search.setMaximumWidth(208)
        self.search.setStyleSheet("QLineEdit { min-height:16px; padding:0 5px; }")
        self.filter_button = QToolButton(self)
        self.filter_button.setObjectName("filmstripFilter")
        self.filter_button.setText("标注筛选")
        self.filter_button.setToolTip("按旗标、星级或颜色筛选胶片带")
        self.filter_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.filter_menu = QMenu(self.filter_button)
        panel = QWidget(self.filter_menu)
        form = QFormLayout(panel)
        form.setContentsMargins(9, 8, 9, 8)
        form.setSpacing(6)
        self.flag_filter = QComboBox(panel)
        self.flag_filter.setObjectName("filmstripFlagFilter")
        self.flag_filter.addItem("不限", "")
        for value, name in FLAG_LABELS.items():
            self.flag_filter.addItem(name, value)
        self.color_filter = QComboBox(panel)
        self.color_filter.setObjectName("filmstripColorFilter")
        self.color_filter.addItem("不限", "")
        for value, name in COLOR_LABELS.items():
            self.color_filter.addItem(color_label_icon(value) if value in LABEL_COLORS else QIcon(), name, value)
        self.rating_match = QComboBox(panel)
        self.rating_match.setObjectName("filmstripRatingMatch")
        for name, value in (("不限", ""), ("至少", "min"), ("正好", "exact"), ("至多", "max")):
            self.rating_match.addItem(name, value)
        self.rating_filter = QComboBox(panel)
        self.rating_filter.setObjectName("filmstripRatingFilter")
        self.rating_filter.addItem("未评分", 0)
        for value in range(1, 6):
            self.rating_filter.addItem(f"{value} 星", value)
        star_row = QHBoxLayout()
        star_row.setContentsMargins(0, 0, 0, 0)
        star_row.addWidget(self.rating_match)
        star_row.addWidget(self.rating_filter)
        form.addRow("旗标", self.flag_filter)
        form.addRow("星级", star_row)
        form.addRow("颜色", self.color_filter)
        popup = QWidgetAction(self.filter_menu)
        popup.setDefaultWidget(panel)
        self.filter_menu.addAction(popup)
        self.filter_button.setMenu(self.filter_menu)
        self.clear_filter_button = QToolButton(self)
        self.clear_filter_button.setObjectName("filmstripClearFilters")
        self.clear_filter_button.setText("清除筛选")
        self.clear_filter_button.clicked.connect(self.clear_filters)
        bar.addWidget(self.search)
        bar.addWidget(self.filter_button)
        bar.addWidget(self.clear_filter_button)
        self.search.textChanged.connect(self._filters_changed)
        for control in (self.flag_filter, self.rating_match, self.rating_filter, self.color_filter):
            control.currentIndexChanged.connect(self._filters_changed)
        self._set_filter_controls(self._UNFILTERED)

    def set_workspace(self, key):
        if self._workspace != key:
            self._workspace = key
            self.view.multi_select = key == "live_video"
            self._multi_paths = ()
            self._primary_path = None
            self._range_anchor = None
            self._range_order = ()
            self._video_range_source = None
            self._navigation_path = None
            self._navigation_order = ()
            with QSignalBlocker(self.view.selectionModel()):
                self.view.selectionModel().clear()
            self.view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection if key == "screening"
                                       else QAbstractItemView.SelectionMode.NoSelection if self.multi_select
                                       else QAbstractItemView.SelectionMode.SingleSelection)
            live = key == "live_video"
            self.search.setPlaceholderText("搜索序号、标签或素材" if live else "搜索标签或素材")
            self.search.setAccessibleName("搜索流星序号、标签或原始素材名称" if live else "搜索标签或原始素材名称")
            self.search.setToolTip("输入 261 或 #261 可按完整流星序号搜索。" if live else "")
            self._set_filter_controls(self._filters.get(key, self._UNFILTERED))

    @property
    def multi_select(self):
        return self.view.multi_select

    def set_edge_centering(self, enabled):
        self._edge_centering = bool(enabled)

    def center_edge_selection(self, path):
        """Keep neighboring cards visible when navigating to an edge card."""
        if not self._edge_centering or self._workspace != "live_video" or not self.view.isVisible():
            return
        index = self.model.index(self.model.rows.get(path, -1))
        if not index.isValid():
            return
        card = self.view.visualRect(index)
        viewport = self.view.viewport().rect()
        margin = min(card.width() // 2, viewport.width() // 4)
        if card.left() < viewport.left() + margin or card.right() > viewport.right() - margin:
            self._animation.stop()
            self.view.scrollTo(index, QAbstractItemView.ScrollHint.PositionAtCenter)

    def reset_filters(self):
        self._filters.clear()
        self._set_filter_controls(self._UNFILTERED)

    def clear_filters(self):
        self._filters.pop(self._workspace, None)
        self._set_filter_controls(self._UNFILTERED)
        self._render_after_filter()

    def _set_filter_controls(self, options):
        query, flag, match, rating, color = options
        with (QSignalBlocker(self.search), QSignalBlocker(self.flag_filter),
              QSignalBlocker(self.rating_match), QSignalBlocker(self.rating_filter), QSignalBlocker(self.color_filter)):
            self.search.setText(query)
            for control, value in ((self.flag_filter, flag), (self.rating_match, match),
                                   (self.rating_filter, rating), (self.color_filter, color)):
                control.setCurrentIndex(control.findData(value))
        self._show_filter_state(options)

    def _show_filter_state(self, options):
        query, flag, match, _, color = options
        self.rating_filter.setEnabled(bool(match))
        self.clear_filter_button.setVisible(bool(query.strip() or flag or match or color))
        self.filter_button.setText("标注 · 已筛选" if flag or match or color else "标注筛选")

    def _filters_changed(self, *_):
        options = (self.search.text(), self.flag_filter.currentData(), self.rating_match.currentData(),
                   self.rating_filter.currentData(), self.color_filter.currentData())
        self._filters[self._workspace] = options
        self._show_filter_state(options)
        self._render_after_filter()

    def _render_after_filter(self):
        before = self._multi_paths
        self._render_items(preserve_scroll=True)
        if self.multi_select and before != self._multi_paths:
            self.selectionChanged.emit(self._multi_paths)

    @staticmethod
    def default_name(item):
        title = item.get("title")
        return Path(item["path"]).stem if not title or (item.get("kind") == "video" and title == "原视频") else title

    def raw_item(self, path):
        return self._raw_by_path.get(path, {"path": path})

    def matched_candidate_number(self, path):
        row = self.model.rows.get(path)
        return self.model.items[row].get("matched_candidate_number") if row is not None else None

    def annotation_key(self, path):
        return self.raw_item(path).get("annotation_key") or asset_path_key(path)

    def _annotation_paths(self, path=None):
        selected = self.selected_paths()
        return selected if path is None or path in selected else (path,)

    def _request_annotation(self, paths, field, value):
        keys = tuple(dict.fromkeys(self.annotation_key(path) for path in paths))
        if not keys:
            return
        if field == "color" and value != "none" and all(self._annotations.get(key, {}).get("color") == value
                                                        for key in keys):
            value = "none"
        self.annotationRequested.emit(keys, {field: value})

    def handle_annotation_key(self, event):
        if not self.view.isVisible() or QApplication.focusWidget() not in (self.view, self.view.viewport()):
            return False
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if modifiers not in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier):
            return False
        key = event.key()
        if Qt.Key.Key_0 <= key <= Qt.Key.Key_5:
            field, value = "rating", key - Qt.Key.Key_0
        elif Qt.Key.Key_6 <= key <= Qt.Key.Key_9:
            field, value = "color", ("red", "yellow", "green", "blue")[key - Qt.Key.Key_6]
        elif key in (Qt.Key.Key_P, Qt.Key.Key_X, Qt.Key.Key_U):
            field, value = "flag", {Qt.Key.Key_P: "flagged", Qt.Key.Key_X: "rejected", Qt.Key.Key_U: "none"}[key]
        else:
            return False
        if event.type() == QEvent.Type.KeyPress and not event.isAutoRepeat():
            paths = self._annotation_paths()
            next_path = None
            if len(paths) == 1 and modifiers == Qt.KeyboardModifier.ShiftModifier:
                next_row = self.model.rows[paths[0]] + 1
                if next_row < len(self.model.items):
                    next_path = self.model.items[next_row]["path"]
            self._request_annotation(paths, field, value)
            if next_path in self.model.rows:
                index = self.model.index(self.model.rows[next_path])
                if self.multi_select:
                    self._select_card(index, Qt.KeyboardModifier.NoModifier)
                else:
                    self.view.setCurrentIndex(index)
                self.view.scrollTo(index, QAbstractItemView.ScrollHint.EnsureVisible)
        event.accept()
        return True

    def add_annotation_actions(self, menu, path):
        menu.addAction("编辑标签…", lambda: self.edit_label(path))
        paths = self._annotation_paths(path)
        records = [normalize_annotation(self._annotations.get(self.annotation_key(item))) for item in paths]
        ratings = {0: "清除星级", **{value: f"{value} 星" for value in range(1, 6)}}
        groups = (("旗标", "flag", FLAG_LABELS, FLAG_SHORTCUTS),
                  ("星级", "rating", ratings, {value: str(value) for value in ratings}),
                  ("颜色标记", "color", COLOR_LABELS, COLOR_SHORTCUTS))
        for title, field, labels, shortcuts in groups:
            submenu = menu.addMenu(title)
            for value, label in labels.items():
                suffix = f"\t{shortcuts[value]}" if value in shortcuts else ""
                action = submenu.addAction(label + suffix)
                if field == "color" and value in LABEL_COLORS:
                    action.setIcon(color_label_icon(value))
                action.setCheckable(True)
                action.setChecked(bool(records) and all(record[field] == value for record in records))
                action.triggered.connect(lambda checked=False, field=field, value=value:
                                         self._request_annotation(paths, field, value))

    def edit_label(self, path):
        row = self.model.rows.get(path)
        if row is None:
            return
        if self._editing_label == path:
            self._label_editor.setFocus()
            return
        self._finish_label_editor(save=True)
        index = self.model.index(self.model.rows.get(path, -1))
        if not index.isValid():
            return
        self.view.scrollTo(index, QAbstractItemView.ScrollHint.EnsureVisible)
        editor = FilmstripLabelEdit(self.view.viewport())
        editor.setObjectName("filmstripLabelEditor")
        editor.setAccessibleName("编辑素材标签")
        editor.setPlaceholderText("未命名")
        editor.setText(index.data(Qt.ItemDataRole.UserRole)["annotation_label"])
        editor.editingFinished.connect(lambda: self._finish_label_editor(save=True))
        editor.cancelled.connect(lambda: self._finish_label_editor(save=False))
        self._label_editor, self._editing_label = editor, path
        self._place_label_editor()
        editor.show()
        editor.setFocus()
        editor.selectAll()

    def _place_label_editor(self):
        editor, path = self._label_editor, self._editing_label
        if editor is None or path not in self.model.rows:
            return
        index = self.model.index(self.model.rows[path])
        rect = self.view.visualRect(index)
        item = index.data(Qt.ItemDataRole.UserRole)
        label = self.view.itemDelegate().label_rect(rect, item, self.view.fontMetrics()).toAlignedRect()
        width = min(max(24, label.width()), self.view.viewport().width())
        label.setWidth(width)
        label.moveLeft(max(0, min(label.left(), self.view.viewport().width() - width)))
        editor.setGeometry(label)

    def _finish_label_editor(self, *, save):
        editor, path = self._label_editor, self._editing_label
        if editor is None:
            return
        focused = editor.hasFocus()
        value = editor.text().strip()
        self._label_editor = self._editing_label = None
        editor.hide()
        editor.deleteLater()
        if save:
            self._request_annotation((path,), "label", value)
        if focused and self.view.isVisible():
            self.view.setFocus()

    def set_annotations(self, annotations, *, refresh=True):
        self._annotations = annotations
        if refresh:
            self._render_after_filter()

    def toggle(self):
        collapsed = not self.view.isHidden()
        self.view.setVisible(not collapsed)
        self.collapse.setText("展开胶片" if collapsed else "收起胶片")

    def set_view_height(self, height):
        if self._view_height == height:
            return
        self._view_height = height
        self._short = height < 54
        # Reserve the horizontal scrollbar's slot when sizing the picture cards.
        scroll_height = self.view.horizontalScrollBar().sizeHint().height()
        card_height = height - scroll_height
        self.card_size = QSize(max(102, round(1.50 * card_height + 10)), card_height)
        self.view.setFixedHeight(height)
        self.view.doItemsLayout()
        self._place_label_editor()
        primary = self.view.currentIndex()
        if primary.isValid():
            self.view.scrollTo(primary, QAbstractItemView.ScrollHint.EnsureVisible)
            rect = self.view.visualRect(primary)
            bar = self.view.horizontalScrollBar()
            correction = max(0, rect.right() - self.view.viewport().rect().right()) + min(0, rect.left())
            if correction:
                bar.setValue(bar.value() + correction)

    def _changed(self, current, previous):
        if not self.multi_select and not self._setting_items and current.isValid():
            path = current.data(Qt.ItemDataRole.UserRole)["path"]
            self._suppress_click_path = path
            QTimer.singleShot(0, self._clear_suppressed_click)
            self.pathSelected.emit(path)

    def _clear_suppressed_click(self):
        self._suppress_click_path = None

    def _clicked(self, index):
        if self.multi_select:
            return
        path = index.data(Qt.ItemDataRole.UserRole)["path"]
        if path != self._suppress_click_path:
            self.pathSelected.emit(path)
        self._suppress_click_path = None

    def _remember_navigation(self, path):
        self._navigation_path = path
        self._navigation_order = tuple(self.model.rows)

    def _navigation_row(self, step):
        rows = self.model.rows
        path = self._navigation_path
        if path in rows:
            return rows[path] + step
        if path in self._navigation_order:
            position = self._navigation_order.index(path)
            before = self._navigation_order[:position][::-1]
            after = self._navigation_order[position + 1:]
            for candidate in (before + after if step < 0 else after + before):
                if candidate in rows:
                    return rows[candidate]
        return self.view.currentIndex().row() + step

    def move_selection(self, step, modifiers=Qt.KeyboardModifier.NoModifier):
        if not self.model.items:
            return
        target = self._navigation_row(step) if self.multi_select else self.view.currentIndex().row() + step
        row = min(len(self.model.items) - 1, max(0, target))
        if self._workspace == "screening":
            # Plain navigation replaces the selection before screening refreshes the active path.
            self.view.selectionModel().select(self.model.index(row), QItemSelectionModel.SelectionFlag.ClearAndSelect)
        if self.multi_select:
            path = self.model.items[row]["path"]
            self._select_card(self.model.index(row), modifiers)
            self.view.scrollTo(self.model.index(self.model.rows.get(path, -1)), QAbstractItemView.ScrollHint.EnsureVisible)
            return
        self.pathSelected.emit(self.model.items[row]["path"])

    def _context_menu(self, path, position):
        if self.multi_select and not self._selection_blocked(path) and path not in self._multi_paths:
            self._primary_path = path
            self._set_range_anchor(path)
            self._apply_multi_selection((path,))
            self.selectionChanged.emit(self._multi_paths)
        self.contextRequested.emit(path, position)

    def _set_range_anchor(self, path):
        self._range_anchor = path
        self._range_order = tuple(self.model.rows)

    def _range_anchor_row(self, target):
        rows = self.model.rows
        if self._range_anchor in rows:
            return rows[self._range_anchor]
        order = self._range_order
        if self._range_anchor in order:
            position = order.index(self._range_anchor)
            target_path = self.model.items[target]["path"]
            if target_path in order:
                endpoint = order.index(target_path)
                step = 1 if endpoint >= position else -1
                for index in range(position, endpoint + step, step):
                    if order[index] in rows:
                        return rows[order[index]]
        return rows.get(self._primary_path, target)

    def _select_dragged_cards(self, start, end, modifiers):
        if not modifiers & Qt.KeyboardModifier.ShiftModifier:
            self._set_range_anchor(self.model.items[start.row()]["path"])
            if not modifiers & Qt.KeyboardModifier.ControlModifier:
                self._primary_path = None if self._selection_blocked(self._range_anchor) else self._range_anchor
        self._select_card(end, modifiers | Qt.KeyboardModifier.ShiftModifier)

    def _select_card(self, index, modifiers):
        path = self.model.items[index.row()]["path"]
        shift = modifiers & Qt.KeyboardModifier.ShiftModifier
        # Qt maps Command to Control on macOS.
        toggle = modifiers & Qt.KeyboardModifier.ControlModifier
        if self._selection_blocked(path) and toggle and not shift:
            return
        self._remember_navigation(path)
        selected = set(self._multi_paths)
        if shift:
            anchor = self._range_anchor_row(index.row())
            first, last = sorted((anchor, index.row()))
            span = {item["path"] for item in self.model.items[first:last + 1]}
            selected = selected | span if toggle else span
        elif toggle:
            selected.symmetric_difference_update((path,))
            if path in selected:
                self._set_range_anchor(path)
        else:
            selected = {path}
            self._primary_path = path
            self._set_range_anchor(path)
        prev = self._multi_paths
        self._apply_multi_selection(selected)
        if self._multi_paths != prev:
            self.selectionChanged.emit(self._multi_paths)
        if not (shift or toggle):
            self.pathSelected.emit(path)
        if shift or path in self._multi_paths:
            self.center_edge_selection(path)

    def _apply_multi_selection(self, paths):
        self._multi_paths = tuple(sorted((path for path in paths if path in self.model.rows and
                                         not self._selection_blocked(path)),
                                         key=self.model.rows.__getitem__))
        if self._primary_path not in self._multi_paths and not self._selection_blocked(self._primary_path):
            self._primary_path = next(iter(self._multi_paths), None)
        if self._range_anchor is None and self._primary_path is not None:
            self._set_range_anchor(self._primary_path)
        selection = self.view.selectionModel()
        flags = QItemSelectionModel.SelectionFlag
        items = QItemSelection()
        for path in self._multi_paths:
            index = self.model.index(self.model.rows[path])
            items.select(index, index)
        selection.select(items, flags.ClearAndSelect)
        selection.setCurrentIndex(self.model.index(self.model.rows.get(self._primary_path, -1)), flags.NoUpdate)

    def _selection_blocked(self, path):
        return bool(self._raw_by_path.get(path, {}).get("selection_blocked"))

    def clear_multi_selection(self):
        if self.multi_select:
            self._primary_path = None
            self._set_range_anchor(None)
            self._apply_multi_selection(())

    def selected_paths(self):
        if self.multi_select:
            return self._multi_paths
        return tuple(self.model.items[index.row()]["path"] for index in self.view.selectedIndexes())

    def select_all_visible(self):
        if not self.multi_select:
            return
        bar = self.view.horizontalScrollBar()
        position = bar.value()
        self._animation.stop()
        self._apply_multi_selection(item["path"] for item in self.model.items)
        self.allSelected.emit(self._multi_paths)
        bar.setValue(position)

    def set_items(self, items, current_path=None, *, preserve_scroll=False, preserve_selection=False, selection_keys=None):
        self._raw_items = [{**item, "annotation_key": item.get("annotation_key") or
                           asset_path_key(item.get("annotation_source") or item["path"])}
                           for item in items]
        self._raw_by_path = {item["path"]: item for item in self._raw_items}
        video_paths = {item.get("video_clip_source", item["path"]) for item in self._raw_items
                       if item.get("kind") in ("video", "video_clip") and item.get("thumbnail") is None}
        self._video_sources = {path: self._video_sources[path] if path in self._video_sources else Path(path).is_file()
                               for path in video_paths}
        self._current_path = current_path
        if self.multi_select and selection_keys is not None:
            source = next((item.get("video_clip_source") for item in self._raw_items if item.get("video_clip_source")), None)
            if source is not None and source != self._video_range_source:
                self._video_range_source = source
                self._range_anchor = self._navigation_path = None
                self._range_order = self._navigation_order = ()
            selected = tuple(selection_keys)
            if current_path is not None and current_path != self._primary_path:
                self._primary_path = current_path
            self._multi_paths = selected
        self._render_items(preserve_scroll=preserve_scroll, preserve_selection=preserve_selection)

    def _decorated_items(self):
        query, flag, match, stars, color = self._filters.get(self._workspace, self._UNFILTERED)
        query = query.strip().casefold()
        explicit = self._workspace == "live_video" and query.startswith(("#", "＃")) and (
            len(query) == 1 or query[1:].isdecimal())
        digits = query[1:] if explicit else query
        numeric = self._workspace == "live_video" and digits.isdecimal()
        try:
            number = int(digits) if numeric else None
        except ValueError:
            number = None
        by_number = explicit or (numeric and number is not None and any(
            number in item.get("candidate_labels", {}) for item in self._raw_items))
        items = []
        for item in self._raw_items:
            record = self._annotations.get(item["annotation_key"], {})
            label = record.get("label", "")
            actual_flag, actual_stars = record.get("flag", "none"), record.get("rating", 0)
            actual_color = record.get("color", "none")
            title = label or "未命名"
            source = item.get("video_clip_source", item["path"])
            original = self.default_name(item)
            caption = item.get("title") or Path(item["path"]).name
            detail = item.get("detail", "")
            searchable = (label, original, Path(source).name, record.get("name", ""), record.get("note", ""),
                          detail, str(item.get("tooltip", "")))
            if (flag and actual_flag != flag or color and actual_color != color or match == "min" and actual_stars < stars or
                match == "exact" and actual_stars != stars or match == "max" and actual_stars > stars):
                continue
            hit = item.get("candidate_labels", {}).get(number) if by_number else None
            if by_number and not hit:
                continue
            if numeric and not by_number and not any(query == value.casefold() for value in (
                    label, record.get("name", ""), record.get("note", ""), Path(source).stem)):
                continue
            if query and not (by_number or numeric) and not any(query in value.casefold() for value in searchable):
                continue
            tool = item.get("tooltip", item["path"])
            metadata = [title, f"命中流星 {hit}" if hit else original]
            if detail:
                metadata.append(detail)
            metadata.append(f"{FLAG_LABELS[actual_flag]} · {actual_stars} 星 · {COLOR_LABELS[actual_color]}")
            lines = [*metadata, str(tool)]
            if source not in str(tool):
                lines.append(source)
            tool = "<p>" + "<br>".join(escape(line).replace("\n", "<br>") for line in lines) + "</p>"
            items.append({**item, "display_name": title, "list_label": hit or caption,
                          "matched_candidate_number": number if hit else None,
                          "tooltip": tool, "accessible_title": " · ".join(metadata),
                          "annotation_label": label, "annotation_flag": actual_flag,
                          "annotation_color": actual_color, "annotation_rating": actual_stars})
        return items

    def _render_items(self, *, preserve_scroll, preserve_selection=True):
        items = self._decorated_items()
        preserve_selection = preserve_selection and self._workspace == "screening"
        selected = self.selected_paths() if preserve_selection else ()
        self._setting_items = True
        try:
            bar = self.view.horizontalScrollBar()
            position = bar.value()
            if preserve_scroll:
                self._animation.stop()
            self.model.set_items(items)
            videos = sum(item.get("kind") == "video" for item in items)
            clips = sum(item.get("kind") == "video_clip" for item in items)
            photos = len(items) - videos - clips
            counts = ([f"{photos} 张照片"] if photos else []) + ([f"{videos} 个视频"] if videos else []) + ([f"{clips} 个流星片段"] if clips else [])
            total = len(self._raw_items)
            self.count.setText(f"显示 {len(items)} / {total}" if len(items) < total else
                               " · ".join(counts) if counts else "没有素材")
            self.countChanged.emit(self.count.text())
            index = self.model.index(self.model.rows.get(self._current_path, -1))
            if self.multi_select:
                self._apply_multi_selection(self._multi_paths)
                if index.isValid() and self._navigation_path is None:
                    self._remember_navigation(self._current_path)
            elif preserve_selection:
                selection = self.view.selectionModel()
                selection.setCurrentIndex(index, QItemSelectionModel.SelectionFlag.NoUpdate)
                for path in selected:
                    row = self.model.rows.get(path)
                    if row is not None:
                        selection.select(self.model.index(row), QItemSelectionModel.SelectionFlag.Select)
            else:
                self.view.setCurrentIndex(index)
            if preserve_scroll:
                bar.setValue(position)
            elif index.isValid():
                before = bar.value()
                self._animation.stop()
                self.view.scrollTo(index, QAbstractItemView.ScrollHint.EnsureVisible)
                target = bar.value()
                if self.isVisible() and abs(target - before) > 1:
                    bar.setValue(before)
                    self._animation.setStartValue(before)
                    self._animation.setEndValue(target)
                    self._animation.start()
        finally:
            self._setting_items = False

    def thumbnail(self, item):
        if item.get("kind") == "video" and item.get("thumbnail") is not None:
            return item.get("thumbnail")
        if item.get("kind") in ("video", "video_clip"):
            source = item.get("video_clip_source", item["path"])
            if not self._video_sources.get(source):
                return None
            key = (item["path"], source, item.get("video_clip_frame", 0),
                   item.get("video_clip_crop"), item["kind"])
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            if key not in self._pending and len(self._pending) < self._pool.maxThreadCount():
                self._pending.add(key)
                self._pool.start(ThumbnailTask(key, self._signals, None, item=item))
            return None
        proxy_cache = item.get("screening_proxy_cache")
        cached_only = item.get("cached_thumbnail_only", False)
        fallback_on_miss = item.get("thumbnail_fallback_on_miss", False)
        # Panorama toggles source and base on each anchor click. When we
        # can build a thumbnail immediately, keep it across those switches.
        generation = item.get("thumbnail_generation", 0) if cached_only and not fallback_on_miss else 0
        key = (item["path"], item.get("proxy"), proxy_cache.cache_id if proxy_cache is not None else None,
               cached_only, generation, fallback_on_miss)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        if key not in self._pending and len(self._pending) < self._pool.maxThreadCount():
            self._pending.add(key)
            self._pool.start(ThumbnailTask(key, self._signals, proxy_cache, cached_only, fallback_on_miss))
        return None

    def _thumbnail_ready(self, key, image):
        self._pending.discard(key)
        self._cache[key] = image
        while len(self._cache) > 200:
            self._cache.popitem(last=False)
        self.view.viewport().update()
