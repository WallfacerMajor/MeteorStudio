"""Virtual filmstrip whose delegate requests only visible, uncached thumbnails."""
from __future__ import annotations

from collections import OrderedDict
from html import escape
from pathlib import Path

from PySide6.QtCore import (QAbstractListModel, QEasingCurve, QItemSelectionModel, QModelIndex, QObject, QPoint,
                            QPropertyAnimation, QPointF, QRectF, QThreadPool, QRunnable, QTimer,
                            QSize, QSizeF, QSignalBlocker, Qt, Signal)
from PySide6.QtGui import QColor, QImage, QImageReader, QPen
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListView, QMenu, QSizePolicy, QStyle, QStyledItemDelegate, QToolButton,
                               QVBoxLayout, QWidget, QWidgetAction)

from studio_qt.asset_annotations import FLAG_LABELS, asset_path_key
from studio_qt.theme import CANVAS, LINE, MUTED, STATE_COLORS, TEXT


def rgb_image(rgb) -> QImage:
    height, width = rgb.shape[:2]
    return QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()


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
        strip = self.parent()
        if strip._short:
            return QSize(120, 32)
        return QSize(90, 54) if strip._compact else QSize(112, 78)

    def paint(self, painter, option, index):
        item = index.data(Qt.ItemDataRole.UserRole)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        card = QRectF(option.rect.adjusted(3, 3, -3, -3))
        strip = self.parent()
        note = "" if strip._compact else item.get("annotation_note", "")
        if strip._short:
            photo = QRectF(card.left() + 3, card.top() + 2, 42, card.height() - 5)
            caption = card.adjusted(50, 0, -4, -2)
            alignment = Qt.AlignmentFlag.AlignVCenter
        else:
            photo = card.adjusted(3, 3, -3, -34 if note else -20)
            caption = card.adjusted(5, 0, -5, -18 if note else -4)
            alignment = Qt.AlignmentFlag.AlignBottom
        painter.save()
        painter.fillRect(card, QColor("#26394c" if selected else "#212730"))
        painter.fillRect(photo, QColor(CANVAS))
        image = self.parent().thumbnail(item)
        if image is not None and not image.isNull():
            size = image.size().scaled(photo.size().toSize(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRectF(QPointF(), QSizeF(size))
            target.moveCenter(photo.center())
            painter.drawImage(target, image)
        badge = item.get("badge")
        if badge:
            width = min(photo.width(), painter.fontMetrics().horizontalAdvance(str(badge)) + 10)
            box = QRectF(photo.right() - width, photo.top(), width, 17)
            painter.fillRect(box, QColor(16, 19, 24, 218))
            painter.setPen(QColor(TEXT))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, str(badge))
        annotation = item.get("annotation_badge")
        if annotation:
            width = min(photo.width(), painter.fontMetrics().horizontalAdvance(annotation) + 8)
            box = QRectF(photo.left(), photo.bottom() - 15, width, 15)
            painter.fillRect(box, QColor(16, 19, 24, 225))
            painter.setPen(QColor(STATE_COLORS["review"] if item.get("annotation_flag") == "flagged" else
                                  STATE_COLORS["reject"] if item.get("annotation_flag") == "rejected" else TEXT))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, annotation)
        painter.setPen(QColor(TEXT if selected else MUTED))
        name = item.get("display_name", item.get("title", Path(item["path"]).stem))
        mode = Qt.TextElideMode.ElideRight if item.get("annotation_name") else Qt.TextElideMode.ElideLeft
        text = painter.fontMetrics().elidedText(name, mode, int(caption.width()))
        painter.drawText(caption, alignment, text)
        if note:
            painter.setPen(QColor(MUTED))
            text = painter.fontMetrics().elidedText(note.splitlines()[0], Qt.TextElideMode.ElideRight,
                                                   int(card.width() - 10))
            painter.drawText(card.adjusted(5, 0, -5, -4), Qt.AlignmentFlag.AlignBottom, text)
        state = STATE_COLORS.get(item.get("state"), STATE_COLORS["neutral"])
        painter.fillRect(QRectF(card.left(), card.bottom() - 2, card.width(), 3), QColor(state))
        painter.setPen(QPen(QColor("#5aa9f0" if selected else LINE), 1))
        painter.drawRect(card.adjusted(0.5, 0.5, -0.5, -0.5))
        painter.restore()


class FilmstripView(QListView):
    contextRequested = Signal(str, QPoint)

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


class Filmstrip(QWidget):
    pathSelected = Signal(str)
    contextRequested = Signal(str, QPoint)
    countChanged = Signal(str)
    _UNFILTERED = ("", "", "", 0)

    def __init__(self, parent=None, *, docked=False):
        super().__init__(parent)
        self.setObjectName("filmstrip")
        self.setProperty("panel", True)
        self._compact = False
        self._short = False
        self.model = FilmstripModel(self)
        self.view = FilmstripView(self)
        self.view.setObjectName("filmstripView")
        self.view.contextRequested.connect(self.contextRequested)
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
        scrollbar.setEnabled(scrollbar.maximum() > scrollbar.minimum())
        self.view.setStyleSheet("QListView { border:0; background:#181c22; }")
        self.view.setFixedHeight(86)
        self.collapse = QToolButton(self)
        self.collapse.setText("收起胶片")
        self.collapse.clicked.connect(self.toggle)
        self.count = QLabel(self)
        self.count.setProperty("muted", True)
        self.count.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._workspace = ""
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
        self.set_items([])

    def _build_filters(self, bar):
        self.search = QLineEdit(self)
        self.search.setObjectName("filmstripSearch")
        self.search.setPlaceholderText("搜索名称或备注")
        self.search.setAccessibleName("搜索素材名称或备注")
        self.search.setClearButtonEnabled(True)
        self.search.setMaximumWidth(208)
        self.search.setStyleSheet("QLineEdit { min-height:16px; padding:0 5px; }")
        self.filter_button = QToolButton(self)
        self.filter_button.setObjectName("filmstripFilter")
        self.filter_button.setText("旗标和星级")
        self.filter_button.setToolTip("按旗标和星级筛选胶片带")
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
        for control in (self.flag_filter, self.rating_match, self.rating_filter):
            control.currentIndexChanged.connect(self._filters_changed)
        self._set_filter_controls(self._UNFILTERED)

    def set_workspace(self, key):
        if self._workspace != key:
            self._workspace = key
            self.view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection if key == "screening"
                                       else QAbstractItemView.SelectionMode.SingleSelection)
            self._set_filter_controls(self._filters.get(key, self._UNFILTERED))

    def reset_filters(self):
        self._filters.clear()
        self._set_filter_controls(self._UNFILTERED)

    def clear_filters(self):
        self._filters.pop(self._workspace, None)
        self._set_filter_controls(self._UNFILTERED)
        self._render_items(preserve_scroll=True)

    def _set_filter_controls(self, options):
        query, flag, match, rating = options
        with (QSignalBlocker(self.search), QSignalBlocker(self.flag_filter),
              QSignalBlocker(self.rating_match), QSignalBlocker(self.rating_filter)):
            self.search.setText(query)
            for control, value in ((self.flag_filter, flag), (self.rating_match, match), (self.rating_filter, rating)):
                control.setCurrentIndex(control.findData(value))
        self._show_filter_state(options)

    def _show_filter_state(self, options):
        query, flag, match, _ = options
        self.rating_filter.setEnabled(bool(match))
        self.clear_filter_button.setVisible(bool(query.strip() or flag or match))
        self.filter_button.setText("旗标和星级 · 已筛选" if flag or match else "旗标和星级")

    def _filters_changed(self, *_):
        options = (self.search.text(), self.flag_filter.currentData(), self.rating_match.currentData(),
                   self.rating_filter.currentData())
        self._filters[self._workspace] = options
        self._show_filter_state(options)
        self._render_items(preserve_scroll=True)

    @staticmethod
    def default_name(item):
        title = item.get("title")
        return Path(item["path"]).stem if not title or (item.get("kind") == "video" and title == "原视频") else title

    def raw_item(self, path):
        return self._raw_by_path.get(path, {"path": path})

    def annotation_key(self, path):
        return self.raw_item(path).get("annotation_key") or asset_path_key(path)

    def set_annotations(self, annotations, *, refresh=True):
        self._annotations = annotations
        if refresh:
            self._render_items(preserve_scroll=True)

    def toggle(self):
        collapsed = not self.view.isHidden()
        self.view.setVisible(not collapsed)
        self.collapse.setText("展开胶片" if collapsed else "收起胶片")

    def set_compact(self, enabled, *, short=False):
        if (enabled, short) != (self._compact, self._short):
            self._compact = enabled
            self._short = short
            self.view.setFixedHeight(41 if short else 64 if enabled else 86)
            self.view.doItemsLayout()

    def _changed(self, current, previous):
        if not self._setting_items and current.isValid():
            path = current.data(Qt.ItemDataRole.UserRole)["path"]
            self._suppress_click_path = path
            QTimer.singleShot(0, self._clear_suppressed_click)
            self.pathSelected.emit(path)

    def _clear_suppressed_click(self):
        self._suppress_click_path = None

    def _clicked(self, index):
        path = index.data(Qt.ItemDataRole.UserRole)["path"]
        if path != self._suppress_click_path:
            self.pathSelected.emit(path)
        self._suppress_click_path = None

    def move_selection(self, step):
        if not self.model.items:
            return
        current = self.view.currentIndex().row()
        row = min(len(self.model.items) - 1, max(0, current + step))
        if self._workspace == "screening":
            # Plain navigation replaces the selection before screening refreshes the active path.
            self.view.selectionModel().select(self.model.index(row), QItemSelectionModel.SelectionFlag.ClearAndSelect)
        self.pathSelected.emit(self.model.items[row]["path"])

    def selected_paths(self):
        return tuple(self.model.items[index.row()]["path"] for index in self.view.selectedIndexes())

    def set_items(self, items, current_path=None, *, preserve_scroll=False, preserve_selection=False):
        self._raw_items = [{**item, "annotation_key": item.get("annotation_key") or
                           asset_path_key(item.get("annotation_source") or item["path"])}
                           for item in items]
        self._raw_by_path = {item["path"]: item for item in self._raw_items}
        video_paths = {item.get("video_clip_source", item["path"]) for item in self._raw_items
                       if item.get("kind") in ("video", "video_clip") and item.get("thumbnail") is None}
        self._video_sources = {path: self._video_sources[path] if path in self._video_sources else Path(path).is_file()
                               for path in video_paths}
        self._current_path = current_path
        self._render_items(preserve_scroll=preserve_scroll, preserve_selection=preserve_selection)

    def _decorated_items(self):
        query, flag, match, stars = self._filters.get(self._workspace, self._UNFILTERED)
        query = query.strip().casefold()
        items = []
        for item in self._raw_items:
            record = self._annotations.get(item["annotation_key"], {})
            name, note = record.get("name", ""), record.get("note", "")
            actual_flag, actual_stars = record.get("flag", "none"), record.get("rating", 0)
            title = name or self.default_name(item)
            if (flag and actual_flag != flag or match == "min" and actual_stars < stars or
                match == "exact" and actual_stars != stars or match == "max" and actual_stars > stars or
                query and query not in title.casefold() and query not in note.casefold()):
                continue
            annotation_badge = " ".join(filter(None, (FLAG_LABELS[actual_flag] if actual_flag != "none" else "",
                                                       "★" * actual_stars)))
            tool = item.get("tooltip", item["path"])
            accessible = title
            if record:
                metadata = [title, f"{FLAG_LABELS[actual_flag]} · {actual_stars} 星"]
                if note:
                    metadata.append(note)
                accessible = " · ".join(metadata)
                source = item.get("video_clip_source", item["path"])
                lines = [*metadata, str(tool)]
                if source not in str(tool):
                    lines.append(source)
                tool = "<p>" + "<br>".join(escape(str(line)).replace("\n", "<br>") for line in lines) + "</p>"
            items.append({**item, "title": name or item.get("title", title), "display_name": title,
                          "list_label": name or item.get("title") or Path(item["path"]).name,
                          "tooltip": tool, "accessible_title": accessible,
                          "annotation_name": name, "annotation_note": note, "annotation_flag": actual_flag,
                          "annotation_badge": annotation_badge})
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
            if preserve_selection:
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
