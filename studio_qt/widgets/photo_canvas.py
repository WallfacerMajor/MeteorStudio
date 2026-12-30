"""Original-pixel photo viewport shared by screening and compositing."""
from __future__ import annotations

import sys

from math import hypot

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QScrollBar, QWidget


def photo_image(array):
    if array is None or isinstance(array, QImage):
        return array
    pixels = np.asarray(array)
    if pixels.dtype == np.uint16:
        pixels = (pixels >> 8).astype(np.uint8)
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    formats = {1: QImage.Format.Format_Grayscale8, 3: QImage.Format.Format_RGB888,
               4: QImage.Format.Format_RGBA8888}
    channels = pixels.shape[2] if pixels.ndim == 3 else 1
    return QImage(pixels.data, pixels.shape[1], pixels.shape[0],
                  pixels.strides[0], formats[channels]).copy()


def _qt_point(value):
    return QPointF(value) if isinstance(value, QPointF) else QPointF(*value)


def _candidate(value):
    state = "pending"
    if isinstance(value, dict):
        state = value.get("state", state)
        value = value.get("points", (value.get("start"), value.get("end")))
    if value is None:
        return None
    if len(value) == 4:
        value = (value[:2], value[2:])
    if len(value) == 2 and value[0] is not None and value[1] is not None:
        return _qt_point(value[0]), _qt_point(value[1]), state
    return None


class PhotoCanvas(QWidget):
    zoomChanged = Signal(float)
    canvasClicked = Signal(QPointF)
    imagePressed = Signal(QPointF, object, object)
    imageDragged = Signal(QPointF, object, object)
    imageReleased = Signal(QPointF, object, object)
    candidateAccepted = Signal(int)
    gradientMoved = Signal(object)
    ellipseDrawn = Signal(object)
    gestureCancelled = Signal()
    _BAR = 12

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("photoCanvas")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self._image = self._compare = None
        self._frame_identity = self.presented_frame = None
        self._mipmap = self._compare_mipmap = None
        self._native_detail = None
        self._native_size = None
        self._zoom = 1.
        self._center = QPointF(.5, .5)
        self._fit = True
        self._space = self._alt = self._hide = self._compare_selected = self._flash_comparison = False
        self._split = self._split_drag = False
        self._split_fraction = .5
        self._hover_boxes = ()
        self._anchor_points = ()
        self._guides = (None, ())
        self._gradient_handles = self._gradient_drag = None
        self._ellipse_guides = ()
        self._draw_ellipse = False
        self._ellipse_drag = None
        self._pan = None
        self._gesture = None
        self._hand = False
        self._overlay = []
        self._candidates = []
        self._direct_candidate_lines = False
        self._candidate_active = self._hover_candidate = None
        self._offer_candidates = False
        self._frame = {}
        self._annotations = []
        self._ink = []
        self._selection = None
        self._cursor_position = None
        self._fixed_cursor = None
        self._brush = self._eraser = 0
        self._tool = ""
        self._empty = None
        self.horizontal_bar = QScrollBar(Qt.Orientation.Horizontal, self)
        self.vertical_bar = QScrollBar(Qt.Orientation.Vertical, self)
        self.horizontal_bar.valueChanged.connect(lambda value: self._scroll_to(value, True))
        self.vertical_bar.valueChanged.connect(lambda value: self._scroll_to(value, False))

    @property
    def zoom(self):
        return self._zoom

    @property
    def image_size(self):
        if self._native_size:
            return self._native_size
        return (self._image.width(), self._image.height()) if self._image else (0, 0)

    def image_for_thumbnail(self):
        return self._image

    def viewport_rect(self):
        return QRectF(0, 0, max(1, self.width() - self._BAR), max(1, self.height() - self._BAR))

    def set_image(self, image, preserve_view=False, *, original=None, native_size=None, native_detail=None,
                  frame_identity=None):
        self._frame_identity = frame_identity
        previous = self.image_size
        replacement = photo_image(image)
        if replacement is None or self._image is None or replacement.cacheKey() != self._image.cacheKey():
            self._mipmap = None
        self._image = replacement
        self._native_detail = native_detail
        self.set_compare_image(original)
        self._native_size = native_size
        if self._empty:
            self._empty.setVisible(self._image is None)
        if not preserve_view:
            self.fit()
        elif self._fit and previous != self.image_size:
            self.fit()
        else:
            self._geometry_updated()

    @property
    def native_detail_rect(self):
        return self._native_detail[0] if self._native_detail else None

    def set_native_detail(self, roi, image):
        """Overlay a native-pixel crop without replacing the canvas image or view."""
        self._native_detail = (roi, image)
        self.update()

    def set_compare_image(self, image):
        replacement = photo_image(image)
        if replacement is None or self._compare is None or replacement.cacheKey() != self._compare.cacheKey():
            self._compare_mipmap = None
        self._compare = QImage(replacement) if replacement is not None else None
        if self._comparison or self._split:
            self.update()

    def set_split_view(self, enabled):
        if self._split != enabled:
            self._split = enabled
            self._split_drag = False
            self._update_cursor()
            self.update()

    def set_hover_boxes(self, boxes):
        before = self._hover_boxes
        self._hover_boxes = tuple(tuple(box) for box in boxes)
        if before != self._hover_boxes:
            for box in (*before, *self._hover_boxes):
                self.update_image_box(box, padding=8)

    def set_anchor_points(self, points):
        previous = self._anchor_points
        self._anchor_points = tuple(points)
        for point, _ in (*previous, *self._anchor_points):
            self._redraw_points((point,), 34)

    def set_gradient_guides(self, line=None, boxes=()):
        guides = (line, tuple(boxes))
        if guides != self._guides:
            self._guides = guides
            self.update()

    def set_gradient_handles(self, endpoints=None):
        """Set editable start/end stops as fractions of the full photo."""
        handles = None if endpoints is None else tuple(_qt_point(p) for p in endpoints)
        if handles != self._gradient_handles:
            self._gradient_drag = None
            self._gradient_handles = handles
            self._update_cursor()
            self.update()

    def _gradient_position(self, point):
        width, height = self.image_size
        return self.widget_point((point.x() * width, point.y() * height))

    def set_ellipse_guides(self, ellipses=(), *, drawing=False):
        if self._ellipse_guides == ellipses and self._draw_ellipse == drawing:
            return
        self._ellipse_guides = ellipses
        self._draw_ellipse = drawing
        self._ellipse_drag = None
        self._update_cursor()
        self.update()

    def _ellipse_point(self, position):
        rect = self.display_rect()
        return QPointF(min(1., max(0., (position.x() - rect.x()) / rect.width())),
                       min(1., max(0., (position.y() - rect.y()) / rect.height())))

    def _dragged_ellipse(self):
        start, end = self._ellipse_drag
        center = (start + end) * .5
        return center.x(), center.y(), abs(end.x() - start.x()) / 2, abs(end.y() - start.y()) / 2

    def _gradient_handle_at(self, position):
        if (self._gradient_handles is None or self._image is None or self._comparison
                or self._hide or not self.viewport_rect().contains(position)):
            return None
        offsets = [self._gradient_position(point) - position for point in self._gradient_handles]
        distances = [hypot(offset.x(), offset.y()) for offset in offsets]
        index = min(range(2), key=distances.__getitem__)
        return index if distances[index] <= 12 else None

    def _move_gradient(self, position):
        index, offset, endpoints = self._gradient_drag
        width, height = self.image_size
        pixel = self.image_point(position - offset)
        target = QPointF(max(0., min(1., pixel.x() / width)), max(0., min(1., pixel.y() / height)))
        delta = target - endpoints[1 - index]
        if hypot(delta.x(), delta.y()) >= .01:
            endpoints[index] = target
            self.update()

    def _split_rect(self):
        return self.viewport_rect().intersected(self.display_rect())

    def _split_x(self, rect):
        return rect.left() + self._split_fraction * rect.width()

    def _at_split_handle(self, position):
        if self._split and self._compare is not None and not self._comparison:
            rect = self._split_rect()
            return (rect.top() <= position.y() <= rect.bottom()
                    and abs(position.x() - self._split_x(rect)) <= 10)
        return False

    def _move_split(self, position):
        rect = self._split_rect()
        if rect.width() > 0:
            margin = min(.15, 7 / rect.width())
            fraction = (position.x() - rect.left()) / rect.width()
            self._split_fraction = min(1 - margin, max(margin, fraction))
            self.update()

    @property
    def _comparison(self):
        return self._compare_selected or self._flash_comparison

    def set_empty_widget(self, widget):
        widget.setParent(self)
        self._empty = widget
        widget.setVisible(self._image is None)
        self._place_children()

    def patch_image(self, box, patch, *, native_box=None):
        """Keep the backing image and copy only changed original-pixel rectangles."""
        if self._image is None:
            return
        x0, y0, x1, y1 = box
        painter = QPainter(self._image)
        painter.drawImage(QPointF(x0, y0), photo_image(patch))
        painter.end()
        if self._mipmap is not None:
            sx = self._mipmap.width() / self._image.width()
            sy = self._mipmap.height() / self._image.height()
            dirty = QRectF(x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy)
            self._draw_mipmap(self._image, self._mipmap, dirty.adjusted(-1, -1, 1, 1).toAlignedRect())
        self.update_image_box(box if native_box is None else native_box)

    @staticmethod
    def _draw_mipmap(image, mipmap, clip=None):
        painter = QPainter(mipmap)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if clip is not None:
            painter.setClipRect(clip)
        # Keep the same edge alignment and filter phase for initial and ROI updates.
        painter.drawImage(QRectF(mipmap.rect()), image)
        painter.end()

    def _image_for_scale(self, comparison=False):
        image = self._compare if comparison else self._image
        if (image is None or max(image.width(), image.height()) <= 2560 or
                self._zoom * self.devicePixelRatioF() >= .5):
            return image
        mipmap = self._compare_mipmap if comparison else self._mipmap
        if mipmap is None:
            scale = 2048 / max(image.width(), image.height())
            mipmap = QImage(max(1, round(image.width() * scale)), max(1, round(image.height() * scale)),
                            QImage.Format.Format_ARGB32_Premultiplied if image.hasAlphaChannel()
                            else QImage.Format.Format_RGB32)
            self._draw_mipmap(image, mipmap)
            if comparison:
                self._compare_mipmap = mipmap
            else:
                self._mipmap = mipmap
        return mipmap

    def update_image_box(self, box, padding=4):
        x0, y0, x1, y1 = box
        rect = QRectF(self.widget_point((x0, y0)), self.widget_point((x1, y1))).normalized()
        self.update(rect.adjusted(-padding, -padding, padding, padding).toAlignedRect())

    def display_rect(self):
        width, height = self.image_size
        middle = self.viewport_rect().center()
        return QRectF(middle.x() - self._center.x() * width * self._zoom,
                      middle.y() - self._center.y() * height * self._zoom,
                      width * self._zoom, height * self._zoom)

    def image_point(self, widget_point):
        return (_qt_point(widget_point) - self.display_rect().topLeft()) / self._zoom

    def widget_point(self, image_point):
        return self.display_rect().topLeft() + _qt_point(image_point) * self._zoom

    def center_on(self, point, *, zoom=None):
        width, height = self.image_size
        if not width or not height:
            return
        self._center = QPointF(point[0] / width, point[1] / height)
        if zoom:
            self._zoom = zoom
        self._fit = False
        self._geometry_updated()

    def fit(self):
        self._fit = True
        self._center = QPointF(.5, .5)
        width, height = self.image_size
        if width and height:
            view = self.viewport_rect()
            self._zoom = min(max(1, view.width() - 16) / width,
                             max(1, view.height() - 16) / height, 2.)
        else:
            self._zoom = 1.
        self._geometry_updated()

    def actual_size(self):
        self.set_zoom(1. / self.devicePixelRatioF())

    def set_zoom(self, value, anchor=None):
        width, height = self.image_size
        if not width or not height:
            return
        origin = self.viewport_rect().center()
        anchor = origin if anchor is None else anchor
        pixel = self.image_point(anchor)
        self._fit = False
        minimum = min(.02, max(self._zoom * .95, .0001))
        self._zoom = max(minimum, min(16., value))
        offset = (origin - anchor) / self._zoom
        self._center = QPointF((pixel.x() + offset.x()) / width,
                               (pixel.y() + offset.y()) / height)
        self._geometry_updated()

    def _geometry_updated(self):
        width, height = self.image_size
        view = self.viewport_rect()
        for bar, size, viewport_size, center in (
                (self.horizontal_bar, width, view.width(), self._center.x()),
                (self.vertical_bar, height, view.height(), self._center.y())):
            if size:
                extent = round(size * self._zoom)
                page = round(viewport_size)
                maximum = max(0, extent - page)
                bar.blockSignals(True)
                bar.setRange(0, maximum)
                bar.setPageStep(page)
                bar.setValue(round(center * extent - viewport_size / 2))
                bar.blockSignals(False)
                bar.setVisible(maximum > 0)
            else:
                bar.setRange(0, 0)
                bar.hide()
        self.zoomChanged.emit(self._zoom * self.devicePixelRatioF())
        self.update()

    def _scroll_to(self, value, horizontal):
        width, height = self.image_size
        if not width or not height:
            return
        self._fit = False
        view = self.viewport_rect()
        if horizontal:
            self._center.setX((value + view.width() / 2) / (width * self._zoom))
        else:
            self._center.setY((value + view.height() / 2) / (height * self._zoom))
        self.update()

    def _place_children(self):
        width, height = self.width(), self.height()
        self.horizontal_bar.setGeometry(0, height - self._BAR, width - self._BAR, self._BAR)
        self.vertical_bar.setGeometry(width - self._BAR, 0, self._BAR, height - self._BAR)
        if self._empty:
            self._empty.setGeometry(self.viewport_rect().toAlignedRect())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_children()
        if self._fit:
            self.fit()
        else:
            self._geometry_updated()

    def set_candidates(self, lines, active=None, *, offer=False, direct=False):
        candidates = [(i, line) for i, value in enumerate(lines)
                      if (line := _candidate(value)) is not None]
        if (candidates == self._candidates and active == self._candidate_active and
                offer == self._offer_candidates and direct == self._direct_candidate_lines):
            return
        self._candidates = candidates
        self._candidate_active = active
        self._offer_candidates = offer
        self._direct_candidate_lines = direct
        self._hover_candidate = None
        self.update()

    def set_mask_tiles(self, tiles, dirty=None):
        self._overlay = list(tiles)
        if dirty is None:
            self.update()
        else:
            self.update_image_box(dirty)

    def set_annotations(self, annotations):
        if self._annotations == annotations:
            return
        def indexed(items):
            return {(item["source"], tuple(item["boxes"]), tuple(item["original_boxes"]),
                     item["transformed"], item["original_state"]): item for item in items}

        before, after = indexed(self._annotations), indexed(annotations)
        self._annotations = annotations
        for key in before.keys() ^ after.keys():
            item = after.get(key) or before[key]
            for x0, y0, x1, y1 in (*item["boxes"], *item["original_boxes"]):
                rect = QRectF(self.widget_point((x0, y0)), self.widget_point((x1, y1)))
                title = self.fontMetrics().horizontalAdvance(item["source"] + " · 原始素材")
                rect.setWidth(max(rect.width(), title))
                self.update(rect.adjusted(-3, -self.fontMetrics().height() - 6, 3, 3).toAlignedRect())

    def set_transform_frame(self, points):
        previous = self._frame
        if previous == points:
            return
        self._frame = points
        for frame in (previous, points):
            if frame:
                self._redraw_points(frame.values(), 14)

    def set_ink(self, points, width=1, erase=False):
        previous = self._ink
        self._ink = list(points)
        if previous:
            self._redraw_points(previous, max(4, width * self._zoom))
        if points:
            self._redraw_points(points, max(4, width * self._zoom))
        self._ink_width = width
        self._ink_erase = erase

    def set_selection_rect(self, rect):
        previous = self._selection
        self._selection = rect
        for area in (previous, rect):
            if area is not None:
                self._redraw_points((area.topLeft(), area.bottomRight()), 4)

    def _redraw_points(self, points, padding):
        polygon = QPolygonF([self.widget_point(point) for point in points])
        self.update(polygon.boundingRect().adjusted(-padding, -padding, padding, padding).toAlignedRect())

    def set_tool(self, tool, brush=0, eraser=0):
        self._clear_cursor_area()
        self._tool, self._brush, self._eraser = tool, brush, eraser
        self._hand = tool == "hand"
        self._update_cursor()
        self._clear_cursor_area()

    def set_fixed_cursor(self, point=None):
        self._clear_cursor_area()
        self._fixed_cursor = point
        self._clear_cursor_area()

    def set_alternate(self, active):
        if self._alt != active:
            self._clear_cursor_area()
            self._alt = active
            self._clear_cursor_area()

    def set_overlay_hidden(self, hidden):
        if self._hide != hidden:
            self._hide = hidden
            self.update()

    def set_comparison(self, showing):
        if self._compare_selected != showing:
            self._compare_selected = showing
            self.update()

    def _diameter(self):
        erase = self._tool == "erase"
        if self._fixed_cursor is None and self._alt:
            erase = not erase
        return (self._eraser if erase else self._brush) * self._zoom

    def _clear_cursor_area(self):
        pos = self._fixed_cursor if self._fixed_cursor is not None else self._cursor_position
        if pos is not None and self._tool in ("paint", "erase"):
            radius = max(1, self._diameter() / 2) + 4
            self.update(QRectF(pos.x() - radius, pos.y() - radius, radius * 2,
                               radius * 2).toAlignedRect())

    def _update_cursor(self):
        split = self._split_drag or (self._cursor_position is not None and self._at_split_handle(self._cursor_position))
        shape = (Qt.CursorShape.SplitHCursor if split and not self._space else
                 Qt.CursorShape.ClosedHandCursor if self._pan is not None or self._gradient_drag else
                 Qt.CursorShape.OpenHandCursor if self._hand or self._space else
                 Qt.CursorShape.OpenHandCursor if self._cursor_position is not None and
                 self._gradient_handle_at(self._cursor_position) is not None else
                 Qt.CursorShape.BlankCursor if self._tool in ("paint", "erase") else
                 Qt.CursorShape.CrossCursor if self._tool == "remove" or self._draw_ellipse else
                 Qt.CursorShape.ArrowCursor)
        self.setCursor(shape)

    def _candidate_chip(self, start, end):
        a, b = self.widget_point(start), self.widget_point(end)
        vector = b - a
        length = max(1., hypot(vector.x(), vector.y()))
        return (a + b) * .5 + QPointF(-vector.y(), vector.x()) / length * 14

    def _update_candidate_hover(self, position):
        if not self._offer_candidates or self._hide or self._comparison or self._gesture is not None:
            return
        nearest, distance = None, 22
        for index, (start, end, _state) in self._candidates:
            chip = self._candidate_chip(start, end)
            d = hypot(chip.x() - position.x(), chip.y() - position.y())
            a, b = self.widget_point(start), self.widget_point(end)
            v, q = b - a, position - a
            length2 = QPointF.dotProduct(v, v)
            if length2:
                fraction = max(0., min(1., QPointF.dotProduct(v, q) / length2))
                delta = q - v * fraction
                d = min(d, hypot(delta.x(), delta.y()))
            if d < distance:
                nearest, distance = index, d
        if nearest != self._hover_candidate:
            self._hover_candidate = nearest
            self.update()

    def wheelEvent(self, event):
        if self._image is None:
            event.ignore()
            return
        delta = event.angleDelta().y() or event.pixelDelta().y()
        self.set_zoom(self._zoom * (1.0018 ** delta), event.position())
        event.accept()

    def mousePressEvent(self, event):
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        position = event.position()
        if self._image is None:
            return
        button, mods = event.button(), event.modifiers()
        if button == Qt.MouseButton.LeftButton and not (self._space or self._hand or mods):
            index = self._gradient_handle_at(position)
            if index is not None:
                self._gradient_drag = (index, position - self._gradient_position(self._gradient_handles[index]),
                                       list(self._gradient_handles))
                self._update_cursor()
                event.accept()
                return
        if button == Qt.MouseButton.LeftButton and not self._space and self._at_split_handle(position):
            self._split_drag = True
            self._update_cursor()
            event.accept()
            return
        if button == Qt.MouseButton.MiddleButton or (
                button == Qt.MouseButton.LeftButton and (self._space or self._hand)):
            self._pan = (position, QPointF(self._center))
            self._update_cursor()
            return
        if (self._draw_ellipse and button == Qt.MouseButton.LeftButton and not mods and
                self.display_rect().contains(position) and self.viewport_rect().contains(position)):
            point = self._ellipse_point(position)
            self._ellipse_drag = (point, point)
            event.accept()
            return
        if button == Qt.MouseButton.LeftButton and self._hover_candidate is not None:
            for index, (start, end, _state) in self._candidates:
                if index == self._hover_candidate and (
                        self._candidate_chip(start, end) - position).manhattanLength() < 13:
                    self.candidateAccepted.emit(index)
                    return
        transform_margin = self._tool == "move" and self._frame and self.viewport_rect().contains(position)
        if (self.display_rect().contains(position) or transform_margin) and not self._comparison:
            self._gesture = (position, button)
            self.imagePressed.emit(self.image_point(position), button, mods)

    def mouseMoveEvent(self, event):
        position = event.position()
        self._clear_cursor_area()
        self._cursor_position = position
        self.set_alternate(bool(event.modifiers() & Qt.KeyboardModifier.AltModifier))
        self._clear_cursor_area()
        if self._gradient_drag:
            self._move_gradient(position)
        elif self._ellipse_drag:
            self._ellipse_drag = (self._ellipse_drag[0], self._ellipse_point(position))
            self.update()
        elif self._split_drag:
            self._move_split(position)
        elif self._pan is not None:
            initial, center = self._pan
            width, height = self.image_size
            delta = (position - initial) / self._zoom
            self._fit = False
            self._center = center - QPointF(delta.x() / width, delta.y() / height)
            self._geometry_updated()
        elif self._gesture is not None:
            self.imageDragged.emit(self.image_point(position), self._gesture[1], event.modifiers())
        else:
            self._update_candidate_hover(position)
            if self._split or self._gradient_handles:
                self._update_cursor()

    def mouseDoubleClickEvent(self, event):
        if (self._draw_ellipse or self._split_drag or self._at_split_handle(event.position())
                or self._gradient_handle_at(event.position()) is not None):
            event.accept()
            return
        if (event.button() == Qt.MouseButton.LeftButton and not event.modifiers()
                and not self._space and self._tool in ("", "move", "hand", "browse") and self._image is not None
                and self.viewport_rect().contains(event.position())
                and self.display_rect().contains(event.position())):
            if self._fit:
                point = self.image_point(event.position())
                self.center_on((point.x(), point.y()), zoom=1. / self.devicePixelRatioF())
            else:
                self.fit()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def mouseReleaseEvent(self, event):
        if self._ellipse_drag and event.button() == Qt.MouseButton.LeftButton:
            self._ellipse_drag = (self._ellipse_drag[0], self._ellipse_point(event.position()))
            ellipse = self._dragged_ellipse()
            self._ellipse_drag = None
            rect = self.display_rect()
            if min(ellipse[2] * rect.width(), ellipse[3] * rect.height()) >= 3:
                self.ellipseDrawn.emit(ellipse)
            self.update()
            event.accept()
            return
        if self._gradient_drag and event.button() == Qt.MouseButton.LeftButton:
            index, _, endpoints = self._gradient_drag
            if self._gradient_handles[index] != endpoints[index]:
                self._move_gradient(event.position())
            self._gradient_drag = None
            if tuple(endpoints) != self._gradient_handles:
                self.gradientMoved.emit(tuple((p.x(), p.y()) for p in endpoints))
            self._update_cursor()
            self.update()
            event.accept()
            return
        if self._split_drag and event.button() == Qt.MouseButton.LeftButton:
            self._move_split(event.position())
            self._split_drag = False
            self._update_cursor()
            return
        if self._pan is not None:
            self._pan = None
            self._update_cursor()
        if self._gesture is not None and self._gesture[1] == event.button():
            position, _ = self._gesture
            self._gesture = None
            pixel = self.image_point(event.position())
            self.imageReleased.emit(pixel, event.button(), event.modifiers())
            if (event.button() == Qt.MouseButton.LeftButton and
                    (position - event.position()).manhattanLength() < 4):
                self.canvasClicked.emit(pixel)

    def cancel_gesture(self):
        self._gesture = self._pan = None
        if self._gradient_drag:
            self._gradient_drag = None
            self.update()
        if self._ellipse_drag:
            self._ellipse_drag = None
            self.update()
        self._split_drag = False
        self._space = False
        self.set_alternate(False)
        self.set_fixed_cursor()
        self._update_cursor()
        self.gestureCancelled.emit()

    def leaveEvent(self, event):
        self._clear_cursor_area()
        self._cursor_position = None
        if self._fixed_cursor is not None:
            self.cancel_gesture()
        self.set_alternate(False)
        if self._hover_candidate is not None:
            self._hover_candidate = None
            self.update()
        super().leaveEvent(event)

    def focusOutEvent(self, event):
        self.cancel_gesture()
        self.set_overlay_hidden(False)
        self._flash_comparison = False
        self.update()
        super().focusOutEvent(event)

    def handle_key(self, event, pressed):
        key = event.key()
        if event.isAutoRepeat():
            return key in (Qt.Key.Key_Space, Qt.Key.Key_H, Qt.Key.Key_Backslash)
        if key == Qt.Key.Key_Space:
            self._space = pressed
            self._update_cursor()
        elif key == Qt.Key.Key_H:
            self.set_overlay_hidden(pressed)
        elif key == Qt.Key.Key_Backslash:
            self._flash_comparison = pressed
            self.update()
        elif key == Qt.Key.Key_Alt:
            self.set_alternate(pressed)
            if not pressed and self._fixed_cursor is not None:
                self.cancel_gesture()
        elif key == Qt.Key.Key_Meta and sys.platform == "darwin" and not pressed and self._fixed_cursor is not None:
            self.cancel_gesture()
        elif key == Qt.Key.Key_Escape and pressed:
            self.cancel_gesture()
        else:
            return False
        return True

    def keyPressEvent(self, event):
        if not self.handle_key(event, True):
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if not self.handle_key(event, False):
            super().keyReleaseEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(event.rect(), QColor("#101318"))
        original = self._comparison
        image = self._image_for_scale(original and self._compare is not None)
        if image is None:
            self.presented_frame = None
            return
        painter.setClipRect(self.viewport_rect())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(self.display_rect(), image)
        self.presented_frame = self._frame_identity
        if not original and self._native_detail and self._zoom * self.devicePixelRatioF() >= 1 - 1e-6:
            (x, y, width, height), detail = self._native_detail
            position = self.widget_point((x, y))
            dpr = self.devicePixelRatioF()
            if abs(self._zoom * dpr - 1) < 1e-6:
                origin = self.display_rect().topLeft()
                position = QPointF((round(origin.x() * dpr) + x) / dpr, (round(origin.y() * dpr) + y) / dpr)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            painter.drawImage(QRectF(position.x(), position.y(), width * self._zoom, height * self._zoom), detail)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        split = self._split_rect() if self._split and self._compare is not None and not original else QRectF()
        if not split.isEmpty():
            divide = self._split_x(split)
            painter.save()
            painter.setClipRect(QRectF(split.left(), split.top(), divide - split.left(), split.height()),
                                Qt.ClipOperation.IntersectClip)
            painter.drawImage(self.display_rect(), self._image_for_scale(comparison=True))
            painter.restore()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not original and not self._hide:
            painter.save()
            if not split.isEmpty():
                painter.setClipRect(QRectF(divide, split.top(), split.right() - divide, split.height()),
                                    Qt.ClipOperation.IntersectClip)
            self._paint_overlays(painter, QRectF(event.rect()))
            painter.restore()
        if not split.isEmpty():
            self._paint_split(painter, split, divide)
        if self._gradient_handles is not None and not original and not self._hide:
            self._paint_gradient_handles(painter)
        if (self._ellipse_guides or self._ellipse_drag) and not self._hide:
            self._paint_ellipse_guides(painter)
        cursor = self._fixed_cursor if self._fixed_cursor is not None else self._cursor_position
        if cursor is not None and self._tool in ("paint", "erase") and not original and not self._split_drag:
            radius = max(.8, self._diameter() / 2)
            painter.setPen(QPen(QColor(0, 0, 0, 190), 3))
            painter.drawEllipse(cursor, radius, radius)
            erase = (self._tool == "erase") ^ (self._alt and self._fixed_cursor is None)
            pen = QPen(QColor("#ffffff"), 1, Qt.PenStyle.DashLine if erase else Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            painter.drawEllipse(cursor, radius, radius)

    def _paint_split(self, painter, rect, x):
        top, bottom = QPointF(x, rect.top()), QPointF(x, rect.bottom())
        painter.setPen(QPen(QColor(12, 17, 22, 210), 3))
        painter.drawLine(top, bottom)
        painter.setPen(QPen(QColor("#e1ecf6"), 1))
        painter.drawLine(top, bottom)
        middle = rect.center().y()
        painter.setBrush(QColor("#24303e"))
        painter.drawRoundedRect(QRectF(x - 11, middle - 10, 22, 20), 4, 4)
        for sign in (-1, 1):
            vertex = QPointF(x + 6 * sign, middle)
            for y in (-3, 3):
                painter.drawLine(QPointF(x + 3 * sign, middle + y), vertex)

    def _paint_gradient_handles(self, painter):
        endpoints = self._gradient_drag[2] if self._gradient_drag else self._gradient_handles
        start, end = map(self._gradient_position, endpoints)
        edge, ink = QColor(12, 18, 24, 220), QColor("#c0f5f6")
        painter.setPen(QPen(edge, 3))
        painter.drawLine(start, end)
        painter.setPen(QPen(ink, 1))
        painter.drawLine(start, end)
        for point, fill in ((start, ink), (end, edge)):
            painter.setPen(QPen(edge, 3))
            painter.setBrush(fill)
            painter.drawEllipse(point, 6, 6)
            painter.setPen(QPen(ink, 1))
            painter.drawEllipse(point, 6, 6)

    def _paint_ellipse_guides(self, painter):
        painter.save()
        painter.setClipRect(self.display_rect(), Qt.ClipOperation.IntersectClip)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        rect = self.display_rect()
        guides = self._ellipse_guides
        if self._ellipse_drag:
            guides = (*guides, self._dragged_ellipse())
        for cx, cy, rx, ry in guides:
            center = self._gradient_position(QPointF(cx, cy))
            radii = rx * rect.width(), ry * rect.height()
            painter.setPen(QPen(QColor(12, 18, 24, 220), 3))
            painter.drawEllipse(center, *radii)
            painter.setPen(QPen(QColor("#c0f5f6"), 1, Qt.PenStyle.DashLine))
            painter.drawEllipse(center, *radii)
        painter.restore()

    def _paint_overlays(self, painter, dirty):
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for (x0, y0, x1, y1), image in self._overlay:
            rect = QRectF(self.widget_point((x0, y0)), self.widget_point((x1, y1)))
            if dirty.intersects(rect):
                painter.drawImage(rect, image)
        for index, (start, end, state) in self._candidates:
            a, b = self.widget_point(start), self.widget_point(end)
            vector = b - a
            length = hypot(vector.x(), vector.y())
            if length < .1:
                continue
            selected = index in (self._candidate_active, self._hover_candidate)
            color = "#5aa9f0" if selected else {
                "focused_meteor": "#5aa9f0",
                "confirmed": "#4caf7d", "meteor": "#4caf7d", "keep": "#4caf7d",
                "rejected": "#d65c5c", "exclude": "#d65c5c", "not_meteor": "#d65c5c",
            }.get(state, "#dfb05c")
            painter.setPen(QPen(QColor(color), 1.5 if selected else 1))
            if self._direct_candidate_lines:
                painter.drawLine(a, b)
                continue
            offset = QPointF(-vector.y(), vector.x()) / length * 5
            painter.drawLine(a + offset, b + offset)
            painter.drawLine(a - offset, b - offset)
            if self._offer_candidates and index == self._hover_candidate:
                chip = self._candidate_chip(start, end)
                painter.setBrush(QColor("#212730"))
                painter.drawEllipse(chip, 9, 9)
                painter.drawLine(chip - QPointF(4, 0), chip + QPointF(4, 0))
                painter.drawLine(chip - QPointF(0, 4), chip + QPointF(0, 4))
                painter.setBrush(Qt.BrushStyle.NoBrush)
        for annotation in self._annotations:
            painter.setPen(QPen(QColor("#dfb05c"), 1, Qt.PenStyle.DashLine))
            for x0, y0, x1, y1 in annotation.get("original_boxes", ()):
                painter.drawRect(QRectF(self.widget_point((x0, y0)), self.widget_point((x1, y1))))
            color = "#dfb05c" if annotation["transformed"] or annotation["original_state"] else "#5aa9f0"
            painter.setPen(QPen(QColor(color), 1.3))
            for x0, y0, x1, y1 in annotation["boxes"]:
                rect = QRectF(self.widget_point((x0, y0)), self.widget_point((x1, y1)))
                painter.drawRect(rect)
                tag = " · 已变换" if annotation["transformed"] else " · 原始素材" if annotation["original_state"] else ""
                painter.drawText(rect.topLeft() + QPointF(0, -5), annotation["source"] + tag)
        if self._ink:
            color = QColor(255, 75, 85, 130) if not self._ink_erase else QColor(255, 255, 255, 110)
            painter.setPen(QPen(color, max(1, self._ink_width * self._zoom),
                                Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            points = [self.widget_point(point) for point in self._ink]
            if len(points) == 1:
                painter.drawPoint(points[0])
            else:
                painter.drawPolyline(QPolygonF(points))
        if self._selection is not None:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#5aa9f0"), 1, Qt.PenStyle.DashLine))
            painter.drawRect(QRectF(self.widget_point(self._selection.topLeft()),
                                    self.widget_point(self._selection.bottomRight())))
        line, boxes = self._guides
        if line is not None:
            painter.setPen(QPen(QColor(127, 224, 221, 205), 1.5, Qt.PenStyle.DashLine))
            painter.drawLine(self.widget_point(line[0]), self.widget_point(line[1]))
        painter.setPen(QPen(QColor(127, 224, 221, 190), 1.4))
        painter.setBrush(QColor(89, 179, 185, 28))
        for group, padding in ((boxes, 0), (self._hover_boxes, 4)):
            for x0, y0, x1, y1 in group:
                rect = QRectF(self.widget_point((x0, y0)), self.widget_point((x1, y1))).normalized()
                # Leave the surface of a thin trail visible inside the highlight.
                rect.adjust(-padding, -padding, padding, padding)
                if dirty.intersects(rect):
                    painter.drawRect(rect)
        for point, name in self._anchor_points:
            at = self.widget_point(point)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#171c23"), 4))
            painter.drawEllipse(at, 6, 6)
            painter.setPen(QPen(QColor("#86dfe3"), 1.5))
            painter.drawEllipse(at, 6, 6)
            painter.drawText(at + QPointF(9, -6), name)
        if self._frame:
            frame = {name: self.widget_point(point) for name, point in self._frame.items()}
            painter.setPen(QPen(QColor("#5aa9f0"), 1))
            painter.drawPolygon(QPolygonF([frame[key] for key in ("tl", "tr", "br", "bl")]))
            painter.drawLine(frame["top"], frame["rotate"])
            for handle, first, second in (("left", "tl", "bl"), ("right", "tr", "br"),
                                          ("top", "tl", "tr"), ("bottom", "bl", "br")):
                painter.drawLine((frame[first] + frame[second]) / 2, frame[handle])
            painter.setBrush(QColor("#101318"))
            for key in ("left", "right", "top", "bottom"):
                point = frame[key]
                painter.drawRect(QRectF(point - QPointF(3, 3), point + QPointF(3, 3)))
            painter.drawEllipse(frame["rotate"], 4, 4)
