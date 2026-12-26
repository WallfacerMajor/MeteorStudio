"""Virtual horizontal candidate filmstrip for the video review workspace.

The owner supplies sorted/filtered rows and cached ``PhotoImage`` objects.
This widget never opens a video or creates a widget for each candidate.
"""

from __future__ import annotations

import math
import time
import tkinter as tk
from tkinter import ttk
from typing import Callable, Sequence


class CandidateFilmstrip(ttk.Frame):
    CARD_WIDTH = 132
    CARD_STEP = 140
    CARD_HEIGHT = 108
    HEIGHT = 118
    OVERSCAN = 2

    def __init__(self, parent, on_select: Callable[[int], None],
                 on_visible: Callable[[], None],
                 on_activate: Callable[[int], None] | None = None):
        super().__init__(parent)
        self.on_select = on_select
        self.on_activate = on_activate
        self.on_visible = on_visible
        self._items: list[dict] = []
        self._positions: dict[int, int] = {}
        self._selected: int | None = None
        self._thumbnails: dict[int, tk.PhotoImage] = {}
        self._visible: tuple[int, ...] = ()
        self._pending = None
        self._last_click: tuple[float, int, int, int] | None = None
        self.canvas = tk.Canvas(self, height=self.HEIGHT, bg="#292b2d", bd=0,
                                highlightthickness=0, xscrollincrement=1,
                                takefocus=True)
        self.scrollbar = ttk.Scrollbar(self, orient="horizontal", command=self._scrollbar)
        self.canvas.configure(xscrollcommand=self.scrollbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=1, column=0, sticky="ew")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.canvas.bind("<Configure>", self._configure)
        self.canvas.bind("<Button-1>", self._click)
        self.canvas.bind("<Left>", lambda _event: self._key_move(-1))
        self.canvas.bind("<Right>", lambda _event: self._key_move(1))
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Shift-MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", lambda _event: self._linux_wheel(-1))
        self.canvas.bind("<Button-5>", lambda _event: self._linux_wheel(1))

    def set_items(self, items: Sequence[dict], selected_index: int | None = None) -> None:
        """Replace sorted visible rows; ``index`` is the original candidate index."""
        rows = list(items)
        positions = {int(row["index"]): pos for pos, row in enumerate(rows)}
        if len(positions) != len(rows):
            raise ValueError("candidate indices must be unique")
        same_order = ([row["index"] for row in rows] == [row["index"] for row in self._items]
                      and selected_index == self._selected)
        if not same_order:
            self._last_click = None
        self._items = rows
        self._positions = positions
        self._selected = selected_index if selected_index in positions else None
        self._thumbnails = {key: photo for key, photo in self._thumbnails.items()
                            if key in positions}
        self._visible = ()
        self._set_scrollregion()
        if self._selected is not None and not same_order:
            self.scroll_to(self._selected)
        elif self._selected is None and not same_order:
            self.canvas.xview_moveto(0)
            self._schedule_render()
        else:
            self._schedule_render()

    def _set_scrollregion(self) -> None:
        padding = max(0, (self.canvas.winfo_width() - self.CARD_WIDTH) / 2)
        self.canvas.configure(scrollregion=(-padding, 0,
                              len(self._items) * self.CARD_STEP + padding, self.HEIGHT))

    def get_selection(self) -> int | None:
        return self._selected

    def has_index(self, index: int) -> bool:
        return index in self._positions

    def visible_indices(self) -> list[int]:
        if not self._items:
            return []
        width = max(1, self.canvas.winfo_width())
        left = max(0, math.floor(self.canvas.canvasx(0) / self.CARD_STEP) - self.OVERSCAN)
        right = min(len(self._items),
                    math.ceil(self.canvas.canvasx(width) / self.CARD_STEP) + self.OVERSCAN)
        return [int(self._items[pos]["index"]) for pos in range(left, right)]

    def set_selection(self, index: int | None, notify: bool = False) -> None:
        if index is not None and index not in self._positions:
            return
        changed = index != self._selected
        self._selected = index
        if index is not None and (changed or notify):
            self._reveal_selection(index)
        else:
            self._schedule_render()
        if notify and changed and index is not None:
            self.on_select(index)

    def _reveal_selection(self, index: int) -> None:
        """Keep a browsing view still until the selected card reaches an edge."""
        position = self._positions.get(index)
        if position is None:
            return
        left = self.canvas.canvasx(0)
        width = max(1, self.canvas.winfo_width())
        card_left = position * self.CARD_STEP + 4
        card_right = card_left + self.CARD_WIDTH
        # Keep enough of the *next* card clickable before it is reached. The
        # inter-card gap is 8 px; 40 px of the next card plus that gap gives a
        # 48 px edge guard. Clamp only for unusually narrow viewports.
        margin = min(48, max(8, (width - self.CARD_WIDTH) / 4))
        if card_left < left + margin or card_right > left + width - margin:
            self.scroll_to(index)
        else:
            self._schedule_render()

    def scroll_to(self, index: int) -> None:
        position = self._positions.get(index)
        if position is None:
            return
        width = max(1, self.canvas.winfo_width())
        padding = max(0, (width - self.CARD_WIDTH) / 2)
        total = max(1, len(self._items) * self.CARD_STEP + 2 * padding)
        card_center = position * self.CARD_STEP + self.CARD_WIDTH / 2
        self.canvas.xview_moveto((card_center - width / 2 + padding) / total)
        self._schedule_render()

    def clear_thumbnails(self) -> None:
        """Call when the source video or detection result changes identity."""
        self._thumbnails.clear()
        self._schedule_render()

    def set_compact(self, compact: bool) -> None:
        """Keep cards readable while returning height to the preview on small windows."""
        height = 102 if compact else type(self).HEIGHT
        card_height = 96 if compact else type(self).CARD_HEIGHT
        if self.HEIGHT == height:
            return
        self.HEIGHT = height
        self.CARD_HEIGHT = card_height
        self.canvas.configure(height=height)
        self._set_scrollregion()
        self._schedule_render()

    def set_thumbnail(self, index: int, photo: tk.PhotoImage | None) -> None:
        if photo is None:
            if index in self._thumbnails:
                del self._thumbnails[index]
                self._schedule_render()
        elif index in self._positions and index in self.visible_indices():
            self._thumbnails[index] = photo
            self._schedule_render()

    def _configure(self, _event) -> None:
        self._set_scrollregion()
        if self._selected is not None:
            self._reveal_selection(self._selected)
        else:
            self._schedule_render()

    def _scrollbar(self, *args) -> None:
        self._last_click = None
        if len(args) >= 3 and args[0] == "scroll" and args[2] == "units":
            self.canvas.xview_scroll(int(args[1]) * 35, "units")
        else:
            self.canvas.xview(*args)
        self._schedule_render()

    def _wheel(self, event):
        self._last_click = None
        steps = int(-event.delta / 120) if event.delta else 0
        if steps == 0 and event.delta:
            steps = -1 if event.delta > 0 else 1
        stride = max(105, (math.ceil(max(0, (self.canvas.winfo_width() - self.CARD_WIDTH) / 2) / 35) + 1) * 35)
        self.canvas.xview_scroll(steps * stride, "units")
        self._schedule_render()
        return "break"

    def _linux_wheel(self, steps: int):
        self._last_click = None
        stride = max(105, (math.ceil(max(0, (self.canvas.winfo_width() - self.CARD_WIDTH) / 2) / 35) + 1) * 35)
        self.canvas.xview_scroll(steps * stride, "units")
        self._schedule_render()
        return "break"

    def _click(self, event):
        self.canvas.focus_set()
        now = time.monotonic()
        prior = self._last_click
        if prior and now - prior[0] < .55 and abs(event.x - prior[1]) <= 4 and abs(event.y - prior[2]) <= 4:
            return "break"  # The first click already selected and started this card.
        position = int(self.canvas.canvasx(event.x) // self.CARD_STEP)
        if 0 <= position < len(self._items):
            index = int(self._items[position]["index"])
            self._last_click = (now, event.x, event.y, index)
            if index == self._selected:
                self._schedule_render()
                self.on_select(index)
            else:
                self.set_selection(index, notify=True)
            if self.on_activate is not None:
                self.on_activate(index)
        return "break"

    def _key_move(self, step: int):
        if not self._items:
            return "break"
        position = self._positions.get(self._selected, -1 if step > 0 else len(self._items))
        position = min(len(self._items) - 1, max(0, position + step))
        self.set_selection(int(self._items[position]["index"]), notify=True)
        return "break"

    def _schedule_render(self) -> None:
        if self._pending is None:
            self._pending = self.after_idle(self._render)

    def _render(self) -> None:
        self._pending = None
        if not self.winfo_exists():
            return
        indices = tuple(self.visible_indices())
        self._thumbnails = {key: value for key, value in self._thumbnails.items()
                            if key in indices}
        self.canvas.delete("card")
        for index in indices:
            position = self._positions[index]
            row = self._items[position]
            x = position * self.CARD_STEP + 4
            chosen = index == self._selected
            self.canvas.create_rectangle(x, 4, x + self.CARD_WIDTH, self.CARD_HEIGHT,
                                         fill="#373a3d" if chosen else "#313437",
                                         outline="#e5a45c" if chosen else "#505357",
                                         width=2 if chosen else 1, tags="card")
            photo = self._thumbnails.get(index)
            image_y = 33 if self.HEIGHT < type(self).HEIGHT else 39
            text_y = 67 if self.HEIGHT < type(self).HEIGHT else 79
            detail_y = 83 if self.HEIGHT < type(self).HEIGHT else 96
            if photo is None:
                self.canvas.create_rectangle(x + 8, image_y - 30, x + 124, image_y + 30,
                                             fill="#202326", outline="", tags="card")
            else:
                self.canvas.create_image(x + 66, image_y, image=photo, tags="card")
            self.canvas.create_text(x + 8, text_y, anchor="w", text=str(row.get("time", "")),
                                    fill="#f0f0f0", font=("Segoe UI", 9), tags="card")
            self.canvas.create_text(x + 126, text_y, anchor="e", text=str(row.get("score", "")),
                                    fill="#f0b87b" if chosen else "#c4c7ca",
                                    font=("Segoe UI", 9), tags="card")
            self.canvas.create_text(x + 8, detail_y, anchor="w", text=str(row.get("status", "")),
                                    fill=("#e4a6a5" if row.get("status") == "已排除" else
                                          "#a8d8b2" if row.get("status") == "已确认" else "#cbd2d8"),
                                    font=("Segoe UI", 8), tags="card")
            self.canvas.create_text(x + 126, detail_y, anchor="e", text=str(row.get("metric", "")),
                                    fill="#b6b9bc", font=("Segoe UI", 8), tags="card")
        if indices != self._visible:
            self._visible = indices
            self.on_visible()

    def destroy(self) -> None:
        if self._pending is not None:
            self.after_cancel(self._pending)
            self._pending = None
        super().destroy()
