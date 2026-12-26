"""Focused real Tk checks for the virtual video candidate filmstrip."""

import tkinter as tk
import unittest

from video_candidate_filmstrip import CandidateFilmstrip


class FilmstripTests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.geometry("740x180+100+100")
        self.selected = []
        self.visibility = []
        self.strip = CandidateFilmstrip(self.root, self.selected.append,
                                        lambda: self.visibility.append(self.strip.visible_indices()))
        self.strip.pack(fill="both", expand=True)
        self.root.update()

    def tearDown(self):
        self.root.destroy()

    @staticmethod
    def rows(indices):
        return [{"index": index, "time": f"{index / 25:.2f}", "status": "疑似",
                 "metric": "推荐 61", "score": "58"} for index in indices]

    def test_virtual_visible_tiles_click_keyboard_and_filter_mapping(self):
        self.strip.set_items(self.rows(range(10000)))
        self.root.update()
        self.assertLess(len(self.strip.visible_indices()), 20)
        self.assertLess(len(self.strip.canvas.find_all()), 150)
        first_visible = self.strip.visible_indices()
        self.strip.canvas.event_generate("<MouseWheel>", delta=-120, x=20, y=30)
        self.root.update()
        self.assertNotEqual(first_visible, self.strip.visible_indices())
        self.strip.set_selection(9000)
        self.root.update()
        self.assertIn(9000, self.strip.visible_indices())
        self.assertEqual(self.selected, [])  # Programmatic selection is silent.
        self.strip.canvas.event_generate("<Button-1>", x=15, y=20)
        self.root.update()
        self.assertEqual(self.selected[-1], self.strip.get_selection())
        callbacks = len(self.selected)
        self.strip.canvas.event_generate("<Button-1>", x=15, y=20)
        self.root.update()
        self.assertEqual(len(self.selected), callbacks)  # Repeated click does not restart a new card.
        self.root.focus_force()
        self.strip.canvas.focus_set()
        self.root.update()
        prior = self.strip.get_selection()
        self.strip.canvas.event_generate("<Right>")
        self.root.update()
        self.assertEqual(self.selected[-1], self.strip.get_selection())
        self.assertEqual(self.strip.get_selection(), prior + 1)
        self.assertIn(self.strip.get_selection(), self.strip.visible_indices())
        self.assertLess(len(self.strip.canvas.find_all()), 150)

        # The view order can change without changing source candidate identity.
        self.strip.set_items(self.rows([913, 44, 701]), selected_index=44)
        self.root.update()
        self.assertEqual(self.strip.get_selection(), 44)
        self.assertEqual(self.strip._thumbnails, {})
        self.assertEqual(self.strip.visible_indices(), [913, 44, 701])
        self.assertFalse(self.strip.has_index(9000))
        self.strip.canvas.focus_set()
        self.root.update()
        self.strip.canvas.event_generate("<Right>")
        self.root.update()
        self.assertEqual(self.strip.get_selection(), 701)
        self.assertEqual(self.selected[-1], 701)

    def test_thumbnail_is_only_retained_while_visible(self):
        self.strip.set_items(self.rows(range(200)))
        self.root.update()
        first = self.strip.visible_indices()[0]
        image = tk.PhotoImage(master=self.root, width=96, height=54)
        self.strip.set_thumbnail(first, image)
        self.root.update()
        self.assertIn(first, self.strip._thumbnails)
        self.strip.set_items(self.rows([first, 40, 3]), selected_index=first)
        self.root.update()
        self.assertIs(self.strip._thumbnails.get(first), image)
        self.strip.clear_thumbnails()
        self.root.update()
        self.assertNotIn(first, self.strip._thumbnails)
        self.strip.set_items(self.rows(range(200)))
        self.root.update()
        self.strip.set_thumbnail(first, image)
        self.root.update()
        self.strip.set_selection(150)
        self.root.update()
        self.assertNotIn(first, self.strip._thumbnails)
        self.assertIn(150, self.strip.visible_indices())
        self.assertTrue(self.visibility)

    def test_selected_card_centers_including_edges_without_reselect_jump(self):
        rows = self.rows(range(200))
        self.strip.set_items(rows, selected_index=0)
        self.root.update()
        width = self.strip.canvas.winfo_width()
        def center(index):
            return (self.strip._positions[index] * self.strip.CARD_STEP +
                    self.strip.CARD_WIDTH / 2 - self.strip.canvas.canvasx(0))
        self.assertAlmostEqual(center(0), width / 2, delta=1)
        self.strip.set_selection(199)
        self.root.update()
        self.assertAlmostEqual(center(199), width / 2, delta=1)
        self.strip.canvas.xview_scroll(-3, "units")
        self.root.update()
        before = self.strip.canvas.canvasx(0)
        self.strip.set_items(rows, selected_index=199)  # Decision status repaint.
        self.root.update()
        self.assertAlmostEqual(self.strip.canvas.canvasx(0), before, delta=1)

    def test_middle_neighbors_stay_still_then_edge_recenters(self):
        self.root.geometry("640x180+100+100")
        self.root.update()
        self.strip.set_items(self.rows(range(200)), selected_index=100)
        self.root.update()
        left = self.strip.canvas.canvasx(0)
        self.strip.set_selection(101, notify=True)
        self.root.update()
        self.assertAlmostEqual(self.strip.canvas.canvasx(0), left, delta=1)
        self.strip.set_selection(100, notify=True)
        self.strip.set_selection(99, notify=True)
        self.root.update()
        self.assertAlmostEqual(self.strip.canvas.canvasx(0), left, delta=1)
        self.strip.set_selection(102, notify=True)
        self.root.update()
        self.assertNotAlmostEqual(self.strip.canvas.canvasx(0), left, delta=1)
        card_center = (102 * self.strip.CARD_STEP + self.strip.CARD_WIDTH / 2 -
                       self.strip.canvas.canvasx(0))
        self.assertAlmostEqual(card_center, self.strip.canvas.winfo_width() / 2, delta=1)

        # Status repaint and same-card selection leave a manually browsed view alone.
        self.strip.canvas.xview_scroll(-80, "units")
        self.root.update()
        browsed = self.strip.canvas.canvasx(0)
        self.strip.set_items(self.rows(range(200)), selected_index=102)
        self.strip.set_selection(102)
        self.root.update()
        self.assertAlmostEqual(self.strip.canvas.canvasx(0), browsed, delta=1)

    def test_wide_view_recenters_before_next_card_is_only_a_sliver(self):
        self.root.geometry("1270x180+100+100")
        self.root.update()
        self.strip.set_items(self.rows(range(200)), selected_index=100)
        self.root.update()
        start = self.strip.canvas.canvasx(0)
        for index in (101, 102, 103):
            self.strip.set_selection(index, notify=True)
            self.root.update()
            self.assertAlmostEqual(self.strip.canvas.canvasx(0), start, delta=1)
        self.strip.set_selection(104, notify=True)
        self.root.update()
        self.assertNotAlmostEqual(self.strip.canvas.canvasx(0), start, delta=1)
        center = (104 * self.strip.CARD_STEP + self.strip.CARD_WIDTH / 2 -
                  self.strip.canvas.canvasx(0))
        self.assertAlmostEqual(center, self.strip.canvas.winfo_width() / 2, delta=1)


if __name__ == "__main__":
    unittest.main()
