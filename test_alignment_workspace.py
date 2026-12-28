import unittest

from ptgui_pipeline import needs_alignment_review


class AlignmentReviewStatusTests(unittest.TestCase):
    def test_original_fallback_requires_alignment_review(self):
        self.assertTrue(needs_alignment_review("已输出（原始状态）"))
        self.assertTrue(needs_alignment_review("已导出（需复查）"))
        self.assertFalse(needs_alignment_review("已导出"))

if __name__ == "__main__":
    unittest.main()
