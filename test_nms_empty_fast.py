import unittest
from unittest.mock import patch

import cv2
import numpy as np

from metdetpy_inference import _all_scores_below_nms_threshold, _class_aware_nms, YOLOModel
import pretrained_detection as pretrained


class EmptyNmsFastTests(unittest.TestCase):
    @staticmethod
    def original_nms(boxes, class_scores, threshold=.1, nms_threshold=.45):
        scores = np.max(class_scores, axis=1)
        selected = cv2.dnn.NMSBoxesBatched(
            bboxes=boxes.tolist(), scores=scores.tolist(),
            class_ids=np.argmax(class_scores, axis=1).tolist(),
            score_threshold=threshold, nms_threshold=nms_threshold)
        selected = np.asarray(selected, dtype=np.intp).reshape(-1)
        return selected[np.argsort(scores[selected])[::-1]]

    def test_sparse_class_zero_matches_full_opencv_and_preserves_indices(self):
        boxes = np.tile(np.array([[-12, -8, 10, 10]], np.float32), (256, 1))
        boxes[:, 0] += np.arange(256, dtype=np.float32) * 15
        scores = np.full((256, 3), .001, np.float32)
        scores[9, 0] = .8
        scores[17, 0] = .8  # Stable OpenCV tie order; final argsort also unchanged.
        scores[18, 0] = .3
        scores[9, 1] = .2
        scores[17, 1] = .2
        scores[18, 1] = .2
        scores[255, 0] = np.nextafter(np.float32(.1), np.float32(-np.inf))
        expected = self.original_nms(boxes, scores)
        real = cv2.dnn.NMSBoxesBatched
        with patch.object(cv2.dnn, "NMSBoxesBatched", wraps=real) as called:
            actual = _class_aware_nms(boxes, scores, .1, .45)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(len(called.call_args.kwargs["bboxes"]), 4)
        self.assertEqual(called.call_args.kwargs["class_ids"], [0] * 4)

    def test_sparse_boundary_and_mixed_class_fallback(self):
        boxes = np.tile(np.array([[0, 0, 10, 10]], np.float32), (256, 1))
        boxes[:, 0] += np.arange(256, dtype=np.float32) * 15
        scores = np.full((256, 2), .001, np.float32)
        scores[5, 0] = np.float32(.1)
        scores[7, 0] = np.nextafter(np.float32(.1), np.float32(-np.inf))
        scores[9, 0] = np.nextafter(np.float32(.1), np.float32(np.inf))
        scores[255, 0] = .8
        expected = self.original_nms(boxes, scores)
        real = cv2.dnn.NMSBoxesBatched
        with patch.object(cv2.dnn, "NMSBoxesBatched", wraps=real) as called:
            actual = _class_aware_nms(boxes, scores, .1, .45)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(len(called.call_args.kwargs["bboxes"]), 4)
        scores[255] = (.001, .8)
        expected = self.original_nms(boxes, scores)
        with patch.object(cv2.dnn, "NMSBoxesBatched", wraps=real) as called:
            actual = _class_aware_nms(boxes, scores, .1, .45)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(len(called.call_args.kwargs["bboxes"]), 256)

    def test_sparse_nonfinite_and_other_opencv_version_use_full_path(self):
        boxes = np.tile(np.array([[0, 0, 10, 10]], np.float32), (256, 1))
        scores = np.full((256, 2), .001, np.float32)
        scores[5, 0] = .8
        real = cv2.dnn.NMSBoxesBatched
        for modified_boxes, modified_scores, version in (
            (boxes, scores, "4.11.0"),
            (boxes, scores, "4.12.1"),
            (boxes, scores.astype(np.float32).copy(), "4.12.0"),
        ):
            if version == "4.12.0":
                modified_scores[15, 0] = np.nan
            with patch.object(cv2, "__version__", version), patch.object(
                    cv2.dnn, "NMSBoxesBatched", wraps=real) as called:
                _class_aware_nms(modified_boxes, modified_scores, .1, .45)
            self.assertEqual(len(called.call_args.kwargs["bboxes"]), 256)
        bad_boxes = boxes.copy()
        bad_boxes[0, 0] = np.inf
        with patch.object(cv2.dnn, "NMSBoxesBatched", wraps=real) as called:
            _class_aware_nms(bad_boxes, scores, .1, .45)
        self.assertEqual(len(called.call_args.kwargs["bboxes"]), 256)

    def test_sparse_random_overlap_matches_full_opencv(self):
        rng = np.random.default_rng(1208)
        for _ in range(30):
            boxes = rng.integers(-40, 100, size=(256, 4)).astype(np.float32)
            boxes[:, 2:] = rng.integers(1, 60, size=(256, 2))
            scores = rng.uniform(0, .05, size=(256, 3)).astype(np.float32)
            chosen = rng.choice(256, size=8, replace=False)
            scores[chosen, 0] = rng.choice([.11, .2, .5, .8], size=8)
            expected = self.original_nms(boxes, scores)
            actual = _class_aware_nms(boxes, scores, .1, .45)
            np.testing.assert_array_equal(actual, expected)

    def test_large_empty_set_skips_opencv_and_preserves_empty_index_type(self):
        boxes = np.tile(np.array([[0, 0, 10, 10]], np.float32), (25200, 1))
        scores = np.full((len(boxes), 2), .001, np.float32)
        with patch.object(cv2.dnn, "NMSBoxesBatched", side_effect=AssertionError("NMS invoked")):
            selected = _class_aware_nms(boxes, scores, .1, .45)
        self.assertEqual(selected.dtype, np.intp)
        self.assertEqual(selected.shape, (0,))

    def test_borderline_and_nonfinite_keep_original_path(self):
        boxes = np.array([[0, 0, 10, 10]], np.float32)
        for score in (np.float32(.1), np.nextafter(np.float32(.1), np.float32(-np.inf)), np.nan):
            scores = np.array([[score, 0]], np.float32)
            self.assertFalse(_all_scores_below_nms_threshold(scores, .1))
            with patch.object(cv2.dnn, "NMSBoxesBatched", return_value=np.array([], dtype=np.int32)) as called:
                _class_aware_nms(boxes, scores, .1, .45)
                called.assert_called_once()

    def test_invalid_class_shape_unchanged(self):
        with self.assertRaises(ValueError):
            _class_aware_nms(np.zeros((1, 4)), np.zeros((1, 0)), .1, .45)
        with self.assertRaises(ValueError):
            _class_aware_nms(np.zeros((2, 4)), np.zeros((1, 1)), .1, .45)

    def test_forward_avoids_box_conversion_for_empty_scores(self):
        model = YOLOModel.__new__(YOLOModel)
        model.c, model.h, model.w = 3, 8, 12
        model.unwarning = False
        model.pos_thre, model.nms_thre, model.nms = .1, .45, True
        tensor = np.zeros((1, 25200, 7), np.float32)
        tensor[0, :, :4] = (6, 4, 2, 2)
        tensor[0, :, 4:] = .01
        model.backend = type("Backend", (), {"forward": lambda _, __: [tensor]})()
        with patch("metdetpy_inference._cxcywh_to_tlwh", side_effect=AssertionError("boxes converted")):
            boxes, scores = model._forward(np.zeros((8, 12, 3), np.float32))
        self.assertEqual(boxes.shape, (0, 4))
        self.assertEqual(scores.shape, (0, 2))

    def test_bundled_rgb_model_receives_bgr_view(self):
        rgb = np.zeros((5, 7, 3), np.uint8)
        rgb[:, :, :] = (17, 29, 41)
        model = YOLOModel.__new__(YOLOModel)
        model.input_color_order = "rgb"
        captured = []
        model.forward = lambda bgr: (captured.append(bgr) or
                                     (np.zeros((0, 4), int), np.zeros((0, 2), float)))
        with patch("persistent_cache.get_cache", side_effect=RuntimeError("disabled")):
            pretrained.detect_pretrained(rgb, np.full(rgb.shape[:2], 255, np.uint8),
                                         screening_model=model)
        self.assertEqual(captured[0][0, 0].tolist(), [41, 29, 17])
        self.assertTrue(np.shares_memory(captured[0], rgb))


if __name__ == "__main__":
    unittest.main()
