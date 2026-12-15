"""Регрессионные тесты детекторных примитивов."""

import unittest

import numpy as np

from multiview3d.detect import nms, scale_to_model


class TestNMS(unittest.TestCase):
    def test_scale_to_model_rejects_non_positive_dimensions(self):
        for width, height, size in ((0, 10, 640), (10, -1, 640), (10, 10, 1)):
            with self.subTest(width=width, height=height, size=size):
                with self.assertRaises(ValueError):
                    scale_to_model(width, height, size)

    def test_scale_to_model_handles_extreme_aspect_ratio(self):
        pad_x, pad_y, scale = scale_to_model(1, 10000, 640)
        self.assertEqual(pad_x, 319)
        self.assertEqual(pad_y, 0)
        self.assertAlmostEqual(scale, 640 / 10000)

    def test_scale_to_model_preserves_aspect_ratio(self):
        pad_x, pad_y, scale = scale_to_model(1920, 1080, 640)
        self.assertEqual(pad_x, 0)
        self.assertGreaterEqual(pad_y, 0)
        self.assertAlmostEqual(scale, 640 / 1920)

    def test_empty_inputs(self):
        self.assertEqual(nms(np.empty((0, 4)), np.empty(0)), [])

    def test_suppresses_overlapping_lower_score_box(self):
        boxes = np.array([
            [0.0, 0.0, 10.0, 10.0],
            [1.0, 1.0, 11.0, 11.0],
            [20.0, 20.0, 30.0, 30.0],
        ])
        self.assertEqual(nms(boxes, np.array([0.8, 0.7, 0.9])), [2, 0])

    def test_equal_scores_keep_input_order(self):
        boxes = np.array([
            [0.0, 0.0, 10.0, 10.0],
            [1.0, 1.0, 11.0, 11.0],
            [30.0, 30.0, 40.0, 40.0],
        ])
        self.assertEqual(nms(boxes, np.ones(3)), [0, 2])

    def test_invalid_rows_are_ignored_and_indices_remain_original(self):
        boxes = np.array([
            [np.nan, 0.0, 10.0, 10.0],
            [0.0, 0.0, 0.0, 10.0],
            [20.0, 20.0, 30.0, 30.0],
        ])
        self.assertEqual(nms(boxes, np.array([0.99, 0.98, 0.5])), [2])

    def test_non_finite_scores_are_ignored(self):
        boxes = np.array([
            [0.0, 0.0, 10.0, 10.0],
            [20.0, 20.0, 30.0, 30.0],
        ])
        self.assertEqual(nms(boxes, np.array([np.nan, 0.5])), [1])

    def test_mismatched_array_lengths_raise(self):
        with self.assertRaisesRegex(ValueError, "не совпадает"):
            nms(np.zeros((2, 4)), np.ones(1))

    def test_invalid_box_shape_raises(self):
        with self.assertRaisesRegex(ValueError, "форму"):
            nms(np.zeros((2, 5)), np.ones(2))

    def test_invalid_iou_threshold_raises(self):
        for threshold in (-0.1, 1.1, np.nan):
            with self.subTest(threshold=threshold):
                with self.assertRaisesRegex(ValueError, "iou_threshold"):
                    nms(np.zeros((0, 4)), np.zeros(0), threshold)


if __name__ == "__main__":
    unittest.main()
