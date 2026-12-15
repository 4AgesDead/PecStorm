"""Читатели кадров: имена, close/closed, офлайн-генератор, выравнивание."""

import unittest

from multiview3d.capture import (
    FrameReader, LatestFrameBuffer, OpenCvFrameSource, build_readers,
    read_all_offline, read_first_aligned,
)
from multiview3d.detect import ColorBlobDetector
from multiview3d.sim import make_sim_setup, SimCameraStream, SimSource


class TestCapture(unittest.TestCase):
    def setUp(self) -> None:
        self.ds = make_sim_setup(num_cameras=2, num_objects=1, fps=25, duration_s=0.4)

    def _sources(self):
        det = ColorBlobDetector(self.ds.ball_colors[:1])
        return [SimSource(SimCameraStream(self.ds, i), det) for i in range(2)]

    def test_offline_generator(self):
        n_frames = len(self.ds.frame_times)
        frames = list(read_all_offline(self._sources()))
        self.assertEqual(len(frames), n_frames)
        for f in frames:
            self.assertEqual(set(f), {0, 1})

    def test_read_first_aligned(self):
        first = read_first_aligned(self._sources())
        self.assertIsNotNone(first)
        self.assertEqual(first[0][0], self.ds.frame_times[0])

    def test_build_readers_names(self):
        readers = build_readers(self._sources())
        self.assertEqual([r.name for r in readers], [self.ds.cameras[0].name, self.ds.cameras[1].name])
        for r in readers:
            r.close()

    def test_reader_close_closed(self):
        src = self._sources()[0]
        self.assertFalse(src.closed)
        reader = FrameReader(src, "cam1")
        reader.start()
        item = reader.latest(timeout=1.0)
        self.assertIsNotNone(item)
        reader.close()  # не должно бросать AttributeError
        self.assertTrue(src.closed)
        self.assertTrue(reader.closed)

    def test_build_readers_rejects_mismatched_names(self):
        with self.assertRaisesRegex(ValueError, "не совпадает"):
            build_readers(self._sources(), names=["only-one"])

    def test_build_readers_rejects_duplicate_names_before_creating_readers(self):
        sources = self._sources()
        with self.assertRaisesRegex(ValueError, "должны быть уникальными"):
            build_readers(sources, names=["cam", "cam"])
        self.assertTrue(all(not source.closed for source in sources))
        for source in sources:
            source.close()

    def test_latest_frame_buffer_requires_positive_capacity(self):
        for maxlen in (0, -1, True, 1.5):
            with self.subTest(maxlen=maxlen):
                with self.assertRaisesRegex(ValueError, "maxlen"):
                    LatestFrameBuffer(maxlen=maxlen)

    def test_read_aligned_rejects_invalid_tolerance(self):
        from multiview3d.capture import read_aligned
        with self.assertRaisesRegex(ValueError, "align_tolerance"):
            read_aligned([], align_tolerance=float("nan"))

    def test_read_aligned_rejects_impossible_min_cameras(self):
        from multiview3d.capture import read_aligned
        with self.assertRaisesRegex(ValueError, "min_cameras"):
            read_aligned([], allow_partial=True, min_cameras=1)

    def test_offline_reader_rejects_negative_frame_limit(self):
        with self.assertRaisesRegex(ValueError, "max_frames"):
            list(read_all_offline(self._sources(), max_frames=-1))

    def test_offline_reader_rejects_non_finite_timestamps(self):
        class BadTimestampSource:
            def read(self):
                import numpy as np
                return float("nan"), np.zeros((2, 2, 3)), None

        with self.assertRaisesRegex(ValueError, "таймкоды кадров"):
            list(read_all_offline([BadTimestampSource()]))

    def test_latest_nonblocking(self):
        reader = FrameReader(self._sources()[0], "cam1")
        reader.start()
        self.assertIsNotNone(reader.latest(timeout=1.0))
        reader.close()


    def test_video_source_falls_back_when_container_fps_is_invalid(self):
        import numpy as np
        from unittest.mock import patch

        class FakeCapture:
            def isOpened(self):
                return True

            def get(self, _property):
                return float("nan")

            def read(self):
                return True, np.zeros((2, 2, 3), dtype=np.uint8)

            def release(self):
                pass

        with patch("multiview3d.capture.cv2.VideoCapture", return_value=FakeCapture()):
            source = OpenCvFrameSource("synthetic", fps_fallback=24.0)
            self.assertEqual(source.fps, 24.0)
            stamp, _, _ = source.read()
            self.assertEqual(stamp, 0.0)
            source.close()

    def test_video_source_rejects_invalid_fallback_and_size(self):
        from unittest.mock import patch

        with patch("multiview3d.capture.cv2.VideoCapture") as video_capture:
            with self.assertRaisesRegex(ValueError, "fps_fallback"):
                OpenCvFrameSource("synthetic", fps_fallback=float("nan"))
            with self.assertRaisesRegex(ValueError, "size"):
                OpenCvFrameSource("synthetic", size=(0, 480))
            video_capture.assert_not_called()

    def test_offline_reader_accepts_empty_source_list(self):
        self.assertEqual(list(read_all_offline([])), [])
        self.assertIsNone(read_first_aligned([]))



if __name__ == "__main__":
    unittest.main()
