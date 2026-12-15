"""Тесты адаптеров источников кадров."""

import unittest

from multiview3d.sources import wrap_with_detector


class DummySource:
    def read(self):
        return None

    def close(self):
        pass


class TestWrapWithDetector(unittest.TestCase):
    def test_accepts_source_generators(self):
        source = DummySource()
        wrapped = wrap_with_detector(iter([source]), detector=object())

        self.assertEqual(len(wrapped), 1)
        self.assertIs(wrapped[0].source, source)

    def test_rejects_mismatched_names(self):
        sources = [DummySource(), DummySource()]

        with self.assertRaisesRegex(ValueError, "число имён"):
            wrap_with_detector(sources, detector=object(), names=["cam1"])

    def test_accepts_name_generators(self):
        sources = [DummySource(), DummySource()]
        wrapped = wrap_with_detector(
            iter(sources), detector=object(), names=(name for name in ("left", "right"))
        )

        self.assertEqual([item.name for item in wrapped], ["left", "right"])


if __name__ == "__main__":
    unittest.main()
