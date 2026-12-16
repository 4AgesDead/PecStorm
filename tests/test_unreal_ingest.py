"""Тесты импорта датасета «Пеленга» и преобразования координат камер.

Проверяется:
1. парсинг camera CSV (CP1251, ';', строки метаданных, номера кадров);
2. битые ячейки GT («авг.13», «июл.25») не превращаются в числа молча;
3. sidecar-репары помечены ``verified_by_organizer=false`` и не меняют файл;
4. единицы мира и трансляции совпадают (метры после x0.01);
5. конверсия осей UE -> OpenCV на известных точках;
6. статичность камер 1–4;
7. непрерывность yaw камеры 5 (нет искусственного скачка 360°);
8. выравнивание кадров: таймкод = frame / fps (PTS контейнером не отдаётся);
9. общая область кадров 0..1000 и отсутствие off-by-one на лишней строке 1001.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from multiview3d.camera import project_point
from multiview3d.truck_dataset import TruckDataset
from multiview3d.camera_provider import CameraSpec, CameraStateProvider
from multiview3d.unreal_camera import (
    build_extrinsics,
    build_intrinsics,
    camera_from_row,
    load_ground_truth,
    parse_camera_csv,
    parse_track_csv,
    propose_repairs,
    unreal_to_right,
    UnrealRow,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "scene1/zadania"
CAM5_CSV = DATA / "xyzpowcameta/object_transform_CineCameraActor5.csv"
CAM1_CSV = DATA / "xyzpowcameta/object_transform_CineCameraActor1.csv"
GT_CSV = DATA / "xyzpowcameta/object_transform_SM_AA_track.csv"
REPAIRS = ROOT / "datasets/truck/ground_truth_repairs.json"

CAMERA_HEADER = (
    "Frame;Loc_X;Loc_Y;Loc_Z;Rot_Roll;Rot_Pitch;Rot_Yaw;;;Focal length;20\n"
)
CAMERA_ROWS = (
    "0;100.0;200.0;300.0;0.0;0.0;-90.0;;;матрица;23,76*13,365мм\n"
    "1;100.0;200.0;300.0;0.0;0.0;-90.0;;;;\n"
    "2;100.0;200.0;300.0;0.0;0.0;-90.0;;;;\n"
)


def write_cp1251(path: Path, text: str) -> Path:
    path.write_bytes(text.encode("cp1251"))
    return path


class TestCameraCsvParse(unittest.TestCase):
    """Проверка кодировки CP1251, разделителя, метаданных и номеров кадров."""

    def test_parse_synthetic(self):
        with tempfile.TemporaryDirectory() as td:
            p = write_cp1251(Path(td) / "cam.csv", CAMERA_HEADER + CAMERA_ROWS)
            parsed = parse_camera_csv(p)
        self.assertEqual([r.frame for r in parsed.rows], [0, 1, 2])
        self.assertAlmostEqual(parsed.focal_mm, 20.0)
        self.assertEqual(parsed.sensor_mm, (23.76, 13.365))
        self.assertEqual(parsed.rows[0].loc, (100.0, 200.0, 300.0))
        self.assertEqual(parsed.rows[0].rot, (0.0, 0.0, -90.0))
        self.assertEqual(parsed.invalid_cells, [])

    def test_parse_real_camera5(self):
        parsed = parse_camera_csv(CAM5_CSV)
        self.assertGreater(len(parsed.rows), 1000)
        self.assertIsNotNone(parsed.focal_mm)
        self.assertIsNotNone(parsed.sensor_mm)
        self.assertEqual(parsed.rows[0].frame, 0)
        self.assertEqual(parsed.invalid_cells, [])

    def test_non_finite_camera_fields_are_reported(self):
        text = (
            "Frame;Loc_X;Loc_Y;Loc_Z;Rot_Roll;Rot_Pitch;Rot_Yaw;;;Focal length;nan\n"
            "0;nan;200;300;0;0;0;;;;\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = write_cp1251(Path(td) / "cam.csv", text)
            parsed = parse_camera_csv(p)
        self.assertEqual(parsed.rows, [])
        self.assertIsNone(parsed.focal_mm)
        invalid = {(cell["column"], cell["raw_value"]) for cell in parsed.invalid_cells}
        self.assertIn(("Focal length", "nan"), invalid)
        self.assertIn((0, "nan"), invalid)

    def test_invalid_sensor_dimensions_are_reported(self):
        text = (
            "Frame;Loc_X;Loc_Y;Loc_Z;Rot_Roll;Rot_Pitch;Rot_Yaw;;;Focal length;20\n"
            "матрица;0*13,365мм\n"
            "0;100;200;300;0;0;0;;;;\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = write_cp1251(Path(td) / "cam.csv", text)
            parsed = parse_camera_csv(p)
        self.assertIsNone(parsed.sensor_mm)
        self.assertTrue(any(cell["column"] == "sensor_mm"
                            for cell in parsed.invalid_cells))

    def test_metadata_rows_not_frames(self):
        parsed = parse_camera_csv(CAM1_CSV)
        frames = [r.frame for r in parsed.rows]
        self.assertEqual(frames, sorted(frames))
        self.assertNotIn(-1, frames)


class TestGtInvalidCells(unittest.TestCase):
    """Повреждённые ячейки обнаруживаются и не преобразуются автоматически."""

    def test_invalid_cells_detected(self):
        parsed = parse_track_csv(GT_CSV)
        cells = {(c["frame"], c["column"], c["raw_value"]) for c in parsed.invalid_cells}
        self.assertIn((402, "Loc_X", "авг.13"), cells)
        self.assertIn((691, "Loc_Y", "июл.25"), cells)

    def test_frames_excluded_from_gt(self):
        gt = load_ground_truth(GT_CSV, repairs_path=REPAIRS)
        frames = set(int(f) for f in gt.frames)
        self.assertNotIn(402, frames)
        self.assertNotIn(691, frames)
        self.assertEqual(gt.repaired_frames, [])
        self.assertEqual(len(gt.invalid_cells), 2)
        self.assertEqual(len(frames), 1000)

    def test_strict_raises(self):
        with self.assertRaises(ValueError):
            load_ground_truth(GT_CSV, repairs_path=None, strict=True)

    def test_propose_repairs_hypothesis(self):
        parsed = parse_track_csv(GT_CSV)
        props = propose_repairs(parsed.invalid_cells)
        self.assertEqual(len(props), 2)
        by_frame = {p["frame"]: p for p in props}
        self.assertAlmostEqual(by_frame[402]["proposed_value"], 8.13)
        self.assertAlmostEqual(by_frame[691]["proposed_value"], 7.25)
        self.assertTrue(all(p["verified_by_organizer"] is False for p in props))


class TestGtOverrideAudit(unittest.TestCase):
    """Файл исправлений явно маркируется и не изменяет исходные данные."""

    def test_sidecar_does_not_modify_source(self):
        gt_text = ("Frame;Loc_X;Loc_Y;Loc_Z\n"
                   "0;0.0;0.0;100.0\n"
                   "1;авг.13;50.0;100.0\n"
                   "2;200.0;60.0;100.0\n")
        with tempfile.TemporaryDirectory() as td:
            gt = write_cp1251(Path(td) / "gt.csv", gt_text)
            before = gt.read_bytes()
            repairs = Path(td) / "repairs.json"
            repairs.write_text(json.dumps({
                "accept_unverified": False,
                "repairs": [{"frame": 1, "column": "Loc_X", "proposed_value": 8.13,
                             "source_raw_value": "авг.13",
                             "reason": "тест", "verified_by_organizer": False}],
            }), encoding="utf-8")
            strict = load_ground_truth(gt, repairs_path=repairs)
            accepted = load_ground_truth(gt, repairs_path=repairs, accept_unverified=True)
            with self.assertRaises(ValueError):
                load_ground_truth(gt, repairs_path=repairs, strict=True)
            self.assertEqual(gt.read_bytes(), before)

        self.assertNotIn(1, set(int(f) for f in strict.frames))
        self.assertEqual(strict.repaired_frames, [])
        self.assertIn(1, set(int(f) for f in accepted.frames))
        self.assertEqual(accepted.repaired_frames, [1])
        idx = list(accepted.frames).index(1)
        self.assertAlmostEqual(accepted.positions_m[idx][0], 0.0813, places=6)


    def _write_repair_case(self, directory: str, document: dict) -> tuple[Path, Path]:
        source = write_cp1251(
            Path(directory) / "gt.csv",
            "Frame;Loc_X;Loc_Y;Loc_Z\n0;авг.13;50.0;100.0\n",
        )
        sidecar = Path(directory) / "repairs.json"
        sidecar.write_text(json.dumps(document), encoding="utf-8")
        return source, sidecar

    def test_sidecar_accept_unverified_must_be_boolean(self):
        with tempfile.TemporaryDirectory() as td:
            source, sidecar = self._write_repair_case(
                td, {"accept_unverified": "false", "repairs": []}
            )
            with self.assertRaisesRegex(ValueError, "accept_unverified"):
                load_ground_truth(source, repairs_path=sidecar)

    def test_sidecar_verified_flag_must_be_boolean(self):
        record = {"frame": 0, "column": "Loc_X", "source_raw_value": "авг.13",
                  "proposed_value": 8.13, "verified_by_organizer": "false"}
        with tempfile.TemporaryDirectory() as td:
            source, sidecar = self._write_repair_case(td, {"repairs": [record]})
            with self.assertRaisesRegex(ValueError, "verified_by_organizer"):
                load_ground_truth(source, repairs_path=sidecar, accept_unverified=True)

    def test_sidecar_proposed_value_must_be_finite(self):
        record = {"frame": 0, "column": "Loc_X", "source_raw_value": "авг.13",
                  "proposed_value": float("nan"), "verified_by_organizer": False}
        with tempfile.TemporaryDirectory() as td:
            source, sidecar = self._write_repair_case(td, {"repairs": [record]})
            with self.assertRaisesRegex(ValueError, "конечным числом"):
                load_ground_truth(source, repairs_path=sidecar, accept_unverified=True)

    def test_sidecar_rejects_stale_source_value(self):
        record = {"frame": 0, "column": "Loc_X", "source_raw_value": "июл.25",
                  "proposed_value": 8.13, "verified_by_organizer": False}
        with tempfile.TemporaryDirectory() as td:
            source, sidecar = self._write_repair_case(td, {"repairs": [record]})
            with self.assertRaisesRegex(ValueError, "не соответствует исходной ячейке"):
                load_ground_truth(source, repairs_path=sidecar, accept_unverified=True)

    def test_sidecar_rejects_duplicate_repair_keys(self):
        record = {"frame": 0, "column": "Loc_X", "source_raw_value": "авг.13",
                  "proposed_value": 8.13, "verified_by_organizer": False}
        with tempfile.TemporaryDirectory() as td:
            source, sidecar = self._write_repair_case(td, {"repairs": [record, record]})
            with self.assertRaisesRegex(ValueError, "дублирующаяся запись"):
                load_ground_truth(source, repairs_path=sidecar)

    def test_explicit_accept_unverified_must_be_boolean(self):
        with tempfile.TemporaryDirectory() as td:
            source, sidecar = self._write_repair_case(td, {"repairs": []})
            with self.assertRaisesRegex(ValueError, "accept_unverified должен быть boolean"):
                load_ground_truth(source, repairs_path=sidecar, accept_unverified="false")


class TestCameraStateProviderValidation(unittest.TestCase):
    def _camera_csv(self, directory: str, body: str = CAMERA_ROWS) -> Path:
        path = Path(directory) / "camera.csv"
        write_cp1251(path, CAMERA_HEADER + body)
        return path

    def test_duplicate_camera_names_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._camera_csv(td)
            specs = [CameraSpec("cam1", str(path), 1920, 1080),
                     CameraSpec("cam1", str(path), 1920, 1080)]
            with self.assertRaisesRegex(ValueError, "дублирующееся имя"):
                CameraStateProvider(specs)

    def test_camera_with_no_pose_rows_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._camera_csv(td, body="матрица;23,76*13,365мм\n")
            with self.assertRaisesRegex(ValueError, "нет строк с позами"):
                CameraStateProvider([CameraSpec("cam1", str(path), 1920, 1080)])

    def test_camera_with_invalid_pose_cells_is_rejected(self):
        body = "матрица;23,76*13,365мм\n0;nan;200;300;0;0;0;;;;\n"
        with tempfile.TemporaryDirectory() as td:
            path = self._camera_csv(td, body=body)
            with self.assertRaisesRegex(ValueError, "некорректные ячейки"):
                CameraStateProvider([CameraSpec("cam1", str(path), 1920, 1080)])

    def test_duplicate_frame_numbers_are_rejected(self):
        body = (
            "матрица;23,76*13,365мм\n"
            "0;100;200;300;0;0;0;;;;\n"
            "0;101;200;300;0;0;0;;;;\n"
        )
        with tempfile.TemporaryDirectory() as td:
            path = self._camera_csv(td, body=body)
            with self.assertRaisesRegex(ValueError, "повторяющиеся номера кадров"):
                CameraStateProvider([CameraSpec("cam1", str(path), 1920, 1080)])

    def test_negative_camera_dimensions_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._camera_csv(td)
            with self.assertRaisesRegex(ValueError, "не могут быть отрицательными"):
                CameraStateProvider([CameraSpec("cam1", str(path), -1, 1080)])

    def test_invalid_fallback_image_size_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "image_size_fallback"):
            CameraStateProvider([], image_size_fallback=(0, 1080))


class TestCameraUnits(unittest.TestCase):
    """Координаты мира и вектор переноса используют одинаковые единицы (метры)."""

    def test_world_and_translation_meters(self):
        parsed = parse_camera_csv(CAM1_CSV)
        row = parsed.rows[0]
        cam = camera_from_row(row, "cam1", parsed.focal_mm, parsed.sensor_mm, 1920, 1080)
        center = -cam.R.T @ cam.t
        expected = unreal_to_right(*row.loc)
        np.testing.assert_allclose(center, expected, atol=1e-9)
        # 1 см UE = 0.01 м: центр камеры в метрах, а не в сантиметрах
        np.testing.assert_allclose(center * 100.0, np.array(row.loc) * np.array([1, -1, 1]))
        self.assertLess(np.linalg.norm(center), 10_000.0)

    def test_intrinsics_reject_invalid_focal_sensor_and_image_size(self):
        for focal, sensor, width, height in (
            (0.0, (23.76, 13.365), 1920, 1080),
            (20.0, (0.0, 13.365), 1920, 1080),
            (20.0, (23.76, float("inf")), 1920, 1080),
            (20.0, (23.76, 13.365), 0, 1080),
        ):
            with self.subTest(focal=focal, sensor=sensor, width=width):
                with self.assertRaises(ValueError):
                    build_intrinsics(focal, sensor, width, height)

    def test_intrinsics_scale_with_resolution(self):
        K = build_intrinsics(20.0, (23.76, 13.365), 1920, 1080)
        self.assertAlmostEqual(K[0, 0], 20.0 * 1920 / 23.76)
        self.assertAlmostEqual(K[1, 1], 20.0 * 1080 / 13.365)
        self.assertAlmostEqual(K[0, 2], 960.0)
        self.assertAlmostEqual(K[1, 2], 540.0)
        K2 = build_intrinsics(20.0, (23.76, 13.365), 960, 540)
        self.assertAlmostEqual(K2[0, 0], K[0, 0] / 2.0)


class TestUnrealToOpenCvAxes(unittest.TestCase):
    """Проверка преобразования известных точек и направлений."""

    def _cam(self):
        parsed = parse_camera_csv(CAM1_CSV)
        # камера в начале координат, без поворота: X вперёд, Y вправо, Z вверх
        row = UnrealRow(0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        return camera_from_row(row, "test", parsed.focal_mm, parsed.sensor_mm, 1920, 1080)

    def test_axis_directions(self):
        cam = self._cam()
        center = project_point(cam, unreal_to_right(1000.0, 0.0, 0.0))
        right = project_point(cam, unreal_to_right(1000.0, 1000.0, 0.0))
        up = project_point(cam, unreal_to_right(1000.0, 0.0, 1000.0))
        np.testing.assert_allclose(center, [960.0, 540.0], atol=1e-6)
        self.assertGreater(right[0], 960.0)   # +Y UE (вправо) -> правее центра
        self.assertAlmostEqual(right[1], 540.0, places=6)
        self.assertLess(up[1], 540.0)         # +Z UE (вверх) -> выше центра
        self.assertAlmostEqual(up[0], 960.0, places=6)

    def test_behind_camera_raises(self):
        cam = self._cam()
        with self.assertRaises(ValueError):
            project_point(cam, unreal_to_right(-1000.0, 0.0, 0.0))

    def test_right_handed_frames(self):
        parsed = parse_camera_csv(CAM1_CSV)
        r, t, _ = build_extrinsics(parsed.rows[0])
        self.assertAlmostEqual(float(np.linalg.det(r)), 1.0, places=9)
        self.assertEqual(t.shape, (3,))


class TestCameraConvention(unittest.TestCase):
    """Регрессия на баг знака: наклонная камера должна давать поворот, а не отражение.

    Историческая формула (legacy, пайплайн scene1) зеркалила горизонтальную
    часть ``up`` и инвертировала pitch; при |pitch| < 10° ошибки почти
    компенсировались, но для аэрокамеры scene2 (pitch ≈ −45°) матрица
    становилась неортонормальной (det ≈ 0.08) и проекция была неверной.
    """

    def test_downward_camera_is_rotation(self):
        parsed = parse_camera_csv(CAM1_CSV)
        row = UnrealRow(0, (0.0, 0.0, 25000.0), (0.0, -45.0, 100.0))
        cam = camera_from_row(row, "down", 60.0, parsed.sensor_mm, 1920, 1080)
        self.assertAlmostEqual(float(np.linalg.det(cam.R)), 1.0, places=9)
        np.testing.assert_allclose(cam.R @ cam.R.T, np.eye(3), atol=1e-12)
        # оптическая ось действительно смотрит вниз
        axis = cam.R.T @ np.array([0.0, 0.0, 1.0])
        self.assertAlmostEqual(float(axis[2]), -np.sin(np.radians(45.0)), places=9)
        center = -cam.R.T @ cam.t
        pixel = project_point(cam, center + 100.0 * axis)
        np.testing.assert_allclose(pixel, [960.0, 540.0], atol=1e-6)

    def test_legacy_convention_determinant(self):
        parsed = parse_camera_csv(CAM1_CSV)
        for pitch in (-10.0, 0.0, 7.0):
            row = UnrealRow(0, (0.0, 0.0, 0.0), (0.0, pitch, 0.0))
            r, _, _ = build_extrinsics(row, legacy=True)
            # у старой формулы det = cos(2*pitch): при pitch=0 обе совпадают
            self.assertAlmostEqual(float(np.linalg.det(r)),
                                   float(np.cos(np.radians(2.0 * pitch))), places=9)
            r_new, _, _ = build_extrinsics(row)
            self.assertAlmostEqual(float(np.linalg.det(r_new)), 1.0, places=9)
            if abs(pitch) < 1e-9:
                np.testing.assert_allclose(r, r_new, atol=1e-12)


class TestStaticCameraPose(unittest.TestCase):
    """Камеры 1–4 сохраняют положение на протяжении записи."""

    @classmethod
    def setUpClass(cls):
        cls.ds = TruckDataset.discover()

    def test_cameras_1_4_static(self):
        for name in ("cam1", "cam2", "cam3", "cam4"):
            self.assertTrue(self.ds.provider.is_static(name), name)
            cams = [self.ds.provider.calibration(name, f) for f in (0, 500, 1000)]
            self.assertTrue(all(c is cams[0] for c in cams), name)
            for cam in cams[1:]:
                np.testing.assert_array_equal(cam.R, cams[0].R)
                np.testing.assert_array_equal(cam.t, cams[0].t)

    def test_cam5_moves(self):
        self.assertFalse(self.ds.provider.is_static("cam5"))
        a = self.ds.provider.calibration("cam5", 0)
        b = self.ds.provider.calibration("cam5", 1000)
        self.assertGreater(np.abs(a.R - b.R).max(), 1e-3)


class TestCamera5YawUnwrap(unittest.TestCase):
    """Проверка непрерывности матрицы поворота при переходе через 360°."""

    def test_rotation_continuity(self):
        parsed = parse_camera_csv(CAM5_CSV)
        frames = [r.frame for r in parsed.rows]
        self.assertEqual(frames, list(range(len(frames))))
        rots = [camera_from_row(r, "cam5", parsed.focal_mm, parsed.sensor_mm, 1920, 1080)
                for r in parsed.rows]
        angles = []
        for a, b in zip(rots[:-1], rots[1:]):
            cos = (np.trace(a.R.T @ b.R) - 1.0) / 2.0
            angles.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
        angles = np.asarray(angles)
        self.assertLess(float(angles.max()), 5.0,
                        f"разрыв в позе: max {angles.max():.2f}°/кадр")
        self.assertGreater(float(angles.sum()), 1.0, "камера 5 должна вращаться")

    def test_yaw_is_wrapped_in_csv(self):
        """В CSV yaw cam5 равен ±180° (wrap), поза при этом непрерывна."""
        parsed = parse_camera_csv(CAM5_CSV)
        yaws = np.array([r.rot[2] for r in parsed.rows])
        self.assertLessEqual(float(np.abs(yaws).max()), 180.0)


class TestVideoFrameAlignment(unittest.TestCase):
    """Проверка выравнивания по номеру кадра, когда контейнер не предоставляет PTS."""

    @classmethod
    def setUpClass(cls):
        cls.ds = TruckDataset.discover()

    def test_timestamp_is_frame_over_fps(self):
        cam = self.ds.cameras[0]
        from multiview3d.truck_dataset import TruckVideoSource
        src = TruckVideoSource(cam, start=10, end=12, fps=self.ds.fps)
        try:
            stamps = []
            while True:
                item = src.read()
                if item is None:
                    break
                stamps.append(item[0])
            self.assertEqual(len(stamps), 3)
            for got, want in zip(stamps, (10 / 30, 11 / 30, 12 / 30)):
                self.assertAlmostEqual(got, want, places=9)
        finally:
            src.close()

    def test_sources_cover_same_frames(self):
        """Все пять видео отдают одинаковое число кадров при одном диапазоне."""
        counts = {}
        for cam in self.ds.cameras:
            from multiview3d.truck_dataset import TruckVideoSource
            src = TruckVideoSource(cam, start=0, end=4, fps=self.ds.fps)
            try:
                n = 0
                while src.read() is not None:
                    n += 1
            finally:
                src.close()
            counts[cam.name] = n
        self.assertEqual(set(counts.values()), {5}, counts)

    def test_pts_not_available_documented(self):
        """OpenCV не даёт PTS: выравнивание по frame index — рабочее допущение."""
        import cv2
        cap = cv2.VideoCapture(str(self.ds.cameras[0].video))
        try:
            self.assertFalse(hasattr(cap, "get_pts"))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
        finally:
            cap.release()
        self.assertAlmostEqual(fps, 30.0, places=3)


class TestFrameCountMismatch(unittest.TestCase):
    """Общая область кадров — 0..1000; лишняя строка CSV 1001 не вызывает off-by-one."""

    @classmethod
    def setUpClass(cls):
        cls.ds = TruckDataset.discover()
        cls.report = cls.ds.mismatch_report()

    def test_common_range(self):
        self.assertEqual(self.report["common_range"], [0, 1000])
        self.assertEqual(self.report["common_frames"], 1001)

    def test_extra_csv_rows(self):
        for name, info in self.report["per_camera"].items():
            self.assertEqual(info["video_frames"], 1001, name)
            self.assertEqual(info["video_last_index"], 1000, name)
            self.assertEqual(info["csv_frames"], 1002, name)
            self.assertEqual(info["csv_rows_without_video"], 1, name)
            self.assertEqual(info["csv_last"], 1001, name)

    def test_open_sources_respect_range(self):
        from multiview3d.truck_dataset import TruckVideoSource
        src = TruckVideoSource(self.ds.cameras[0], start=1000, end=1000, fps=self.ds.fps)
        try:
            item = src.read()
            self.assertIsNotNone(item)
            self.assertAlmostEqual(item[0], 1000 / 30, places=9)
            self.assertIsNone(src.read())
        finally:
            src.close()


if __name__ == "__main__":
    unittest.main()
