# multiview3d — восстановление 3D-траекторий по нескольким камерам

Проект восстанавливает координаты и траектории объектов по видеозаписям с нескольких калиброванных камер. Основной набор данных — «Пеленга»: пять камер и 1001 кадр. Геометрия и трекинг также проверяются на синтетических данных.

> На наборе «Пеленга» финальная офлайн-конфигурация показывает MAE 1.98 м и
> покрытие 82.3 %. На отложенных кадрах 700–1000 MAE составляет 1.98 м при
> покрытии 67.4 %. Базовая модель YOLOv8x показала MAE 4.28 м и покрытие 61.3 %.
> Подробности и ограничения приведены в [docs/RESULTS.md](docs/RESULTS.md).
>
> Быстрый старт: [docs/QUICKSTART.md](docs/QUICKSTART.md). Данные scene2:
> [docs/SCENE2.md](docs/SCENE2.md).

## Содержание

- [Быстрый старт](#быстрый-старт)
- [Возможности](#возможности)
- [Архитектура](#архитектура)
- [Этапы разработки](#этапы-разработки)
- [Результаты](#результаты)
- [Ограничения](#ограничения)
- [Структура репозитория](#структура-репозитория)
- [Документация](#документация)

## Быстрый старт

Окружение: Windows, Python 3.14 (`py`), зависимости из `requirements.txt`.
Установка и все флаги — в [docs/QUICKSTART.md](docs/QUICKSTART.md).

```powershell
py -m pip install -r requirements.txt

# единая команда проекта (из корня репозитория)
pecstorm --help
pecstorm launch                 # веб-пульт: http://127.0.0.1:8000/
pecstorm launch --stop
pecstorm test                   # запуск unit-тестов

# проверка ядра и тестов (~5 с)
py tools/smoke_check.py
py -m unittest discover -s tests          # запуск всех unit-тестов

# полный офлайн-цикл на «Пеленге» (детекция уже посчитана в results/)
py apps/import_truck_dataset.py
py apps/detect_truck.py --start 0 --end 1000 --step 1 `
    --model yolov8x.pt --conf 0.25 --imgsz 960
py tools/anchor_fit_views.py --detections out/truck/detections.csv --max-reprojection-px 50
py apps/reconstruct_truck.py --detections out/truck/detections.csv --max-reprojection-px 50
py apps/evaluate_truck.py --estimates out/truck/estimates.csv
py tools/make_report.py

# веб-пульт с трекингом в реальном времени (по умолчанию v4b)
.\.venv-rocm\Scripts\python.exe apps\dashboard.py `
    --model runs\detect\out\train\scene_v4b_ft\weights\best.pt `
    --device 0 --imgsz 960 --preview-scale 0.5 --port 8000
# открыть http://127.0.0.1:8000/
```

Готовые артефакты прогона (детекции, оценки, метрики, графики) лежат в
[`results/`](results/) — их не нужно пересчитывать, чтобы посмотреть числа.

> Примечание: команды выше — базовый цикл на одной модели (`yolov8x`). Финальные
> числа (MAE 1.98 м / покрытие 82.3 %) получены ансамблем из трёх дообученных
> моделей с якорями по видам и азимуту; полный рецепт — `docs/RESULTS.md` §8d
> и `tools/merge_detections.py` + `tools/run_finetuned_eval.py`.

## Возможности

| Возможность | Реализация | Результат |
|---|---|---|
| Детекция YOLO на 5 камерах (CPU, ONNX+DirectML, ROCm GPU) | `apps/detect_truck.py` | 5005 камеро-кадров: 53 мин CPU / 3.5 мин DML / 1 мин GPU |
| Слияние видов (эпиполярное или single-target), триангуляция + LM | `multiview3d/fusion.py` | Реализовано |
| Трекинг Калмана, RTS-сглаживание, статусы MEASURED/PREDICTED_ONLY | `fusion.py`, `pipeline.py` | Реализовано |
| Якоря: постоянный 3D, 2D по камерам, по наборам видов, по азимуту | `tools/anchor_fit_*.py` | Проверено; два варианта отвергнуты, см. RESULTS §5 |
| Оценка MAE/RMSE/P95/P99 + покрытие по статусам | `apps/evaluate_truck.py` | Реализовано |
| Графики «эталон vs оценка», траектория, покрытие, сравнение конфигураций | `tools/plot_components.py`, `make_report.py`, `make_comparison_charts.py` | ✅ |
| Видео с наложением трекинга | `tools/render_tracking_video.py` | ✅ 5 MP4 + план X–Y + запись пульта |
| Веб-пульт: 5 MJPEG + план X–Y + эталон, пауза, conf ±, статистика | `apps/dashboard.py` | ✅ 9.2–9.5 fps (v4b; v1 — 10.5–12) |
| Дообучение на псевдо-разметке (GT + 3D-модель) | `tools/make_pseudo_labels.py`, `train_truck_detector.py` | Обучение выполнено; MAE одиночной модели — 1.55 м |
| Синтетика с критерием приёмки (2 трека, ≤30 мм) | `apps/sim_dataset.py` | Ошибка 10.1 мм |

## Архитектура

### Поток данных (truck-workflow)

```
scene1/zadania/                     (5 MP4 1920×1080 + camera CSV + GT CSV)
        │
        ├─ TruckDataset.discover  ──►  datasets/truck/dataset_manifest.json (sha256, допущения)
        │        │
        │        ├─ CameraStateProvider: поза камеры на КАЖДЫЙ кадр (cam5 вращается)
        │        └─ GT: pivot актора, битые ячейки 402/691 исключаются
        ▼
TruckVideoSource ──► Detector (YOLOv8 / ONNX-DML)
        │                    │
        │                    ▼
        │            Detection2D (bbox, score, класс) ──► out/truck/detections*.csv
        ▼
MultiViewPipeline.step(frame):
    FusionConfig (single_target, max_reproj=50 px, gate=10σ)
        ├─ триангуляция по видам + LM-уточнение
        ├─ якорь по набору видов (anchor_offset_views)  ← постоянный 3D-сдвиг
        └─ MultiViewTracker: ассоциация по махаланибису + Калман (CV)
        ▼
после трекинга: азимутальный якорь (anchor_azimuth)
    поправка по углу «камера→объект» минус курс объекта (курс — из соседних точек трека)
        ▼
estimates.csv / .json (поля: status, method, views, confidence)
        ▼
evaluate_truck: MAE/RMSE/P95/P99 по MEASURED + покрытие по статусам
```

**Положение центра bbox не совпадает с GT-pivot.** Центр bbox (середина
кузова) и pivot актора расходятся на 57–229 px по камерам, поэтому вводится
калибруемая поправка. Она зависит от набора видов и от ракурса — это и дало
основной прирост точности.

### Модули

| Файл | Назначение |
|---|---|
| `multiview3d/types.py` | `CameraCalibration`, `Detection2D`, `TrackPoint`, `Track` |
| `camera.py` | проекция/обратные лучи, DLT-триангуляция, LM-уточнение, эпиполярные расстояния |
| `calibration.py` | калибровка по шахматной доске, `solvePnP`, bundle adjustment, JSON |
| `detect.py` | `YoloDetector` (ultralytics), `YoloOnnxDetector` (ONNX, DirectML), `ColorBlobDetector`, `OracleDetector` |
| `fusion.py` | сопоставление видов, триангуляция, `MultiViewTracker` (Калман + гейт), якоря |
| `anchor_azimuth.py` | азимутальная поправка: ряд Фурье по углу «камера→объект − курс» |
| `kalman.py` | 6D CV-фильтр, махаланобисов гейт, `rts_smooth` |
| `pipeline.py` | оркестрация, `PipelineConfig`, офлайн/реалтайм, история состояний |
| `metrics.py` | ошибки в мм, ID-switch, полнота; `evaluate_truck` — MAE/P95 + покрытие |
| `visualize.py` | 3D-графики, наложение на кадр, `plot_components_vs_time` |
| `capture.py`, `sources.py` | `FrameReader`, `LatestFrameBuffer`, `DetectingFrameSource` |
| `truck_dataset.py` | датасет «Пеленга»: discover, manifest, GT, `TruckVideoSource` |
| `camera_provider.py` | поза камеры по номеру кадра (статика cam1–4, вращение cam5) |
| `unreal_camera.py` | импорт CSV Unreal (CP1251), единицы/оси, sidecar-репары GT |
| `truck_pipeline.py` | стадии: детекция → CSV → реконструкция → экспорт оценок |

### Приложения и инструменты

| Команда | Что делает |
|---|---|
| `apps/import_truck_dataset.py` | инвентаризация, manifest, проверка кадров/CSV/GT |
| `apps/detect_truck.py` | детекция (`.pt` или `.onnx`, `--provider dml`, `--tta`) |
| `apps/reconstruct_truck.py` | слияние + трекинг + якоря → `estimates.csv/.json` |
| `apps/evaluate_truck.py` | MAE/RMSE/P95/P99 + покрытие, по кадрам и по подмножествам видов |
| `apps/visualize_truck.py` | проекции оценки/GT на кадры камер |
| `apps/dashboard.py` | веб-пульт: MJPEG-потоки, пауза, conf ±, `/api/stats` |
| `tools/anchor_fit_views.py` | калибровка 3D-сдвига по наборам видов + CV |
| `tools/anchor_fit_azimuth.py` | калибровка поправки по азимуту (ракурсу) |
| `tools/make_pseudo_labels.py` | псевдо-разметка из GT + 3D-модели → YOLO-датасет |
| `tools/train_truck_detector.py` | обучение/дообучение детектора (GPU/CPU) |
| `tools/run_finetuned_eval.py` | полный цикл оценки модели: детекция → якоря → 3D → метрики |
| `tools/merge_detections.py` | ансамбль моделей (объединение боксов по IoU) |
| `tools/make_comparison_charts.py` | сравнительные графики всех конфигураций |
| `tools/render_tracking_video.py` | MP4 в стиле пульта: путь, прогноз, план X–Y |
| `tools/make_report.py`, `plot_components.py` | сводка и графики «эталон vs оценка» |
| `experiments/*.py` | видимость, проекция bbox↔pivot, свип порогов, робастность, бенчмарк |

## Этапы разработки

1. **Аудит данных.** Разобраны 5 MP4 (1920×1080, 30 fps, кадры 0..1000), 5 CSV
   камер (Unreal, CP1251) и GT (1000 строк). Найдены и исключены битые ячейки
   Excel (кадры 402 и 691), исходные файлы не изменялись; manifest с sha256.
2. **Геометрия.** Позы камер читаются **на каждый кадр** (cam5 вращается),
   статичные cam1–4 кэшируются. Проверено, что GT-пивот проецируется в кадр
   (видимость ≥2 камер в 97 % кадров).
3. **Детекция.** ML-детектор YOLOv8 (классы `truck/car/bus/train`), сравнение
   поколений: `yolo26x` на наших данных не лучше `yolov8x` (30.5 % против 31.4 %
   detection rate), поэтому остались на v8. Для скорости сделан путь
   ONNX + DirectML (AMD RX 7900 XT): полный прогон 209 с вместо 3200 с на CPU
   при паритете боксов (медиана IoU 0.997).
4. **Главная проблема — якорь.** Измерено расхождение «центр bbox ↔ проекция
   GT-пивота»: медиана 140 px (57–229 px по камерам). Введены калибровки:
   постоянный 3D-сдвиг (отвергнут: не переносится на камеру без данных),
   2D-сдвиг по камерам (отвергнут: на holdout хуже), **3D-сдвиг по наборам
   видов** (принят) и **азимутальная поправка** (принята: MAE 2.02 → 1.48 м).
5. **Трекинг.** Найдено, что при `gate=3σ` трек пересоздавался почти каждый
   второй кадр (486 треков на 780 точек, 48 % нулевых скоростей). Свип показал
   `gate=10σ`: фрагментация падает до 49 треков, прогнозы точнее (5.35 → 4.05 м),
   MAE измерений не меняется.
6. **Дообучение.** Из GT и 3D-модели `CargoTruck.fbx` сгенерирована псевдо-разметка
   (3077 боксов) — подгонка модели к детекциям дала IoU 0.64 (cam1 0.91).
   На ней обучены модели v1/v2/v4/v4b (ROCm GPU: 15–55 мин на прогон).
   Итог — ансамбль из трёх моделей с якорями по видам и азимуту.
7. **Проверки.** Каждый шаг проверялся на отложенных кадрах 700..1000 и
   parity-CV (чётные/нечётные), а не только in-sample. Отрицательные результаты
   (общий 3D-сдвиг, 2D по камерам, hard-negative, покадровое уточнение меток, TTA)
   зафиксированы в `docs/RESULTS.md` — чтобы не выдавать их за успех.
8. **Приложение.** Веб-пульт на стандартной библиотеке: 5 MJPEG-потоков с
   боксами/3D-маркером/HUD, отдельная панель плана X–Y, сглаженный путь и
   прогноз, пауза, изменение conf, JSON-статистика.

## Результаты

Финальная конфигурация: **v1 (yolov8s) + v2 (yolov8m) + v4b (fine-tune) + якоря
по видам + азимутальный якорь**.

| метрика | база (yolov8x, COCO) | финал (v1+v2+v4b) |
|---|---|---|
| MAE по MEASURED | 4.28 м | **1.98 м** |
| медиана ошибки | 2.91 м | 1.42 м |
| покрытие кадров | 61.3 % | **82.3 %** |
| MAE на holdout 700..1000 | — | **1.98 м** |
| покрытие на holdout | — | **67.4 %** |
| recall-прокси (пивот в bbox) | 0.377 | **0.676** |
| precision-прокси | 0.775 | 0.790 |

Для сравнения: вариант «точность прежде всего» (`v1+v2+v4`) даёт MAE 1.55 м
(holdout 1.61), но покрытие 80.8 % / 59.8 %. Потолок при идеальных боксах,
измеренный «оракульным» детектором, — 95.5 % покрытия при MAE 1.29 м.

Полные таблицы, методика и результаты экспериментов — [docs/RESULTS.md](docs/RESULTS.md).
Сравнительные графики — `results/truck/report_compare/`.
График сравнения с эталоном — `results/truck/report_final/comparison_vs_gt.png`
(слева траектория X–Y против GT, справа ошибка по кадрам).

MAE 1.98 м рассчитана только по кадрам с измерением (82.3 % кадров).
На отложенных кадрах MAE также составляет 1.98 м, покрытие — 67.4 %.
Калибровка якорей использует GT всего клипа; результаты parity-CV и holdout
приведены отдельно.

## Ограничения

* Метрическая точность ограничена расхождением «центр bbox ↔ pivot»: даже с
  азимутальной поправкой остаётся ~1.4 м медианы; идеально ровной линии на
  графике не будет без 3D-модели на рантайме.
* Покрытие — 82.3 %. Recall детектора составляет 0.62; для покрытия 90 % нужен
  recall около 0.9. При идеальных боксах расчётный максимум — 95.5 %.
* Все числа получены на одном клипе (0..1000). На скрытом наборе другой сцены
  выигрыш будет меньше; численный target организаторами не задан (вопрос №10).
* Единицы мира не подтверждены: подгонка 3D-модели даёт масштаб ≈3.06, то есть
  «метр» датасета может быть не физическим метром (вопросы №4/№5).
* Синхронность по номеру кадра не подтверждена PTS (вопрос №6).
* В реальном времени — 9.2–9.5 fps на 5 камер (одна модель **v4b**); ансамбль
  из трёх моделей (82.3 % / 1.98 м) только для офлайна. Пульт на v4b даёт
  покрытие заметно выше, чем прежний v1, но 30 fps не держит.

## Структура репозитория

```
multiview3d/          библиотека (ядро + truck-workflow)
apps/                 CLI: import/detect/reconstruct/evaluate/visualize/dashboard
config/truck.json     конфиг truck-workflow
datasets/truck/       manifest, калибровки якорей, sidecar-репары GT
results/truck/        зафиксированные артефакты прогонов: детекции, метрики, графики
docs/                 описание проекта, QUICKSTART, RESULTS, DEFENSE_QA, TRUCK_DATASET, DETECTION, OPEN_QUESTIONS
experiments/          видимость, проекция, свипы, робастность, бенчмарк
tools/                калибровки, псевдо-разметка, обучение, отчёты, видео
models/               3D-модель грузовика для экспериментов
scene1/               исходные видео и CSV набора «Пеленга»
presentation/         HTML-версия презентации
pecstorm.py           единая командная строка проекта
tests/                модульные и интеграционные тесты
requirements.txt      проверенные версии пакетов
HANDOFF.md            текущее состояние работ и оставшиеся задачи
```

## Документация

| Документ | О чём |
|---|---|
| [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md) | назначение проекта, структура и ограничения |
| [docs/QUICKSTART.md](docs/QUICKSTART.md) | команды установки и запуска |
| [docs/RESULTS.md](docs/RESULTS.md) | метрики и результаты экспериментов |
| [docs/DEFENSE_QA.md](docs/DEFENSE_QA.md) | вопросы и ответы по проекту |
| [docs/DEFENSE_QUESTIONS.md](docs/DEFENSE_QUESTIONS.md) | 88 вопросов без ответов — для тренировки |
| [docs/SCENE2.md](docs/SCENE2.md) | задание 2: 9 камер, 3D-координаты грузовика, CSV на 1932 кадра |
| [docs/TRUCK_DATASET.md](docs/TRUCK_DATASET.md) | формат датасета, конверсия координат, ограничения |
| [docs/DETECTION.md](docs/DETECTION.md) | детектор: модель, пороги, замеры |
| [docs/OPEN_QUESTIONS.md](docs/OPEN_QUESTIONS.md) | 15 вопросов организаторам (ответов нет) |
| [HANDOFF.md](HANDOFF.md) | текущее состояние разработки и оставшиеся задачи |

## Лицензия и авторство

Не заданы. Репозиторий создан для хакатона; файл лицензии отсутствует.
