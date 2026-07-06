# RSSM + CLIP planning

Демо-проект по управлению агентом в небольшой визуальной среде с помощью
нейронной модели мира и VLM-оценки будущих состояний. Задача агента - подобрать
желтый ключ и затем попасть на зеленую цель.

## Архитектура

- **Среда:** MiniGrid-подобная сетка 5x5 с RGB-наблюдениями.
- **World model:** categorical RSSM с CNN-энкодером, GRU-состоянием,
  стохастическим категориальным латентом, prior/posterior, decoder-ами
  изображения, награды и continuation.
- **VLM scorer:** замороженная модель `openai/clip-vit-base-patch32`.
  Для фиксированной среды используются CLIP-прототипы допустимых кадров с
  упорядоченной оценкой прогресса к текстовой цели.
- **Планирование:** random-shooting MPC по imagined rollouts с выполнением
  первого действия и повторным планированием после нового наблюдения.

Во время imagined rollout используется prior RSSM. Для VLM-оценки латентное
состояние декодируется в семантическое состояние и рендерится в RGB-кадр.

## Сравниваемые методы

1. `Random` - случайные действия.
2. `RSSM planning` - MPC по награде, предсказанной моделью мира.
3. `RSSM + CLIP` - MPC с CLIP-based оценкой будущих кадров.

## Результаты

Эксперимент проведен на seed `7`, `17`, `27`, по 10 эпизодов на каждый seed.

| Метод | Success rate |
|---|---:|
| Random | `0.067 +/- 0.047` |
| RSSM planning | `0.000 +/- 0.000` |
| RSSM + CLIP | `1.000 +/- 0.000` |

Multi-step метрики модели мира:

- exact state accuracy: `0.972`;
- position accuracy: `0.986`;
- key-state accuracy: `1.000`;
- reward MAE: `0.034`.

## Запуск в Google Colab

Откройте `run_in_colab.ipynb`, выполните все ячейки и загрузите ZIP-архив
проекта. В репозитории уже находятся обученный checkpoint RSSM и набор данных,
поэтому для воспроизведения основного эксперимента переобучение не требуется.

Первый запуск скачивает веса CLIP. По завершении создаются таблицы результатов,
графики, GIF и `outputs/report.pdf`.

## Локальный запуск

```bash
python -m pip install -r requirements.txt
python scripts/smoke_test.py
python scripts/run_experiment.py \
  --scorer clip \
  --seeds 7 17 27 \
  --episodes 10 \
  --horizon 6 \
  --candidates 4096
python scripts/make_report.py
```

## Переобучение RSSM

```bash
python scripts/collect_data.py --episodes 500 --horizon 12
python scripts/train_world_model.py \
  --epochs 12 \
  --pretrain-epochs 5 \
  --learning-rate 0.001 \
  --batch-size 32
```

## Структура проекта

- `src/wm_vlm_grid/` - среда, RSSM, scorer и planner;
- `scripts/` - сбор данных, обучение, эксперимент и генерация отчета;
- `checkpoints/` - обученный checkpoint RSSM;
- `data/` - набор траекторий;
- `outputs/` - результаты, визуализации и PDF-отчет;
- `tests/` - базовые тесты среды и checkpoint-а.

## Ограничения

CLIP-прототипы построены для фиксированной карты, поэтому эксперимент не
проверяет zero-shot перенос на новые конфигурации. Следующие шаги - CEM,
обучение на нескольких картах и сравнение CLIP с SigLIP или BLIP.
# t_masters
