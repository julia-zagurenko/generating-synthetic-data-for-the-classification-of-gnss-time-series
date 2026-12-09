# Воспроизведение эксперимента Attention-GAN для GNSS

`replicate_attention_gan.py` использует все 6 признаков из `GNSS_train.xlsx`, обучает Transformer-энкодер и Attention-WGAN-GP, а затем сравнивает SVM, Random Forest, Logistic Regression и Gradient Boosting. `GPS_Time(s)` и `PRN` рассматриваются как идентификаторы, а `label` — только как целевая переменная; эти три столбца не подаются в модели.

## Устройство эксперимента

- Размеченный набор делится на train и holdout до обучения `StandardScaler` и encoder. Holdout используется только для локальной оценки.
- Есть два независимых варианта обучения, выбираемых `--training-scope`; в обоих используется один и тот же seed для случайного отбора 2 000 LOS и 200 NLOS и для train/holdout-разбиения.
- `full-train`: scaler, Transformer-автоэнкодер и GAN обучаются на всём train-разбиении (holdout исключён). Классификаторы обучаются только на фиксированных случайно выбранных 2 000 LOS и 200 NLOS.
- `fixed-subset`: scaler, encoder, GAN и классификаторы обучаются только на одних и тех же случайно выбранных 2 000 LOS и 200 NLOS; GAN использует 200 NLOS-примеров этой выборки.
- Transformer-автоэнкодер с multi-head attention реконструирует все 16 стандартизованных признаков; функция потерь — MSE. В каждом варианте holdout только преобразуется обученными scaler и encoder, но не используется при их обучении.
- Генератор получает шум и пропускает его через три полносвязных слоя с возрастающей размерностью; результат преобразуется в последовательность 16 токенов, обрабатывается multi-head attention с embedding dimension 256 и 4 головами, затем проецируется в 16 синтетических признаков.
- Критик использует три полносвязных слоя с уменьшающейся размерностью, LeakyReLU(0.2) и multi-head attention с embedding dimension 64 и 4 головами. GAN обучается по WGAN-GP; норма градиента критика ограничивается значением 1.0.
- GAN получает стандартизованные NLOS-признаки и генерирует значения в том же стандартизованном пространстве. В каждом augmented-сценарии к 2 000 LOS и 200 NLOS классификаторов добавляются 800 синтетических NLOS-примеров.
- WGAN-GP требует неограниченного скалярного score критика, поэтому последний слой не использует sigmoid, несмотря на общее описание дискриминатора как бинарного классификатора.
- `paper_vs_local.csv` содержит опубликованные метрики таблиц 1 и 2 и локальные значения для обученных сценариев. Опубликованные значения — ориентир для сравнения, а не гарантия совпадения.

В `GNSS_test.xlsx` отсутствует `label`, поэтому метрики по нему вычислить нельзя. Локальные метрики считаются на стратифицированном holdout из размеченной train-книги; для получения предсказаний на unlabeled test используйте `--predict-unlabeled-test`.

В train workbook 74 085 строк: 29 949 с `label=0` и 44 136 с `label=1`. По умолчанию `label=0` считается NLOS; при необходимости задайте `--nlos-label 1`.

## Запуск

Установка зависимостей:

```powershell
python -m pip install -r requirements-attention-gan.txt
```

Проверка схемы данных без обучения:

```powershell
python replicate_attention_gan.py --inspect-only
```

Полный эксперимент (обучение encoder и GAN; длительный запуск):

```powershell
python replicate_attention_gan.py --mode full --training-scope full-train
```

Второй независимый эксперимент, где все обучающие этапы используют только выборку 2 000/200:

```powershell
python replicate_attention_gan.py --mode full --training-scope fixed-subset
```

Только baseline-сценарий (без обучения GAN):

```powershell
python replicate_attention_gan.py --mode baseline
```

Параметры `--encoder-epochs`, `--gan-steps`, `--batch-size`, `--device`, `--seed` и `--nlos-label` позволяют управлять запуском. `--training-scope` принимает `full-train` или `fixed-subset` (по умолчанию `full-train`). По умолчанию используется CUDA, если она доступна, иначе CPU.

## Файлы результатов

Результаты вариантов не перезаписывают друг друга: по умолчанию они сохраняются в `attention_gan_outputs/full-train/` и `attention_gan_outputs/fixed-subset/`. Если задан `--output-dir`, эти две папки создаются внутри указанного каталога. В каждой папке создаются:

- `local_results.csv` — метрики локального holdout для каждого обученного сценария;
- `paper_vs_local.csv` — метрики статьи и соответствующие локальные значения;
- `run_metadata.json` — seed, число строк/классов, признаки, настройки и разбиение;
- `transformer_encoder.pt` и, для полного запуска, `attention_gan_generator.pt`;
- `GNSS_test_predictions.csv` — только если задан `--predict-unlabeled-test`.

Форматы и названия выходных файлов сохранены. Существующие файлы непосредственно в корне `attention_gan_outputs/` не перезаписываются: их `run_metadata.json` относится к прежнему baseline-запуску только на 6 признаках. Локальная оценка проводится на holdout из train, поскольку отдельная test-книга не содержит разметку; workbook содержит 74 085 train-строк и 36 188 test-строк.

## Визуализация данных и метрик

Скрипт `visualize_gnss_results.py` перед построением графиков масштабирует все 16 признаков через `StandardScaler`; `label`, `GPS_Time(s)` и `PRN` не масштабируются. Доля `label=1` по GPS time показывается на трех отдельных графиках по диапазонам строк Excel: Tsim Sha Tsui (2–10392), Whampo (10393–38144) и Mong Kok (38145–74086). Также строятся корреляции признаков, количество объектов классов, распределения шести признаков с наибольшей абсолютной корреляцией с `label`, состав меток для 10 наиболее частых PRN и PDF с таблицами сравнения paper/local. По умолчанию для таблиц берутся `attention_gan_outputs/full-train/paper_vs_local.csv` и `attention_gan_outputs/fixed-subset/paper_vs_local.csv`.

Запуск из каталога проекта:

```powershell
python visualize_gnss_results.py
```

Только PDF с таблицами, без чтения Excel и построения графиков:

```powershell
python visualize_gnss_results.py --pdf-only
```

В этом режиме файлы `gnss_fig3_paper_vs_local_tables.pdf` и `fig3_paper_vs_local_tables.png` в `attention_gan_outputs/` перезаписываются актуальными данными. PNG показывает все семь метрик для SVM, RF, LR и GB: для baseline и augmented отдельно сравниваются paper и local. Для генерации обоих файлов требуется CSV для fixed-subset, чтение Excel не требуется.

Файлы сохраняются в `attention_gan_outputs/`:

- `gnss_fig1_feature_correlation.png`;
- `gnss_fig2_data_overview.png`;
- `gnss_fig3_paper_vs_local_tables.pdf` — две страницы, по одной таблице для local и fixed subset.
- `fig3_paper_vs_local_tables.png` — сравнение paper/local для baseline и augmented по всем метрикам и классификаторам из fixed-subset.

Можно переопределить пути к данным и outputs параметрами `--train-path`, `--local-results`, `--fixed-results` и `--output-dir`. Числовые признаки коррелируются без `label`, `GPS_Time(s)` и `PRN`; target используется только для графиков распределения и ранжирования связи признаков с меткой.
