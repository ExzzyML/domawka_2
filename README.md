# Home Credit Default Risk: прогноз дефолта без базы данных

Учебный проект: предсказываем вероятность того, что клиент не вернёт кредит (`TARGET = 1`), по данным соревнования Kaggle [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk). Метрика: **ROC-AUC** на вероятностях. Всё работает на файлах CSV, без базы данных.

## Результат

| Версия | valid ROC-AUC | train ROC-AUC | Kaggle public / private |
|---|---|---|---|
| LogReg (baseline) | 0.7376 | – | – |
| CatBoost baseline | 0.7511 | 0.7641 | 0.73829 / 0.72939 |
| + отношения (ratios) | 0.7600 | 0.7719 | – |
| + агрегаты истории (bureau, previous, installments) | 0.7665 | 0.7808 | 0.76872 / 0.75611 |
| + 5 собственных признаков | 0.7667 | 0.7812 | – |
| После отбора признаков (23 колонки) | 0.7664 | 0.7807 | – |
| **После подбора параметров (финал)** | **0.7675** | 0.7927 | 0.76829 / 0.75703 |

Главный прирост дали новые признаки: на valid +0.0154, на Kaggle public около +0.03. Отбор признаков и подбор гиперпараметров дали разницу в пределах шума (около 0.001). Финальная модель выбрана по valid, а не по лидерборду Kaggle.

Проверка на Kaggle (public / private):

| Baseline | + признаки | Финальная модель |
|---|---|---|
| ![baseline](docs/kaggle_baseline.png) | ![признаки](docs/kaggle_features.png) | ![финал](docs/kaggle_tuned.png) |

Сравнение запусков в MLflow:

![MLflow: сравнение запусков](docs/mlflow_compare.png)

Лучший запуск `catboost_tuned` (параметры и метрики, затем артефакты):

![MLflow: лучший запуск](docs/mlflow_best_run.png)

![MLflow: артефакты лучшего запуска](docs/mlflow_best_run_artifacts.png)

Таблица подбора гиперпараметров (random search, 3-fold CV): [docs/tuning_trials.csv](docs/tuning_trials.csv).

## Структура проекта

```
notebooks/
  1_eda.ipynb              # разведочный анализ данных
  2_baseline.ipynb         # split, препроцессор, LogReg и CatBoost, MLflow, первый сабмит
  3_feature_engineering.ipynb  # отношения, агрегаты из bureau/previous/installments, свои признаки
  4_model_selection.ipynb  # важность признаков, PSI, отбор, подбор параметров, сравнение в MLflow
src/domawka_2/
  config.py                # пути, список колонок, RANDOM_STATE = 42
  preprocessing.py         # CreditPreprocessor (fit на train, transform на любых данных)
  features.py              # признаки и агрегаты из связанных таблиц
  modeling.py              # обучение CatBoost
  drift.py                 # PSI (сравнение распределений train и test)
  tracking.py              # логирование запусков в MLflow
  submission.py            # создание и проверка файла для Kaggle
docs/                      # скриншоты и таблица подбора параметров
data/                      # CSV Kaggle (не хранится в git)
submissions/               # файлы для отправки на Kaggle (не хранится в git)
```

## Как воспроизвести

1. Установить окружение:
   ```powershell
   uv sync
   ```
2. Скачать данные: вступить в соревнование Home Credit Default Risk на Kaggle (Join Competition), скачать архив с данными и распаковать CSV в папку `data/`. Нужны `application_train.csv`, `application_test.csv`, `bureau.csv`, `previous_application.csv`, `installments_payments.csv`, `sample_submission.csv`.
3. Запустить сервер MLflow (отдельное окно терминала):
   ```powershell
   uv run mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
   ```
4. Открыть ноутбуки в VS Code с ядром из `.venv` и выполнять по порядку: `1_eda`, `2_baseline`, `3_feature_engineering`, `4_model_selection`. Интерфейс MLflow: `http://127.0.0.1:5000`.

Повторный запуск ячеек с логированием создаёт новые запуски в MLflow. Агрегаты по истории кэшируются в `data/features_cache.pkl`; если меняется код признаков, файл нужно удалить.

## Как устроено

- **Нет утечки.** Препроцессор обучается только на train: медианы, границы выбросов и список категорий считаются по train и применяются к valid и test. Внутри кросс-валидации препроцессор переобучается на каждом фолде.
- **Метрика.** ROC-AUC считается по вероятностям, а не по классам. Дефолтов около 8%, поэтому accuracy здесь бессмысленна.
- **Аномалия `DAYS_EMPLOYED = 365243`** заменяется на пропуск, добавляется флаг аномалии.
- **Признаки.** Отношения (долг к доходу, платёж к кредиту и т. п.), агрегаты по бюро кредитных историй, предыдущим заявкам и платежам, флаги отсутствия истории. Деление защищено: ноль в знаменателе даёт пропуск.
- **Отбор признаков.** Встроенная и перестановочная важность, PSI между train и test. Удалены 13 признаков, оставлено 23.
- **Подбор параметров.** Random search на StratifiedKFold внутри train (test и valid не используются).

## Полезные и бесполезные признаки

- **Полезные.** Пять из восьми самых важных признаков построены нами: `EXT_SOURCE_MEAN` (падение AUC при перемешивании 0.047, с большим отрывом), `CREDIT_TERM`, `CREDIT_GOODS_RATIO`, `INST_PAY_RATIO_MEAN`, `PREV_APPROVED_SHARE`.
- **Бесполезные.** 13 удалённых: все признаки на основе дохода (`AMT_INCOME_TOTAL`, `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `INCOME_PER_CHILD`), флаги и счётчики наличия истории (`HAS_BUREAU`, `HAS_PREV`, `HAS_INST`, `PREV_CNT`), слабые исходные колонки (`NAME_CONTRACT_TYPE`, `CNT_CHILDREN`, `FLAG_OWN_REALTY`), `EMPLOYED_TO_AGE` и флаг аномалии `DAYS_EMPLOYED_ANOM`. Качество при их удалении не изменилось.
- **Оговорка.** Высокая важность не гарантирует прироста: `EXT_SOURCE_MEAN` сильнейший, но дублирует исходные `EXT_SOURCE_*`, поэтому все собственные признаки вместе добавили всего +0.0002 AUC.

## Ограничения

- Между train и test есть сдвиг: в test почти только кассовые кредиты (около 99%) и нет длинных сроков. Поэтому оценка на valid не равна оценке на Kaggle.
- Разница между версиями на valid (0.0003–0.001) сопоставима с шумом разбиения.
- Подбор параметров проверил только 6 конфигураций.
- Использованы не все таблицы (кредитные карты и POS-балансы не входят в признаки).
- В MLflow препроцессор (`preprocessor/preprocessor.joblib`) сохранён только для финальной модели `catboost_tuned`. Чтобы получить предсказание из исходных таблиц, нужно: собрать признаки функцией `build_features`, преобразовать их этим препроцессором и подать в модель.

## Идеи для улучшения

- Добавить агрегаты по `credit_card_balance` и `POS_CASH_balance`, а также срезы по последним N заявкам и платежам.
- Целевое кодирование и сопоставление клиентов по `EXT_SOURCE`.
- Ансамбль CatBoost, LightGBM и XGBoost.
- Адверсариальная валидация (модель, различающая train и test) для борьбы со сдвигом.
- Более широкий подбор параметров (Optuna) на 5-fold CV.

### Лучший запуск

Лучший run по `valid_roc_auc`: **`catboost_tuned`** (valid ROC-AUC 0.7675; параметры: depth 6, learning_rate 0.08, l2_leaf_reg 1; 23 признака после отбора; Kaggle public 0.76829, private 0.75703).

![Лучший запуск в MLflow](../docs/mlflow_best_run.png)

![Артефакты лучшего запуска](../docs/mlflow_best_run_artifacts.png)