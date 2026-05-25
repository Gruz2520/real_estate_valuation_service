# Real Estate Valuation Service

Учебный MVP-сервис автоматизированной оценки стоимости жилой недвижимости с использованием методов машинного обучения.

## Цель проекта

Проект демонстрирует полный цикл ML-разработки для внутренней предварительной оценки недвижимости:

- генерация и анализ демонстрационного датасета;
- предобработка признаков и обучение нескольких регрессионных моделей;
- расчет MAE, RMSE, MAPE и R2;
- сохранение лучшей модели как sklearn pipeline;
- REST API на FastAPI;
- простой пользовательский интерфейс на Streamlit.

Целевой ориентир качества: `MAPE <= 15%` на тестовой выборке. Метрика не подделывается: фактическое значение сохраняется в `reports/model_metrics.json`.

## Структура проекта

```text
real_estate_valuation_service/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   │   └── real_estate_sample.csv
│   └── processed/
├── models/
│   └── real_estate_model.joblib
├── reports/
│   ├── eda_summary.md
│   └── model_metrics.json
├── src/
│   ├── config.py
│   ├── data_generation.py
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── train_model.py
│   ├── predict.py
│   └── schemas.py
├── app/
│   ├── api.py
│   └── streamlit_app.py
└── tests/
    ├── test_preprocessing.py
    ├── test_prediction.py
    └── test_api.py
```

## Данные

Если файл `data/raw/real_estate_sample.csv` отсутствует, команда генерации создает синтетический демонстрационный датасет минимум на 5000 объектов.

Поля датасета:

- город, район, тип объекта;
- комнаты, общая/жилая/кухонная площадь;
- этаж, этажность, год постройки;
- ремонт, балкон, лифт;
- расстояние до метро и центра;
- широта, долгота;
- целевая переменная `price`.

Цена в синтетических данных зависит от площади, города, района, близости к метро и центру, года постройки, ремонта, этажа, типа объекта и случайного шума.

## Модель

В обучении сравниваются:

- `Ridge` как baseline;
- `RandomForestRegressor`;
- `GradientBoostingRegressor`.

Предобработка реализована через `ColumnTransformer`:

- числовые признаки: `SimpleImputer` + `StandardScaler`;
- категориальные признаки: `SimpleImputer` + `OneHotEncoder`.

Лучшая модель выбирается по минимальному MAPE и сохраняется целиком как pipeline в `models/real_estate_model.joblib`.

## Метрики качества

После обучения метрики сохраняются в `reports/model_metrics.json`.

Основные метрики:

- MAE;
- RMSE;
- MAPE;
- R2.

Текущий результат на сгенерированном демонстрационном датасете:

- лучшая модель: `GradientBoostingRegressor`;
- MAE: около `1 489 446` RUB;
- RMSE: около `2 335 975` RUB;
- MAPE: `0.0744`, то есть около `7.44%`;
- R2: `0.9729`;
- целевой уровень `MAPE <= 15%` достигнут.

Фактические значения зависят от сгенерированного датасета и версии библиотек. Если целевой уровень достигнут, скрипт выводит:

```text
Целевой уровень точности достигнут: MAPE <= 15%
```

## Установка

```bash
pip install -r requirements.txt
```

## Запуск генерации данных

```bash
python -m src.data_generation
```

## Запуск EDA

```bash
python -m src.eda
```

Отчет сохраняется в `reports/eda_summary.md`, графики сохраняются в `reports/`.

## Обучение модели

```bash
python -m src.train_model
```

Результаты:

- модель: `models/real_estate_model.joblib`;
- метрики: `reports/model_metrics.json`.

## Запуск API

```bash
uvicorn app.api:app --reload
```

Документация FastAPI будет доступна по адресу:

```text
http://127.0.0.1:8000/docs
```

## Запуск Streamlit-интерфейса

```bash
streamlit run app/streamlit_app.py
```

## Пример запроса к API

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "city": "Moscow",
    "district": "West",
    "property_type": "apartment",
    "rooms": 2,
    "total_area": 54.0,
    "living_area": 34.0,
    "kitchen_area": 9.0,
    "floor": 7,
    "total_floors": 16,
    "building_year": 2014,
    "renovation": "euro",
    "has_balcony": true,
    "has_elevator": true,
    "distance_to_metro_min": 8.0,
    "distance_to_center_km": 9.5,
    "latitude": 55.75,
    "longitude": 37.55
  }'
```

Пример ответа:

```json
{
  "predicted_price": 14500000,
  "predicted_price_per_sqm": 268519,
  "confidence_note": "Оценка является модельной и предназначена для внутреннего предварительного анализа.",
  "model_version": "v1.0"
}
```

## Тесты

```bash
pytest
```

## Ограничения проекта

- Данные демонстрационные и синтетические, реальные банковские данные не используются.
- Модель не является официальной оценкой недвижимости.
- Результат предназначен для предварительного внутреннего анализа.
- Для промышленного применения нужны реальные исторические данные, мониторинг качества, контроль смещений, безопасность и интеграция с внутренними системами.

## Возможные направления развития

- подключить реальные исторические сделки и витрины данных;
- добавить геопризнаки и внешние справочники инфраструктуры;
- расширить мониторинг качества и дрейфа данных;
- добавить версионирование экспериментов и моделей;
- реализовать авторизацию, аудит запросов и ролевой доступ;
- контейнеризовать сервис и подготовить CI/CD.
