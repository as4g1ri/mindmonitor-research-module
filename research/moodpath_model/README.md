# Исследовательская модель Moodpath

Запуск из корня проекта:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r research/requirements.txt
.venv/bin/python research/train_moodpath.py research/moodpath_data/source.csv research/moodpath_model
```

`report.json` содержит правила отбора, разделение, метрики и SHA-256 исходника. Из 185 участников для анализа осталось 84. Файлы `mood_mean_only.joblib` и `mood_three_features.joblib` содержат обученные конвейеры scikit-learn, порядок признаков и порог.

Цель — PHQ-9 ≥ 10 за тот же двухнедельный период, что и отметки настроения. Это не прогноз на следующие две недели и не диагноз. Шкалы настроения Moodpath 0–4 и MindMonitor 1–5 не признаны эквивалентными; модель не подключена к приложению.

На тесте из 17 участников модели дали 13 истинных и 4 ложных сигнала, специфичность равна 0. Результаты не подтверждают готовность модели к пользовательским или клиническим решениям.
