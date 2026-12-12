# MindMonitor — исследовательский модуль анализа настроения

Этот репозиторий содержит программу подготовки данных, обучения и проверки моделей для выявления результата PHQ-9 ≥ 10 по датированным самооценкам настроения. Это исследовательский прототип. Он не подключён к приложению MindMonitor и не предназначен для постановки диагноза или отправки пользователям уведомлений.

## Проверенный эксперимент на Moodpath

Открытый набор Moodpath: Burchert et al. (2019), [Zenodo DOI 10.5281/zenodo.3384860](https://doi.org/10.5281/zenodo.3384860), CC BY 4.0. Скачайте исходный CSV и сохраните его как `research/moodpath_data/source.csv`. Ожидаемая контрольная сумма SHA-256 указана в [`research/moodpath_data/README.md`](research/moodpath_data/README.md) и в [`research/moodpath_model/report.json`](research/moodpath_model/report.json). Исходный CSV и подготовленные строки участников в репозиторий не входят.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r research/requirements.txt
.venv/bin/python research/train_moodpath.py research/moodpath_data/source.csv research/moodpath_model
```

Скрипт формирует `examples.csv`, `report.json` и два конвейера `joblib`. Ранее полученные агрегированный отчёт и модели включены в репозиторий для сверки результатов. В тесте из 17 участников обе модели подали сигнал всем, включая четырёх участников с PHQ-9 ниже 10. Чувствительность составила 1,00, специфичность 0,00. Высокие значения ROC AUC относятся к ранжированию на этой небольшой группе и не подтверждают пригодность порога для приложения.

PHQ-9 охватывает тот же двухнедельный период, что и отметки настроения в Moodpath. Эксперимент проверяет связь с результатом опросника за наблюдавшийся период, а не прогноз на следующие две недели. Шкала настроения Moodpath 0–4 не признана эквивалентной шкале MindMonitor 1–5.

## Протокол для будущих данных MindMonitor

[`research/PROTOCOL.md`](research/PROTOCOL.md) описывает отдельный перспективный эксперимент на датированных отметках настроения, энергии и напряжения с последующим PHQ-9. Файлы `prepare.py` и `evaluate.py` реализуют подготовку примеров и проверку базовых моделей по этому протоколу. Данных участников MindMonitor для обучения и проверки в репозитории нет.

```sh
.venv/bin/python research/prepare.py diary.csv phq9.csv examples.csv
.venv/bin/python research/evaluate.py examples.csv report.json
.venv/bin/python -m unittest discover -s research -p 'test_*.py'
```

