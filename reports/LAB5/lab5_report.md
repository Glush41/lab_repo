# ЛР 5. Вариант 36: CIFAR-100, генератор синтетики

**Номер варианта:** 36
**Номер работы:** 5
**Дата:** 2026-12-07
**Автор:** Владислав Глущенко
**Хеш коммита:** d4684b3b8f95a6cce587a2a8f1c15d9d8eb771cd
**Хеши данных:** см. `hash_manifest.json` (train=735e79..., test=4b6768..., meta=a5d478...)

## Схема настроек (pydantic)
`GeneratorConfig`: data_root, subset_per_class, mode (similar/random), seed, drift_shift, drift_noise, drift_label_flip, output_path.
Невалидный конфиг отклоняется схемой (`test_schema_invalid_mode`, `test_schema_invalid_path`): mode=invalid, output_path без `.npz`.

## Режимы генератора (P2 — изображения)
- **similar**: реальные картинки + пиксельный шум + сдвиг средних + переворот меток. Статистически близки реальным.
- **random**: нормальный шум (среднее 128, std 30), случайные метки. Сильно отличается от реальных.

## Таблица сравнения режимов
| mode | PSI R | PSI G | PSI B | KS R | KS G | KS B | вердикт |
|---|---|---|---|---|---|---|---|
| similar | 0.0005 | 0.0007 | 0.0009 | 0.0106 | 0.0089 | 0.0159 | PSI ≤ 0.1 по 3/3 каналов (100% ≥ 80%) |
| random | 1.7274 | 1.4980 | 2.1298 | 0.2264 | 0.2236 | 0.3279 | PSI ≥ 0.2 по 3/3 каналов |
| drift | 0.3004 | 0.3494 | 0.2894 | 0.1977 | 0.2181 | 0.1985 | PSI ≥ 0.2 по 3/3, дрейф обнаружен |

**Критерий (из файла):**
- similar: PSI или KS не выше 0.1 не менее чем по 80% признаков (3/3 каналов = 100% ≥ 80%) — выполнено.
- random: PSI не ниже 0.2 не менее чем по половине признаков (3/3 каналов) — выполнено.

## Покрытие тестами
`python -m pytest tests/ --cov=.` → **TOTAL 80%** (14 тестов PASSED).
- `generator.py` — 100%
- `metrics.py` — 100%
- `generator_schema.py` — 94%
- `generate.py` — 0% (скрипт, вызывается через `subprocess` в `test_generate_script`; для скрипта покрытие не критично).

`lab5/generator_tests.log` — все тесты зелёные.

## Воспроизводимость
Повтор генерации с тем же зерном даёт тот же хеш: `test_similar_reproducible` — passed.
Хеши выборок:
- similar: `100bbbeb5603fa398b8545503aaebe391a61cda7d972b74af923c52e6ced3724`
- random: `21b22c3e7cec233e6eccd8ce314db0ee89274e8e89e6ea3a951e1c857c62b997`
- drift: `eb26a8db9e8308364a094425116fc44321c488c103b12e493e2f8ff8cbb17cf4`

## Негативные контроли
- Нарушенная воспроизводимость по зерну роняет тест (`test_similar_reproducible`).
- Каждая ручка дрейфа проверена тестом на фактическое изменение распределения (`test_drift_label_flip` — переворот меток, `test_drift_noise_changes` — шум меняет пиксели).
- Плохая конфигурация отклоняется схемой pydantic (`test_schema_invalid_mode`, `test_schema_invalid_path`).

## Артефакты
- `lab5/generator_schema.py` — pydantic-схема.
- `lab5/generator.py` — функции генерации.
- `lab5/metrics.py` — PSI/KS.
- `lab5/generate.py` — главный скрипт.
- `lab5/tests/test_generator.py` — 14 тестов.
- `lab5/synthetic_metrics.csv` — меры отличия (9 строк: 3 режима × 3 канала).
- `lab5/generator_config.json` — конфиги с зерном и ручками (3 режима).
- `lab5/generator_tests.log` — прогон pytest с покрытием.
- `lab5/synthetic_similar.npz`, `_random.npz`, `_drift.npz` — выборки (в `.gitignore`, хеши в отчёте).

## Выводы
1. similar: PSI = 0.0005–0.0009, KS = 0.009–0.016, ≤ 0.1 по 3/3 каналам — соответствует критерию.
2. random: PSI = 1.50–2.13, ≥ 0.2 по 3/3 каналам — соответствует критерию.
3. drift: PSI = 0.29–0.35, дрейф обнаружен (сдвиг 0.8, шум 0.3, переворот 0.2).
4. Покрытие тестами = 80% (≥ 80%), 14 тестов PASSED.
5. Воспроизводимость: повтор с seed=42 даёт тот же хеш.
6. Каждая ручка дрейфа проверена тестом на изменение распределения.
