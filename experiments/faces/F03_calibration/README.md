# F03 — calibration

**Домен:** лица
**Статус:** draft

## Вопрос

Закрывает ли разрыв калибровка порога и нормализация оценок

## Гипотеза

- H3: порог на подгруппу (C1) снижает разрыв, но не до нуля
- H3: Fair Score Normalization (C2) без меток группы даёт разрыв не больше, чем C1
- H3: калибровка не роняет общий TAR больше, чем на 1 п.п.

## Оценка (estimand)

TAR@FAR=1e-3 и разрыв по подгруппам при трёх правилах калибровки

Единица анализа: человек.

## Данные

- Набор: bfw
- Подгруппы: 8 групп (этничность × пол) по разметке набора; ITA подгруппу не заменяет
- Сид разбиения: 7
- `data_manifest.json`: см. `data/manifests/faces/`

## Схема

Модели: M1+DET0+A0+C0, M1+DET0+A0+C1, M1+DET0+A0+C2

## Запуск

```bash
bash experiments/faces/F03_calibration/run.sh
```

`run.sh` после первого запуска не меняется.

## Метрики

- Основная: TAR@FAR=1e-3
- Дополнительные: TAR@FAR=1e-3, subgroup_gap_pp
- Разрыв по подгруппам: max − min TAR при общем пороге, п.п.

## Результаты

Заполняется из `summary.json`: среднее по сидам, размах, 95% CI, run_id.

## Ограничения

Дорогой прогон: FSN требует кластеризации эмбеддингов. Запускать после F02.

## Вывод

<одно-два предложения; в том числе отрицательный>

## Артефакты

```text
experiment.json
run.sh
env.lock
data_manifest.json
freeze.json
runs/<run_id>/{run.json,metrics.json,predictions.jsonl.gz,diagnostics.json,stdout.log}
summary.json
figures/
```