# F05 — shots curve

**Домен:** лица
**Статус:** draft

## Вопрос

Как растёт Recall@K с числом снимков человека в галерее (k=1…5)

## Гипотеза

- H5: переход 1→2 снимка даёт больше, чем 2→3
- H5: при 5 снимках Recall@1 превышает 0,90

## Оценка (estimand)

Recall@1 и Recall@5 по 800 людям при 1…5 снимках в галерее

Единица анализа: человек.

## Данные

- Набор: bfw
- Подгруппы: 8 групп (этничность × пол) по разметке набора; ITA подгруппу не заменяет
- Сид разбиения: 7
- `data_manifest.json`: см. `data/manifests/faces/`

## Схема

Модели: M1+DET0+A0+C0

## Запуск

```bash
bash experiments/faces/F05_shots_curve/run.sh
```

`run.sh` после первого запуска не меняется.

## Метрики

- Основная: TAR@FAR=1e-3
- Дополнительные: Recall@1, Recall@5
- Разрыв по подгруппам: max − min TAR при общем пороге, п.п.

## Результаты

Заполняется из `summary.json`: среднее по сидам, размах, 95% CI, run_id.

## Ограничения

Практический вопрос для DAM: сколько фото просить у заказчика при заведении человека.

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