# F01 — target tar

**Домен:** лица
**Статус:** draft

## Вопрос

Достигается ли цель ТЗ: TAR@FAR=1e-3 >= 0,90 и Recall@5 в малой галерее

## Гипотеза

- H1: ResNet50 (M1) даёт TAR@FAR=1e-3 не ниже 0,90 на BFW
- H1: MobileFaceNet (M0) уступает M1 по TAR при том же FAR
- H1: второй снимок человека в галерее повышает Recall@5 больше, чем смена модели

## Оценка (estimand)

TAR@FAR=1e-3 по парам BFW (5 фолдов) и Recall@5 по 800 людям при 1/3/5 снимках

Единица анализа: человек; для пар — пара.

## Данные

- Набор: bfw
- Подгруппы: 8 групп (этничность × пол) по разметке набора; ITA подгруппу не заменяет
- Сид разбиения: 7
- `data_manifest.json`: см. `data/manifests/faces/`

## Схема

Модели: M0+DET0+A0+C0, M1+DET0+A0+C0, M2+DET0+A0+C0

## Запуск

```bash
bash experiments/faces/F01_target_tar/run.sh
```

`run.sh` после первого запуска не меняется.

## Метрики

- Основная: TAR@FAR=1e-3
- Дополнительные: TAR@FAR=1e-3, Recall@1, Recall@5, sec_per_image
- Разрыв по подгруппам: max − min TAR при общем пороге, п.п.

## Результаты

Заполняется из `summary.json`: среднее по сидам, размах, 95% CI, run_id.

## Ограничения

Главное число этапа для лиц. Порог подбирается на 4 фолдах, качество меряется на пятом.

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