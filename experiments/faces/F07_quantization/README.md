# F07 — quantization

**Домен:** лица
**Статус:** draft

## Вопрос

Сколько качества теряет int8 и растёт ли при этом разрыв по подгруппам

## Гипотеза

- H7: int8 у M0 отнимает 4–6 п.п. TAR и увеличивает разрыв
- H7: int8 у M1 теряет меньше 1 п.п. TAR

## Оценка (estimand)

TAR@FAR=1e-3 и разрыв по подгруппам для fp32 и int8 вариантов

Единица анализа: человек.

## Данные

- Набор: bfw
- Подгруппы: 8 групп (этничность × пол) по разметке набора; ITA подгруппу не заменяет
- Сид разбиения: 7
- `data_manifest.json`: см. `data/manifests/faces/`

## Схема

Модели: M0+DET0+A0+C0, M3 (int8 от M0), M1+DET0+A0+C0, M3 (int8 от M1)

## Запуск

```bash
bash experiments/faces/F07_quantization/run.sh
```

`run.sh` после первого запуска не меняется.

## Метрики

- Основная: TAR@FAR=1e-3
- Дополнительные: TAR@FAR=1e-3, subgroup_gap_pp, sec_per_image
- Разрыв по подгруппам: max − min TAR при общем пороге, п.п.

## Результаты

Заполняется из `summary.json`: среднее по сидам, размах, 95% CI, run_id.

## Ограничения

Квантизация калибруется на 256 кропах, сид 7. Сравнение только парное: fp32 против int8 той же модели.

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