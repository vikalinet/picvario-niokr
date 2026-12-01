# F04 — rfw transfer

**Домен:** лица
**Статус:** draft

## Вопрос

Переносится ли вывод о разрыве с BFW на RFW

## Гипотеза

- H4: направление разрыва совпадает на двух наборах
- H4: величина разрыва на RFW отличается от BFW больше, чем на 5 п.п.

## Оценка (estimand)

TAR@FAR=1e-3 и разрыв по четырём этническим группам RFW

Единица анализа: пара.

## Данные

- Набор: rfw
- Подгруппы: 8 групп (этничность × пол) по разметке набора; ITA подгруппу не заменяет
- Сид разбиения: 7
- `data_manifest.json`: см. `data/manifests/faces/`

## Схема

Модели: M0+DET0+A0+C0, M1+DET0+A0+C0, M2+DET0+A0+C0.

M0/M1 посчитаны на CPU. M2 (`antelopev2`) требует GPU: локально весов нет,
поэтому отдельный скрипт `run_m2.sh` запускает все три модели на A10 и
пересобирает `summary.json` уже с M2. M0/M1 в этом прогоне нужны для сверки на
одном железе, а не как новые результаты.

## Запуск

```bash
bash experiments/faces/F04_rfw_transfer/run.sh      # исторический прогон M0/M1, CPU
bash experiments/faces/F04_rfw_transfer/run_m2.sh   # M0/M1/M2 на A10, нужен antelopev2
```

`run.sh` после первого запуска не меняется; `run_m2.sh` — отдельный
дополнительный прогон, а не замена истории.

## Метрики

- Основная: TAR@FAR=1e-3
- Дополнительные: TAR@FAR=1e-3, subgroup_gap_pp
- Разрыв по подгруппам: max − min TAR при общем пороге, п.п.

## Результаты

Заполняется из `summary.json`: среднее по сидам, размах, 95% CI, run_id.

## Ограничения

RFW даёт четыре группы без разбиения по полу: разрыв считается иначе, чем на BFW, и напрямую не сравнивается.

## Вывод

<одно-два предложения; в том числе отрицательный>

## Артефакты

```text
experiment.json
run.sh
run_m2.sh
env.lock
data_manifest.json
freeze.json
runs/<run_id>/{run.json,metrics.json,predictions.jsonl.gz,diagnostics.json,stdout.log}
summary.json
figures/
```