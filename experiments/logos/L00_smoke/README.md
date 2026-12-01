# L00 — дымовой тест измерительного контура

**Статус:** draft

## Вопрос

Работает ли контур целиком: команда → `run.json` → `metrics.json` → сырые
находки → `summary.json` с интервалом → график.

## Гипотеза

H0: на 20 кадрах прогон создаёт полный комплект артефактов, метрики
пересчитываются из сырых находок, кластерный bootstrap даёт интервал.

Научных выводов эксперимент не даёт.

## Данные

- Протокол: QMUL-P, первые 20 кадров оценки.
- Схема: D0 (OWL-ViT) + E1 (SigLIP как есть), S0 (только близость), T0.
- Эталоны: 1 на бренд.
- Данные: `data/manifests/qmul_p.json`.

## Запуск

```bash
bash experiments/L00_smoke/run.sh
```

## Критерий успеха

- `runs/<run_id>/run.json` содержит `code_sha256`, `env`, `git`, время;
- рядом лежат `summary_smoke.json`, `predictions_smoke.json`,
  `diagnostics_smoke.json`, `truth_smoke.json`, `stdout.log`;
- `scripts/research/aggregate.py` собрал `summary.json` с интервалом;
- повторный запуск с тем же `--run-id` не перезаписывает папку прогона.