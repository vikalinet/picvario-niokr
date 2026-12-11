# Стенд cvlab.kalinet.tech

Сервис распознавания логотипов и лиц (НИОКР Picvario) — единый процесс
(backend на порту 8000, Next.js-интерфейс под `/app/`).

## Запуск

```bash
cd /opt/cvlab
cp .env.example .env          # задать POSTGRES_PASSWORD
docker compose up -d --build  # ~15–20 минут, первый раз
```

## Структура

| Компонент | Порт / путь | Примечание |
|---|---|---|
| Backend | 127.0.0.1:8078 | API логотипов + API лиц под `/faces` |
| PostgreSQL | 127.0.0.1:5434 | Туда же |
| Интерфейс | cvlab.kalinet.tech/app/ | Прокси nginx (443 SSL) |

## Обновление

```bash
docker compose up -d --build   # пересборка из репозитория
```

## Обновление весов

### Лица (ONNX)
Заменить файлы в `/opt/cvlab/faces-models/buffalo_l/` и `buffalo_s/`:
```
buffalo_l/det_10g.onnx        # детекция + 5 точек
buffalo_l/w600k_r50.onnx      # ResNet50 (тяжёлая)
buffalo_s/w600k_mbf.onnx      # MobileFaceNet (лёгкая)
buffalo_s/det_500m.onnx       # детекция (лёгкая)
```
Перезапуск: `docker compose restart app` (весa монтируются на чтение).

### Логотипы (OWL-ViT, SigLIP)
Скачиваются автоматически при первом запросе в HF-кэш (/cache/huggingface).
Чтобы не качать заново при пересборке — том `hf-cache` общий между запусками.

### Дообученные веса (показ)
Заменить файлы в `/opt/cvlab/models-empty/`:
- `stage1_fasterrcnn_qmul_epoch3.pt` — Faster R-CNN на QMUL
- `siglip_known_itii/` — SigLIP + пресеты
- `calibration/calibration_finetuned.json`
- `calibration/calibration_owlvit.json`

## Мониторинг

```bash
docker stats --no-stream
docker compose logs -f app
```

## Сброс

Полностью: `docker compose down -v`. Только данные: `docker compose down`.

## Примечания

- Миграции БД применяются автоматически при первом запуске сервиса.
- HF-модели скачиваются в первый раз; на 4 ядрах без GPU это занимает 10–15 минут.
- На CPU детекция OWLv2 медленнее OWLvIT (~3×) при чуть лучшей полноте.
  Переключить: `LOGO_DETECTOR=owlv2` в `.env`.
