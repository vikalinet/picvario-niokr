"use client";

// Загрузка картинок в собственный набор. Право использования обязательно:
// ради него набор и собирается — публичные наборы для поставки не годятся.

import { Alert, Button, Card, Group, List, Select, Stack, Text, TextInput, Title } from "@mantine/core";
import { Dropzone } from "@mantine/dropzone";
import { notifications } from "@mantine/notifications";
import { useState } from "react";

import { type IngestJob, type Licence, datasetApi, newBatchId } from "@/lib/dataset";

// Опрос хода фонового разбора архива — раз в секунду достаточно: разбор
// нескольких тысяч фото идёт минуты, более частый опрос только лишний трафик.
const STATUS_POLL_MS = 1000;

function formatEta(seconds: number | null): string {
  if (seconds == null) return "";
  if (seconds < 60) return ` · осталось ~${Math.round(seconds)} с`;
  return ` · осталось ~${Math.round(seconds / 60)} мин`;
}

async function waitForIngest(batch: string, onTick: (job: IngestJob) => void): Promise<IngestJob> {
  for (;;) {
    const job = await datasetApi.uploadStatus(batch);
    onTick(job);
    if (!job.running) return job;
    await new Promise((resolve) => setTimeout(resolve, STATUS_POLL_MS));
  }
}

// Картинки уходят на сервер порциями: одна огромная посылка не показала бы
// хода и при сбое посреди пропала бы целиком.
const UPLOAD_CHUNK = 20;
// Архивы: Windows помечает ZIP как application/x-zip-compressed, остальные —
// как application/zip.
const ZIP_TYPES = ["application/zip", "application/x-zip-compressed"];
// С расширениями, а не только типами: некоторые браузеры не сообщают тип
// ZIP-файла вовсе, и по одному типу архив был бы отвергнут.
const ACCEPT = {
  "image/jpeg": [".jpg", ".jpeg"],
  "image/png": [".png"],
  "image/webp": [".webp"],
  "application/zip": [".zip"],
  "application/x-zip-compressed": [".zip"],
};

const isZip = (file: File) => ZIP_TYPES.includes(file.type) || file.name.toLowerCase().endsWith(".zip");

// Порции для отправки: каждый архив — отдельно (он сам по себе может быть на
// тысячи фото), картинки — по UPLOAD_CHUNK.
function batches(files: File[]): File[][] {
  const archives = files.filter(isZip).map((file) => [file]);
  const images = files.filter((file) => !isZip(file));
  const chunks: File[][] = [];
  for (let start = 0; start < images.length; start += UPLOAD_CHUNK) {
    chunks.push(images.slice(start, start + UPLOAD_CHUNK));
  }
  return [...archives, ...chunks];
}

interface Props {
  licences: Record<string, Licence>;
  onUploaded: () => void;
}

export function UploadPanel({ licences, onUploaded }: Props) {
  const [files, setFiles] = useState<File[]>([]);
  const [licence, setLicence] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState("");
  const [refused, setRefused] = useState<{ name: string; reason?: string }[]>([]);

  const selected = licence ? licences[licence] : undefined;

  const upload = async () => {
    if (!files.length || !licence) return;
    setUploading(true);
    setRefused([]);
    let accepted = 0;
    let duplicates = 0;
    const refusedNow: { name: string; reason?: string }[] = [];
    const parts = batches(files);
    // Одна загрузка — одна партия, сколько бы порций ни ушло на сервер.
    const batch = newBatchId();
    try {
      for (const [index, part] of parts.entries()) {
        const archive = isZip(part[0]);
        const label = archive ? `архив ${part[0].name}` : `порция ${index + 1} из ${parts.length}`;
        setProgress(`Передача: ${label} (${index + 1} из ${parts.length})…`);
        const result = await datasetApi.upload(part, licence, note, batch, (fraction) => {
          setProgress(`Передача: ${label} — ${Math.round(fraction * 100)} %`);
        });
        if (result.processing) {
          // Архив принят и сохранён, но разбор (распаковка, запись в
          // хранилище) идёт в фоне — сеть тут ни при чём, это S3 на каждое
          // фото: опрашиваем готовый прогресс вместо ожидания вслепую.
          const job = await waitForIngest(result.batch, (tick) => {
            const total = tick.total != null ? ` из ${tick.total}` : "";
            setProgress(`Обработка архива: ${tick.done}${total} фото${formatEta(tick.eta_seconds)}`);
          });
          if (job.error) {
            refusedNow.push({ name: part[0].name, reason: job.error });
          } else {
            accepted += job.accepted;
            duplicates += job.duplicates;
            refusedNow.push(...job.refused_examples.map((item) => ({ name: item.name, reason: item.reason })));
          }
        } else {
          accepted += result.accepted;
          duplicates += result.duplicates;
          refusedNow.push(...result.results.map((item) => ({ name: item.name, reason: item.reason })));
        }
        // Список кадров обновляется после каждой порции: размечать можно
        // начинать, не дожидаясь конца загрузки.
        onUploaded();
      }
      const summary = `Принято ${accepted}` + (duplicates ? `, уже были в наборе ${duplicates}` : "")
        + (refusedNow.length ? `, отклонено ${refusedNow.length}` : "")
        + (accepted ? ". Сортировка «с логотипом / без» идёт в фоне — ход внизу экрана" : "");
      setProgress(summary);
      notifications.show({ title: "Загрузка завершена", message: summary, color: refusedNow.length ? "orange" : "brand" });
      setFiles([]);
    } catch (error) {
      const text = `Загрузка прервалась: ${(error as Error).message}. Принято до сбоя: ${accepted}.`;
      setProgress(text);
      notifications.show({ title: "Ошибка загрузки", message: text, color: "red" });
    } finally {
      setRefused(refusedNow);
      setUploading(false);
    }
  };

  return (
    <Card withBorder padding="md">
      <Group justify="space-between" mb="sm">
        <Title order={4}>Загрузка картинок</Title>
        <Text size="xs" c="dimmed">право использования обязательно</Text>
      </Group>

      <Stack gap="sm">
        <Dropzone
          onDrop={setFiles}
          onReject={(rejected) =>
            notifications.show({
              message: `Пропущено файлов: ${rejected.length}. Принимаются JPEG, PNG, WEBP и ZIP-архивы с ними.`,
              color: "orange",
            })}
          accept={ACCEPT}
          multiple
          disabled={uploading}
        >
          <Stack align="center" gap={4} py="md" style={{ pointerEvents: "none" }}>
            <Text fw={500}>
              {files.length
                ? `Выбрано: ${files.filter(isZip).length ? `архивов ${files.filter(isZip).length}, ` : ""}картинок ${files.filter((f) => !isZip(f)).length}`
                : "Перетащите ZIP-архив или картинки сюда, или нажмите, чтобы выбрать"}
            </Text>
            <Text size="xs" c="dimmed">ZIP-архив с фото (папки внутри допускаются) или JPEG, PNG, WEBP</Text>
          </Stack>
        </Dropzone>

        <Select
          label="Право использования (на всю пачку)"
          placeholder="— выберите —"
          value={licence}
          onChange={setLicence}
          data={[
            {
              group: "Можно для поставки",
              items: Object.entries(licences)
                .filter(([, item]) => item.поставка)
                .map(([value, item]) => ({ value, label: item.название })),
            },
            {
              group: "Только исследование",
              items: Object.entries(licences)
                .filter(([, item]) => !item.поставка && !item.проверка)
                .map(([value, item]) => ({ value, label: item.название })),
            },
            {
              group: "Для проверки и демо — не для обучения",
              items: Object.entries(licences)
                .filter(([, item]) => item.проверка)
                .map(([value, item]) => ({ value, label: item.название })),
            },
          ]}
          required
        />
        <Text size="xs" c={selected && !selected.поставка ? "orange" : "dimmed"}>
          {selected
            ? `${selected.поставка ? "Годится для поставки." : selected.проверка ? "Не для обучения." : "Не для поставки — только исследование."} ${selected.пояснение}`
            : "Без отметки права картинка не принимается."}
        </Text>
        <Text size="xs" c="dimmed">
          Картинки из интернета без лицензии и с неизвестными правами — только с отметкой «для проверки и
          демо»: в обучение они не попадут. Снимки с узнаваемыми людьми — персональные данные: загружать,
          только если это согласовано.
        </Text>

        <TextInput
          label={selected?.пометка ? `Пометка — обязательно: ${selected.пометка}` : "Пометка: откуда, автор, ссылка"}
          placeholder="например, архив Picvario, выгрузка 29.09"
          value={note}
          onChange={(event) => setNote(event.currentTarget.value)}
          required={Boolean(selected?.пометка)}
          error={selected?.пометка && files.length && !note.trim() ? "Без пометки не принимается" : undefined}
        />

        <Group>
          <Button onClick={() => void upload()} loading={uploading} disabled={!files.length || !licence || Boolean(selected?.пометка && !note.trim())}
          >
            Загрузить
          </Button>
          <Text size="sm" c="dimmed">{progress}</Text>
        </Group>

        {refused.length > 0 && (
          <Alert color="orange" title="Не приняты">
            <List size="sm">
              {refused.map((item) => (
                <List.Item key={item.name}>{item.name} — {item.reason}</List.Item>
              ))}
            </List>
          </Alert>
        )}
      </Stack>
    </Card>
  );
}
