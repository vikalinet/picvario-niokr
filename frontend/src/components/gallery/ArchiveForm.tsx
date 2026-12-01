"use client";

// Разбор архива: много фото сразу, имена НЕ вводятся. Каждое лицо сверяется
// с уже известными людьми; похожее -> добавляется к нему, не похожее ->
// заводится персона с id вида person_xxxxxx. Дальше их имена правятся в
// списке галереи (переименование = объединение, если имя занято).
// Форма «голая» без Paper: контейнер и переключатель режима — на странице.

import { Alert, Button, Group, NumberInput, Stack, Text } from "@mantine/core";
import { useState } from "react";

import { PhotoDropzone } from "@/components/PhotoDropzone";
import { addToGallery, type AddResponse } from "@/lib/face";

export function ArchiveForm({ onChanged }: { onChanged: () => void }) {
  const [files, setFiles] = useState<File[]>([]);
  const [threshold, setThreshold] = useState(0.35);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<AddResponse | null>(null);
  const [error, setError] = useState("");

  async function go() {
    if (!files.length) {
      setError("Выбери хотя бы одно фото.");
      return;
    }
    setError("");
    setBusy(true);
    setResult(null);
    try {
      const data = await addToGallery(null, threshold, files);
      setResult(data);
      setFiles([]);
      onChanged();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const newPeople = result ? Object.entries(result.names).filter(([n]) => n.startsWith("person_")) : [];
  const known = result ? Object.entries(result.names).filter(([n]) => !n.startsWith("person_")) : [];

  return (
    <Stack gap="md">
      <Stack gap={6}>
        <Text size="sm" fw={500}>
          Фото из архива
        </Text>
        <Text size="xs" c="dimmed">
          Имена не нужны: сервис сам решит, кто уже есть в галерее, а кто — новый человек. Новым дастся временный id,
          переименуешь их в списке галереи.
        </Text>
        <PhotoDropzone files={files} onChange={setFiles} disabled={busy} hint="архив целиком" />
      </Stack>

      <NumberInput
        label="Порог, чтобы посчитать лицо уже известным"
        description="Ниже — чаще подмешивает чужие лица к уже заведённым персонам; выше — чаще плодит новых. Не откалиброван под FAR."
        value={threshold}
        onChange={(v) => setThreshold(Number(v) || 0)}
        step={0.05}
        decimalScale={2}
        min={0}
        max={1}
        disabled={busy}
        w={300}
      />

      <Group>
        <Button onClick={go} loading={busy} disabled={files.length === 0}>
          Разобрать
        </Button>
        {files.length > 0 && (
          <Text size="xs" c="dimmed">
            Лиц будет больше, чем файлов: на групповом снимке — каждое лицо отдельно
          </Text>
        )}
      </Group>

      {error && (
        <Alert color="red" title="Не вышло">
          {error}
        </Alert>
      )}

      {result && (
        <Alert color="teal" title={`Добавлено лиц: ${result.added}`}>
          <Stack gap={4}>
            {known.length > 0 && (
              <Text size="sm">
                Пополнили известных: {known.map(([n, c]) => `«${n}» (+${c})`).join(", ")}
              </Text>
            )}
            {newPeople.length > 0 && (
              <Text size="sm">
                Новых персон: {newPeople.length} — дай им имена в списке галереи выше
              </Text>
            )}
            {result.added === 0 && <Text size="sm">Ни одного лица не нашлось — попробуй другие снимки.</Text>}
            {result.errors.map((e, i) => (
              <Text size="xs" c="dimmed" key={i}>
                {e.filename}: {e.error}
              </Text>
            ))}
          </Stack>
        </Alert>
      )}
    </Stack>
  );
}
