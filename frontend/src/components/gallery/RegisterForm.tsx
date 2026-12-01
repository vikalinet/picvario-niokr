"use client";

// Регистрация ОДНОГО человека: имя + одно или несколько его фото. Несколько
// фото — лучше (усредняются в один эталон, п. B.3 заявки), но и одного хватает.
// Форма «голая» без Paper: контейнер и переключатель режима — на странице.

import { Alert, Button, Group, Stack, Text, TextInput } from "@mantine/core";
import { useState } from "react";

import { PhotoDropzone } from "@/components/PhotoDropzone";
import { addToGallery, type AddResponse } from "@/lib/face";

export function RegisterForm({ onChanged }: { onChanged: () => void }) {
  const [name, setName] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<AddResponse | null>(null);
  const [error, setError] = useState("");

  async function go() {
    const person = name.trim();
    if (!person) {
      setError("Введи имя — так персона будет названа в галерее.");
      return;
    }
    if (!files.length) {
      setError("Выбери хотя бы одно фото.");
      return;
    }
    setError("");
    setBusy(true);
    setResult(null);
    try {
      const data = await addToGallery(person, null, files);
      setResult(data);
      setName("");
      setFiles([]);
      onChanged();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Stack gap="md">
      <TextInput
        label="Имя персоны"
        description="Любое удобное: ФИО, номер, позывной — так она будет названа в результатах поиска."
        placeholder="например, Анна Петрова"
        value={name}
        onChange={(e) => setName(e.currentTarget.value)}
        disabled={busy}
        w={360}
        maxLength={64}
        onKeyDown={(e) => {
          if (e.key === "Enter") go();
        }}
      />

      <Stack gap={6}>
        <Text size="sm" fw={500}>
          Фото этого человека
        </Text>
        <Text size="xs" c="dimmed">
          2–5 снимков в разных ракурсах точнее одного. Если в кадре несколько людей — берётся самое уверенное лицо,
          остальные игнорируются.
        </Text>
        <PhotoDropzone
          files={files}
          onChange={(v) => {
            setFiles(v);
            setResult(null);
          }}
          disabled={busy}
          hint="можно сразу несколько"
        />
      </Stack>

      <Group>
        <Button onClick={go} loading={busy} disabled={files.length === 0}>
          Добавить в галерею
        </Button>
        {files.length > 1 && (
          <Text size="xs" c="dimmed">
            {files.length} фото усреднятся в один эталон
          </Text>
        )}
      </Group>

      {error && (
        <Alert color="red" title="Не вышло">
          {error}
        </Alert>
      )}

      {result && (
        <Alert color="teal" title={`Добавлено эталонов: ${result.added}`}>
          <Stack gap={4}>
            {Object.entries(result.names).map(([n, c]) => (
              <Text size="sm" key={n}>
                «{n}» — {c} эталон{c === 1 ? "" : "ов"}
              </Text>
            ))}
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
