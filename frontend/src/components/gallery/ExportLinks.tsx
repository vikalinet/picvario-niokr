"use client";

// Экспорт галереи — аннотации (JSON/CSV) и эмбеддинги по каждой модели
// (CSV/npz). Список моделей берём из /api/version, а не хардкодим — те же
// строки, что бэкенд использует как ключи emb[model].

import { Anchor, Group, Menu, Text } from "@mantine/core";
import { useEffect, useState } from "react";

import {
  exportAnnotationsCsvUrl, exportAnnotationsJsonUrl, exportEmbeddingsCsvUrl, exportEmbeddingsNpzUrl, getVersion,
} from "@/lib/face";

export function ExportLinks() {
  const [models, setModels] = useState<string[]>([]);

  useEffect(() => {
    getVersion()
      .then((v) => setModels(Object.keys(v.models)))
      .catch(() => {});
  }, []);

  return (
    <Group gap="md" mt="xs">
      <Group gap="xs">
        <Text size="xs" c="dimmed">
          Аннотации:
        </Text>
        <Anchor href={exportAnnotationsJsonUrl()} target="_blank" size="xs">
          JSON
        </Anchor>
        <Anchor href={exportAnnotationsCsvUrl()} target="_blank" size="xs">
          CSV
        </Anchor>
      </Group>
      {models.map((m) => (
        <Group gap="xs" key={m}>
          <Text size="xs" c="dimmed">
            Эмбеддинги ({m.split(" ")[0]}):
          </Text>
          <Anchor href={exportEmbeddingsCsvUrl(m)} target="_blank" size="xs">
            CSV
          </Anchor>
          <Anchor href={exportEmbeddingsNpzUrl(m)} target="_blank" size="xs">
            npz
          </Anchor>
        </Group>
      ))}
    </Group>
  );
}
