"use client";

// Зона загрузки фото: перетаскивание + выбор через диалог. Файлы не
// отправляются сами — только наполняют общий стейт формы (см. RegisterForm,
// ArchiveForm). Превью локальные, до отправки мы не знаем, есть ли на снимке
// лицо.

import { Group, Paper, Stack, Text } from "@mantine/core";
import { useEffect, useMemo, useRef, useState } from "react";

const MAX_PREVIEWS = 10;

export function PhotoDropzone({
  files, onChange, disabled, hint,
}: {
  files: File[];
  onChange: (files: File[]) => void;
  disabled?: boolean;
  hint?: string;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);

  // Object URL живут ровно пока жив список превью — иначе утечка памяти на
  // каждой перезагрузке формы.
  const previews = useMemo(() => files.slice(0, MAX_PREVIEWS).map((f) => URL.createObjectURL(f)), [files]);
  useEffect(() => () => previews.forEach((url) => URL.revokeObjectURL(url)), [previews]);

  function accept(list: FileList | null) {
    if (!list) return;
    const images = Array.from(list).filter((f) => f.type.startsWith("image/"));
    if (images.length) onChange([...files, ...images]);
  }

  return (
    <Stack gap={6}>
      <Paper
        withBorder
        radius="md"
        p="md"
        onClick={() => !disabled && inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          if (!disabled) accept(e.dataTransfer.files);
        }}
        style={{
          cursor: disabled ? "not-allowed" : "pointer",
          textAlign: "center",
          background: over ? "var(--mantine-color-brand-light)" : undefined,
          borderColor: over ? "var(--mantine-color-brand-6)" : undefined,
          borderStyle: over ? "dashed" : undefined,
          opacity: disabled ? 0.6 : 1,
        }}
      >
        <Stack gap={4}>
          <Text size="sm" fw={500}>
            {over ? "Отпусти — добавлю фото" : "Перетащи фото сюда"}
          </Text>
          <Text size="xs" c="dimmed">
            или нажми, чтобы выбрать {hint ? `· ${hint}` : ""}
          </Text>
        </Stack>
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          multiple
          hidden
          onChange={(e) => {
            accept(e.target.files);
            e.target.value = "";
          }}
        />
      </Paper>

      {files.length > 0 && (
        <>
          <Group gap={6}>
            {previews.map((url) => (
              <img
                key={url}
                src={url}
                alt=""
                style={{
                  width: 52,
                  height: 52,
                  objectFit: "cover",
                  borderRadius: 6,
                  border: "1px solid var(--mantine-color-default-border)",
                }}
              />
            ))}
            {files.length > MAX_PREVIEWS && (
              <Text size="xs" c="dimmed">
                +{files.length - MAX_PREVIEWS}
              </Text>
            )}
          </Group>
          <Group gap="md">
            <Text size="xs" c="dimmed">
              Выбрано фото: {files.length}
            </Text>
            <Text size="xs" onClick={() => onChange([])} style={{ cursor: "pointer", textDecoration: "underline" }} c="red">
              убрать все
            </Text>
          </Group>
        </>
      )}
    </Stack>
  );
}
