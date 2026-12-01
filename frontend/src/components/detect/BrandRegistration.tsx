"use client";

// Шаг 1 — регистрация бренда по 1-5 эталонам, с показом автоматически
// сгенерированных вариантов. Перенесено из web/app.js (handleRegister,
// handleClear, renderClasses, renderSynthetic, showBrand).

import {
  ActionIcon, Alert, Badge, Button, Card, FileButton, Group, List, Stack, Text, Textarea, TextInput, Title, Tooltip,
} from "@mantine/core";
import { useState } from "react";

import {
  type ClassPreview, type LogoClass, type LogoClassCreated, detectApi, formatSeconds,
} from "@/lib/detect";

import { GalleryItem, GalleryModal, GalleryTrigger } from "./GalleryModal";

interface Props {
  classes: LogoClass[];
  onChanged: () => void;
}

export function BrandRegistration({ classes, onChanged }: Props) {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<{ text: string; error?: boolean }>({ text: "" });
  const [current, setCurrent] = useState<{ name: string; data: ClassPreview | LogoClassCreated } | null>(null);
  const [galleryIndex, setGalleryIndex] = useState<number | null>(null);

  const galleryItems: GalleryItem[] = current
    ? [
        ...(("эталоны" in current.data ? current.data.эталоны : []) ?? []).map((src, index) => ({
          src, caption: "эталон", alt: `Эталон ${index + 1} бренда «${current.name}»`,
        })),
        ...(("варианты" in current.data ? current.data.варианты : current.data.превью) ?? []).map((variant, index) => ({
          src: variant.изображение, caption: variant.размер || "вариант",
          alt: `Вариант ${index + 1} эталона «${current.name}»`,
        })),
      ]
    : [];

  const register = async () => {
    const trimmed = name.trim();
    if (!trimmed || !files.length) return;
    setBusy(true);
    setStatus({ text: "Кодируем эталоны в векторы…" });
    const started = performance.now();
    try {
      const created = await detectApi.registerClass(trimmed, files, 8, 7, description.trim());
      const seconds = formatSeconds(performance.now() - started);
      setStatus({
        text: `Бренд «${trimmed}» добавлен за ${seconds} с: ${created.exemplar_count} эталон(а/ов) `
          + `и ${created.synthetic_count} сгенерированных вариантов.`,
      });
      setCurrent({ name: trimmed, data: created });
      setName("");
      setDescription("");
      setFiles([]);
      onChanged();
    } catch (error) {
      setStatus({ text: (error as Error).message, error: true });
    } finally {
      setBusy(false);
    }
  };

  const clearAll = async () => {
    if (classes.length && !window.confirm(`Убрать все бренды из галереи (${classes.length})?`)) return;
    setBusy(true);
    try {
      const { removed } = await detectApi.clearClasses();
      setCurrent(null);
      setStatus({ text: removed ? `Галерея очищена, убрано брендов: ${removed}.` : "Галерея и так пуста." });
      onChanged();
    } catch (error) {
      setStatus({ text: (error as Error).message, error: true });
    } finally {
      setBusy(false);
    }
  };

  const showBrand = async (logoClass: LogoClass) => {
    try {
      const data = await detectApi.classPreview(logoClass.class_id);
      setCurrent({ name: data.name, data });
    } catch (error) {
      setStatus({ text: (error as Error).message, error: true });
    }
  };

  const deleteBrand = async (logoClass: LogoClass) => {
    if (!window.confirm(`Удалить бренд «${logoClass.name}»?`)) return;
    setBusy(true);
    try {
      await detectApi.deleteClass(logoClass.class_id);
      if (current?.name === logoClass.name) setCurrent(null);
      setStatus({ text: `Бренд «${logoClass.name}» удалён.` });
      onChanged();
    } catch (error) {
      setStatus({ text: (error as Error).message, error: true });
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card withBorder padding="md">
      <Title order={4} mb="xs">Шаг 1 · Эталоны</Title>
      <Text size="sm" c="dimmed" mb="sm">1–5 изображений на бренд</Text>

      <Stack gap="sm">
        <TextInput
          label="Название бренда" placeholder="например, adidas"
          value={name} onChange={(event) => setName(event.currentTarget.value)} required
        />
        <Textarea
          label="Описание логотипа (необязательно)"
          description="По-английски: форма, цвет, видимые надписи. Используется исследовательским правилом «название + описание»; помогает прежде всего знакам без слов."
          placeholder="например, silver three-pointed star inside a circle"
          value={description}
          onChange={(event) => setDescription(event.currentTarget.value)}
          autosize
          minRows={2}
          maxRows={5}
        />
        <FileButton onChange={setFiles} accept="image/*" multiple>
          {(props) => (
            <Button {...props} variant="default">
              {files.length ? `Выбрано файлов: ${files.length}` : "Выбрать эталонные изображения"}
            </Button>
          )}
        </FileButton>
        <Group gap="xs">
          <Button onClick={() => void register()} loading={busy} disabled={!name.trim() || !files.length}>
            Зарегистрировать
          </Button>
          <Button variant="default" onClick={() => void clearAll()} disabled={busy}>Очистить галерею</Button>
        </Group>

        {status.text && <Text size="sm" c={status.error ? "red" : "dimmed"}>{status.text}</Text>}

        {current && galleryItems.length > 0 && (
          <Card withBorder padding="sm" bg="var(--mantine-color-default-hover)">
            <Group justify="space-between" mb={6}>
              <Text fw={600} size="sm">Бренд «{current.name}»</Text>
              <Text size="xs" c="dimmed">{current.data.способ_генерации}</Text>
            </Group>
            {current.data.description && (
              <Text size="xs" c="dimmed" mb={6}>Описание: {current.data.description}</Text>
            )}
            {current.data.пояснение && <Text size="xs" c="dimmed" mb={6}>{current.data.пояснение}</Text>}
            <Group gap="xs" wrap="wrap">
              {galleryItems.map((item, index) => (
                <GalleryTrigger
                  key={`${item.src.slice(0, 40)}-${index}`}
                  src={item.src} alt={item.alt} caption={item.caption}
                  onOpen={() => setGalleryIndex(index)}
                />
              ))}
            </Group>
          </Card>
        )}

        {classes.length > 0 ? (
          <List spacing={4} size="sm">
            {classes.map((logoClass) => (
              <List.Item key={logoClass.class_id}>
                <Group gap="xs" justify="space-between" wrap="nowrap">
                  <Button variant="subtle" size="compact-sm" onClick={() => void showBrand(logoClass)}>
                    {logoClass.name}
                  </Button>
                  <Group gap={6} wrap="nowrap">
                    <Badge variant="light" size="sm">
                      {logoClass.synthetic_count ? `${logoClass.exemplar_count} + ${logoClass.synthetic_count}` : logoClass.exemplar_count}
                    </Badge>
                    <Tooltip label={`Удалить бренд «${logoClass.name}»`}>
                      <ActionIcon
                        variant="subtle" color="red" size="sm" disabled={busy}
                        onClick={() => void deleteBrand(logoClass)} aria-label={`Удалить бренд «${logoClass.name}»`}
                      >
                        ✕
                      </ActionIcon>
                    </Tooltip>
                  </Group>
                </Group>
              </List.Item>
            ))}
          </List>
        ) : (
          <Alert variant="light" color="gray">
            Галерея пуста. Добавление бренда не требует обучения — эталоны просто кодируются в векторы.
          </Alert>
        )}
      </Stack>

      <GalleryModal
        items={galleryItems} index={galleryIndex}
        onClose={() => setGalleryIndex(null)}
        onNavigate={(next) => setGalleryIndex(((next % galleryItems.length) + galleryItems.length) % galleryItems.length)}
      />
    </Card>
  );
}
