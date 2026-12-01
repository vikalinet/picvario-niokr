"use client";

// Галерея показана ПЕРСОНАМИ, а не файлами: API отдаёт фото с лицами
// (gallery по кадрам), здесь лица склеиваются обратно по имени. Так видно,
// сколько эталонов на человека, и можно переименовать/удалить именно персону.

import {
  ActionIcon, Badge, Button, Card, Group, Paper, SimpleGrid, Stack, Text, TextInput, Title, Tooltip,
} from "@mantine/core";
import { useMemo, useState } from "react";

import { ExportLinks } from "@/components/gallery/ExportLinks";
import { clearGallery, deleteGalleryPerson, renameGalleryEntry, type GalleryPhoto } from "@/lib/face";

interface Person {
  name: string;
  crops: string[];
  photos: number;
}

function groupByPerson(photos: GalleryPhoto[]): Person[] {
  const byName = new Map<string, Person>();
  for (const photo of photos) {
    const seen = new Set<string>();
    for (const face of photo.faces) {
      const person = byName.get(face.name) ?? { name: face.name, crops: [], photos: 0 };
      if (face.crop_b64) person.crops.push(face.crop_b64);
      if (!seen.has(face.name)) {
        person.photos += 1;
        seen.add(face.name);
      }
      byName.set(face.name, person);
    }
  }
  return [...byName.values()].sort((a, b) => {
    const autoA = a.name.startsWith("person_") ? 1 : 0;
    const autoB = b.name.startsWith("person_") ? 1 : 0;
    return autoA - autoB || a.name.localeCompare(b.name, "ru");
  });
}

function PersonCard({ person, onChanged }: { person: Person; onChanged: () => void }) {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState("");
  const [busy, setBusy] = useState(false);
  const auto = person.name.startsWith("person_");

  async function applyRename() {
    const next = value.trim();
    if (!next || next === person.name) {
      setEditing(false);
      return;
    }
    setBusy(true);
    try {
      await renameGalleryEntry(person.name, next);
      setEditing(false);
      setValue("");
      onChanged();
    } finally {
      setBusy(false);
    }
  }

  async function remove() {
    setBusy(true);
    try {
      await deleteGalleryPerson(person.name);
      onChanged();
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card withBorder padding="sm">
      <Group gap="xs" wrap="nowrap">
        {person.crops[0] ? (
          <img
            src={person.crops[0]}
            alt={person.name}
            style={{ width: 56, height: 56, objectFit: "cover", borderRadius: 8, flexShrink: 0 }}
          />
        ) : (
          <div style={{ width: 56, height: 56, borderRadius: 8, background: "var(--mantine-color-default)" }} />
        )}
        <Stack gap={2} style={{ flex: 1, minWidth: 0 }}>
          {editing ? (
            <Group gap={4} wrap="nowrap">
              <TextInput
                size="xs"
                autoFocus
                value={value}
                onChange={(e) => setValue(e.currentTarget.value)}
                onKeyDown={(e) => e.key === "Enter" && applyRename()}
                placeholder={person.name}
                style={{ flex: 1 }}
              />
              <Button size="xs" onClick={applyRename} loading={busy}>
                ОК
              </Button>
              <Button size="xs" variant="subtle" onClick={() => setEditing(false)}>
                ✕
              </Button>
            </Group>
          ) : (
            <Text size="sm" fw={600} style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
              {person.name}
            </Text>
          )}
          <Group gap={4}>
            <Badge size="xs" variant={auto ? "light" : "filled"} color={auto ? "yellow" : "brand"}>
              {person.crops.length} {person.crops.length === 1 ? "эталон" : "эталонов"}
            </Badge>
            {auto && (
              <Tooltip label="Найдено при разборе архива — дай имя, чтобы это был человек, а не id">
                <Badge size="xs" variant="outline" color="yellow">
                  без имени
                </Badge>
              </Tooltip>
            )}
          </Group>
        </Stack>
        <Group gap={2} wrap="nowrap">
          {!editing && (
            <ActionIcon variant="subtle" size="sm" onClick={() => setEditing(true)} aria-label="Переименовать">
              ✎
            </ActionIcon>
          )}
          <ActionIcon variant="subtle" color="red" size="sm" onClick={remove} disabled={busy} aria-label="Удалить персону">
            🗑
          </ActionIcon>
        </Group>
      </Group>

      {person.crops.length > 1 && (
        <Group gap={4} mt={6}>
          {person.crops.slice(1, 5).map((crop, i) => (
            <img
              key={i}
              src={crop}
              alt=""
              style={{ width: 28, height: 28, objectFit: "cover", borderRadius: 4, opacity: 0.75 }}
            />
          ))}
          {person.crops.length > 5 && (
            <Text size="xs" c="dimmed">
              +{person.crops.length - 5}
            </Text>
          )}
        </Group>
      )}
    </Card>
  );
}

export function GalleryList({ photos, loading, onChanged }: { photos: GalleryPhoto[]; loading: boolean; onChanged: () => void }) {
  const [filter, setFilter] = useState("");
  const people = useMemo(() => groupByPerson(photos), [photos]);
  const shown = filter.trim()
    ? people.filter((p) => p.name.toLowerCase().includes(filter.trim().toLowerCase()))
    : people;

  async function clear() {
    await clearGallery();
    onChanged();
  }

  return (
    <Paper withBorder p="lg" radius="md" mb="md">
      <Group justify="space-between" wrap="wrap" mb="sm">
        <Stack gap={2}>
          <Title order={4}>Галерея</Title>
          <Text size="xs" c="dimmed">
            По людям, а не по файлам: несколько эталонных фото одного человека дают один профиль.
          </Text>
        </Stack>
        {!loading && people.length > 0 && (
          <Badge size="md" variant="light">
            {people.length} {people.length === 1 ? "персона" : "персон"}
          </Badge>
        )}
      </Group>

      {loading ? (
        <Text c="dimmed" size="sm">
          загружаю...
        </Text>
      ) : people.length === 0 ? (
        <Text c="dimmed" size="sm">
          Галерея пуста. Добавь людей ниже — и сразу сможешь их искать по фото и на видео.
        </Text>
      ) : (
        <>
          <TextInput
            size="sm"
            placeholder="поиск по имени"
            value={filter}
            onChange={(e) => setFilter(e.currentTarget.value)}
            mb="sm"
            w={260}
          />
          {shown.length === 0 ? (
            <Text c="dimmed" size="sm">
              Никого не нашлось по «{filter}»
            </Text>
          ) : (
            <SimpleGrid cols={{ base: 1, sm: 2, lg: 3 }}>
              {shown.map((p) => (
                <PersonCard key={p.name} person={p} onChanged={onChanged} />
              ))}
            </SimpleGrid>
          )}
        </>
      )}

      <Group mt="md">
        {people.length > 0 && (
          <Button variant="outline" color="red" size="xs" onClick={clear}>
            Очистить галерею
          </Button>
        )}
      </Group>
      {people.length > 0 && <ExportLinks />}
    </Paper>
  );
}
