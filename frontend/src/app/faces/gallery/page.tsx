"use client";

import { Badge, Group, Paper, SegmentedControl, Stack, Text, Title } from "@mantine/core";
import { useCallback, useEffect, useState } from "react";

import { ArchiveForm } from "@/components/gallery/ArchiveForm";
import { GalleryList } from "@/components/gallery/GalleryList";
import { RegisterForm } from "@/components/gallery/RegisterForm";
import { getGallery, type GalleryPhoto } from "@/lib/face";

type TabKey = "add" | "archive";

export default function GalleryPage() {
  const [photos, setPhotos] = useState<GalleryPhoto[]>([]);
  const [loading, setLoading] = useState(true);
  const [activeTab, setActiveTab] = useState<TabKey>("add");

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const data = await getGallery();
      setPhotos(data.photos);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const people = new Set(photos.flatMap((p) => p.faces.map((f) => f.name))).size;

  return (
    <>
      {/* === Галерея персон === */}
      <GalleryList photos={photos} loading={loading} onChanged={refresh} />

      {/* === Форма добавления / архива === */}
      <Paper withBorder p="lg" radius="md" mb="md">
        <Group justify="space-between" wrap="wrap" mb="md">
          <Stack gap={2}>
            <Title order={4}>Добавить людей</Title>
            <Text size="xs" c="dimmed">
              Зарегистрируй людей по фото или разбери архив — каждое лицо сверится с галереей
            </Text>
          </Stack>
          {people > 0 && (
            <Badge size="sm" variant="light">
              В галерее: {people}
            </Badge>
          )}
        </Group>

        <SegmentedControl
          value={activeTab}
          onChange={(v) => setActiveTab(v as TabKey)}
          data={[
            { value: "add", label: "Добавить персону" },
            { value: "archive", label: "Разобрать архив" },
          ]}
          fullWidth
          mb="md"
        />

        {activeTab === "add" ? <RegisterForm onChanged={refresh} /> : <ArchiveForm onChanged={refresh} />}
      </Paper>
    </>
  );
}
