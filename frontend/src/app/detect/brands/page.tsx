"use client";

import { List, Stack, Text } from "@mantine/core";

import { BrandRegistration } from "@/components/detect/BrandRegistration";
import { useDetect } from "@/components/detect/DetectContext";

export default function BrandsPage() {
  const { classes, refreshClasses } = useDetect();

  return (
    <Stack gap="md">
      <List type="ordered" size="sm" spacing={4}>
        <List.Item>Добавьте бренд: название и 1–5 эталонных картинок</List.Item>
        <List.Item>Переходите к разделу «Проверка» — на картинке или видео</List.Item>
      </List>
      <Text size="sm" c="dimmed">
        Бренды сохраняются и переживают перезапуск сервиса — регистрировать заново не придётся.
      </Text>
      <BrandRegistration classes={classes} onChanged={refreshClasses} />
    </Stack>
  );
}
