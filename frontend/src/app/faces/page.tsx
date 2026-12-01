"use client";

// Главная раздела «Лица»: не пустой редирект, а три сценария показа — чтобы
// открыть ссылку и сразу было видно, что можно показать.

import { Card, Group, Paper, Stack, Text, Title } from "@mantine/core";
import Link from "next/link";

const SCENARIOS = [
  {
    href: "/faces/gallery",
    title: "1 · Добавить людей в галерею",
    body: "Один человек — одно или несколько его фото с именем; или сразу архив — сервис сам разложит лица по людям, новых пометит временным id. Галерея видна списком персон: можно переименовать, удалить, посмотреть эталоны.",
  },
  {
    href: "/faces/search",
    title: "2 · Распознавать и искать",
    body: "Загрузить фото — сервис найдёт этих людей в галерее. Модель сравнения (лёгкая/тяжёлая) и порог выбираются на странице; есть готовые демо-фото: поиск срабатывает в один клик.",
  },
  {
    href: "/faces/group",
    title: "Группировка архива",
    body: "Загрузить архив фото — сервис разложит снимки по людям без галереи: одинаковые лица соберутся в группы. Модель сравнения тоже выбирается — на разных число групп может различаться.",
  },
  {
    href: "/faces/video",
    title: "Детекция лиц на видео",
    body: "Загрузить ролик — покадровая сверка каждого взятого кадра с галереей и сводка «кто и когда появился». Есть готовый демо-ролик с людьми из галереи.",
  },
];

export default function FacesHome() {
  return (
    <>
      <Stack gap="md" mb="md">
        {SCENARIOS.map((s) => (
          <Card key={s.href} component={Link} href={s.href} withBorder padding="lg" style={{ textDecoration: "none" }}>
            <Title order={4} mb={4}>
              {s.title}
            </Title>
            <Text size="sm" c="dimmed">
              {s.body}
            </Text>
          </Card>
        ))}
      </Stack>

      <Paper withBorder p="lg" radius="md">
        <Title order={5} mb="xs">
          Что внутри
        </Title>
        <Group gap="xs" wrap="wrap">
          {[
            "детекция SCRFD det_10g",
            "выравнивание ArcFace 112×112",
            "эмбеддинги MobileFaceNet (buffalo_s) и ResNet50 (buffalo_l)",
            "сходство — косинусное",
            "только CPU, без GPU",
          ].map((t) => (
            <Text key={t} size="xs" c="dimmed">
              · {t}
            </Text>
          ))}
        </Group>
      </Paper>
    </>
  );
}
