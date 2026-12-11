"use client";

import { Card, Container, SimpleGrid, Text, Title } from "@mantine/core";
import Link from "next/link";

import { AppHeader } from "@/components/AppHeader";

export default function Home() {
  return (
    <>
      <AppHeader title="Распознавание логотипов и лиц" chip="модули А и B" />
      <Container size="md" py="xl">
        <Title order={2} mb="md">Разделы</Title>
        <SimpleGrid cols={{ base: 1, sm: 2 }}>
          <Card component={Link} href="/detect" withBorder padding="lg">
            <Text fw={600}>Распознавание логотипов</Text>
            <Text size="sm" c="dimmed" mt={4}>
              Регистрация брендов, проверка картинок и видео, измеренные показатели.
            </Text>
          </Card>
          <Card component={Link} href="/dataset" withBorder padding="lg">
            <Text fw={600}>Сбор набора для дообучения</Text>
            <Text size="sm" c="dimmed" mt={4}>
              Загрузка картинок с правом использования, полуавтоматическая разметка, прогресс к цели.
            </Text>
          </Card>
          {/* Лица — второй домен того же приложения: те же страницы и тот же
              билд, только свой раздел и свой префикс API (/faces). */}
          <Card component={Link} href="/faces" withBorder padding="lg">
            <Text fw={600}>Распознавание лиц</Text>
            <Text size="sm" c="dimmed" mt={4}>
              Модуль B заявки: детекция SCRFD, сходство по MobileFaceNet/ResNet50, поиск и группировка.
            </Text>
          </Card>
          {/* Оба домена сразу: один кадр — люди, логотипы и бренды по описанию. */}
          <Card component={Link} href="/search" withBorder padding="lg">
            <Text fw={600}>Объединённый поиск</Text>
            <Text size="sm" c="dimmed" mt={4}>
              Одна галерея для двух доменов: на кадр — люди и логотипы на нём, по описанию — похожие бренды.
            </Text>
          </Card>
        </SimpleGrid>
      </Container>
    </>
  );
}
