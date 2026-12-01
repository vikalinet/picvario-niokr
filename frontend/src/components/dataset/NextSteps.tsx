"use client";

// «Что делать дальше» на обзоре: следующая работа одной кнопкой, по тому,
// сколько кадров ждут в каждой группе.

import { Button, Card, Group, Stack, Text, Title } from "@mantine/core";
import Link from "next/link";

import { formatNumber } from "@/lib/api";

import { inFilter, useDataset } from "./DatasetContext";

export function NextSteps() {
  const { items } = useDataset();
  const toMark = items.filter((item) => inFilter(item, "to_mark")).length;
  const toReview = items.filter((item) => inFilter(item, "no_logo_check")).length;
  const unsorted = items.filter((item) => inFilter(item, "unsorted")).length;

  return (
    <Card withBorder padding="md">
      <Title order={4} mb="sm">Что дальше</Title>
      {!items.length ? (
        <Group justify="space-between">
          <Text size="sm">Набор пуст — начните с загрузки фото или ZIP-архива.</Text>
          <Button component={Link} href="/dataset/upload">К загрузке</Button>
        </Group>
      ) : (
        <Stack gap="sm">
          <Group justify="space-between">
            <Text size="sm">
              <b>{formatNumber(toMark)}</b> фото с логотипом ждут разметки
              {unsorted ? `, ещё ${formatNumber(unsorted)} не рассортировано` : ""}
            </Text>
            <Button component={Link} href="/dataset/annotate" disabled={!toMark && !unsorted}>
              Размечать
            </Button>
          </Group>
          <Group justify="space-between">
            <Text size="sm"><b>{formatNumber(toReview)}</b> фото без логотипа ждут проверки</Text>
            <Button component={Link} href="/dataset/review" variant="light" disabled={!toReview}>
              Проверить сеткой
            </Button>
          </Group>
        </Stack>
      )}
    </Card>
  );
}
