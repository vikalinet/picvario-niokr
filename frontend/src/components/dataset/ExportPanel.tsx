"use client";

// Выгрузка набора в COCO. Две выгрузки, потому что у картинок разные права:
// «для поставки» — только то, на чём можно обучать веса для заказчика.

import { Alert, Button, Card, Group, List, SimpleGrid, Stack, Text, Title } from "@mantine/core";
import { notifications } from "@mantine/notifications";
import { useEffect, useState } from "react";

import { formatNumber } from "@/lib/api";
import { type CorrectionsReport, type DatasetStats, datasetApi } from "@/lib/dataset";

import { useDataset } from "./DatasetContext";

export function ExportPanel() {
  const { statsVersion, notifySaved } = useDataset();
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [report, setReport] = useState<CorrectionsReport | null>(null);

  useEffect(() => {
    let cancelled = false;
    datasetApi.stats().then((data) => { if (!cancelled) setStats(data); }).catch(() => undefined);
    datasetApi.report().then((data) => { if (!cancelled) setReport(data); }).catch(() => undefined);
    return () => { cancelled = true; };
  }, [statsVersion]);

  const decided = stats ? stats.по_статусу.annotated + stats.по_статусу.rejected : 0;
  const testImages = stats?.по_праву.test_only?.картинок ?? 0;
  const [trashing, setTrashing] = useState(false);

  const trashTests = async () => {
    if (!window.confirm(`Убрать в корзину все картинки «для проверки и демо» (${testImages})? Вернуть можно из корзины.`)) return;
    setTrashing(true);
    try {
      const { trashed } = await datasetApi.trashTestImages();
      notifications.show({ color: "green", message: `В корзину: ${formatNumber(trashed.length)}. Удалить навсегда — в разделе «Корзина».` });
      notifySaved();
    } catch (error) {
      notifications.show({ color: "red", message: error instanceof Error ? error.message : String(error) });
    } finally {
      setTrashing(false);
    }
  };

  return (
    <Stack gap="md" maw={960}>
      <Title order={3}>Выгрузка</Title>

      <SimpleGrid cols={{ base: 1, md: 2 }}>
        <Card withBorder padding="md">
          <Title order={4}>Для поставки</Title>
          <Text size="sm" c="dimmed" mb="sm">
            Только картинки с правом, допускающим коммерческое обучение: архив заказчика,
            собственная съёмка, CC0, CC BY.
          </Text>
          <Text size="sm" mb="md">
            {stats ? `${formatNumber(stats.для_поставки.картинок)} картинок, ${formatNumber(stats.для_поставки.рамок)} рамок` : "…"}
          </Text>
          <Button component="a" href={datasetApi.exportUrl(true)} download>Скачать COCO для поставки</Button>
        </Card>

        <Card withBorder padding="md">
          <Title order={4}>Всё, для исследования</Title>
          <Text size="sm" c="dimmed" mb="sm">
            Включая CC BY-SA и «только исследование». Веса, обученные на этой выгрузке,
            поставлять нельзя.
          </Text>
          <Text size="sm" mb="md">
            {stats ? `${formatNumber(decided)} разобранных картинок, ${formatNumber(stats.рамок)} рамок` : "…"}
          </Text>
          <Button component="a" href={datasetApi.exportUrl(false)} download variant="default">
            Скачать COCO целиком
          </Button>
        </Card>
      </SimpleGrid>

      <Card withBorder padding="md">
        <Title order={4}>Отчёт для аналитика</Title>
        <Text size="sm" c="dimmed" mb="sm">
          По журналу правок: где подсказки ошибаются — по размеру логотипа, бренду и настройке
          конвейера — и каких кадров добрать.
          {report
            ? ` Кадров с подсказкой: ${formatNumber(report.итог.кадров)}, принято без правки: ${
                report.итог.доля_без_правки === null ? "—" : `${Math.round(report.итог.доля_без_правки * 100)} %`
              }.`
            : ""}
        </Text>
        {report && (
          <List size="sm" spacing={4} mb="md">
            {report.рекомендации.map((item) => <List.Item key={item}>{item}</List.Item>)}
          </List>
        )}
        <Group gap="sm">
          <Button component="a" href={datasetApi.reportUrl("md")} download variant="default">
            Скачать отчёт (Markdown)
          </Button>
          <Button component="a" href={datasetApi.reportUrl("csv")} download variant="default">
            Все расхождения (CSV)
          </Button>
        </Group>
      </Card>

      {testImages > 0 && (
        <Card withBorder padding="md">
          <Group justify="space-between">
            <Stack gap={2}>
              <Title order={4}>Картинки для проверки и демо</Title>
              <Text size="sm" c="dimmed">
                {formatNumber(testImages)} шт. — в выгрузки не попадают. До передачи набора заказчику — удалить.
              </Text>
            </Stack>
            <Button color="red" variant="light" loading={trashing} onClick={() => void trashTests()}>
              Убрать все в корзину
            </Button>
          </Group>
        </Card>
      )}

      <Alert variant="light" color="gray" title="Что внутри">
        <List size="sm" spacing={4}>
          <List.Item>
            В выгрузку попадают размеченные кадры и кадры «логотипа нет» — последние как фон, без рамок.
            Неразобранные не попадают.
          </List.Item>
          <List.Item>
            У каждой картинки — поле <code>split</code>: <code>train</code> или <code>holdout</code>.
            Отложенная часть{stats ? ` (${formatNumber(stats.по_выборке.отложенная.картинок)} картинок)` : ""} назначается
            по содержимому файла один раз и в обучение не идёт: на ней меряется прирост.
          </List.Item>
          <List.Item>
            Категория одна — «логотип»; название бренда, если указано, — в поле <code>brand</code> рамки.
          </List.Item>
          <List.Item>
            У каждой картинки — право использования и исходное имя файла, для проверки при поставке.
          </List.Item>
        </List>
      </Alert>
    </Stack>
  );
}
