"use client";

// Звенья самообучения на обзоре набора: какие ошибки сейчас актуальны (что не
// так, что делать, пример кадра) и какие кадры размечать следующими. Обе
// карточки — по данным сервиса (/api/dataset/issues и /next), без моделей.

import { Alert, Badge, Button, Card, Group, Image, List, Stack, Text, Title } from "@mantine/core";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";

import { formatNumber } from "@/lib/api";
import { type IssuesResponse, type NextResponse, datasetApi } from "@/lib/dataset";

import { useDataset } from "./DatasetContext";

function useOpenFrame() {
  const { requestOpen } = useDataset();
  const router = useRouter();
  return useCallback(
    (key: string) => {
      requestOpen(key);
      router.push("/dataset/annotate");
    },
    [requestOpen, router],
  );
}

export function IssuesPanel() {
  const { statsVersion } = useDataset();
  const openFrame = useOpenFrame();
  const [data, setData] = useState<IssuesResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    datasetApi.issues()
      .then((result) => { if (!cancelled) setData(result); })
      .catch((reason) => { if (!cancelled) setError(reason instanceof Error ? reason.message : String(reason)); });
    return () => { cancelled = true; };
  }, [statsVersion]);

  return (
    <Card withBorder padding="md">
      <Title order={4}>Актуальные проблемы</Title>
      <Text size="sm" c="dimmed" mb="sm">
        По журналу правок: где подсказки ошибаются сейчас и что сделать, чтобы модель стала лучше.
      </Text>
      {error && <Alert color="red">{error}</Alert>}
      {data?.предварительно && (
        <Alert color="yellow" variant="light" mb="sm">
          В журнале {formatNumber(data.кадров_в_журнале)} кадров с подсказкой — выводы предварительные,
          надёжнее после 30.
        </Alert>
      )}
      {data && !data.проблемы.length && (
        <Text size="sm">Явных проблем нет — продолжайте разметку с подсказками.</Text>
      )}
      <Stack gap="lg">
        {data?.проблемы.map((issue) => (
          <Stack key={`${issue.код}-${issue.проблема}`} gap={6}>
            <Text fw={600} size="sm">{issue.проблема}</Text>
            <Text size="sm"><b>Что делать:</b> {issue.что_делать}</Text>
            {issue.пример && (
              <Group align="flex-start" gap="sm" wrap="nowrap">
                <Image
                  src={datasetApi.exampleUrl(issue.пример.key, issue.пример.bbox)}
                  alt={`Пример: ${issue.пример.подпись}`}
                  w={220}
                  radius="sm"
                />
                <Stack gap={4}>
                  <Text size="xs" c="dimmed">Пример: {issue.пример.подпись}</Text>
                  <Text size="xs" c="dimmed">{issue.пример.имя}</Text>
                  <Button size="xs" variant="light" onClick={() => openFrame(issue.пример!.key)}>
                    Открыть кадр
                  </Button>
                </Stack>
              </Group>
            )}
          </Stack>
        ))}
      </Stack>
    </Card>
  );
}

export function NextToAnnotate() {
  const { statsVersion } = useDataset();
  const openFrame = useOpenFrame();
  const [data, setData] = useState<NextResponse | null>(null);

  useEffect(() => {
    let cancelled = false;
    datasetApi.next(5).then((result) => { if (!cancelled) setData(result); }).catch(() => undefined);
    return () => { cancelled = true; };
  }, [statsVersion]);

  if (!data || !data.кадры.length) return null;
  return (
    <Card withBorder padding="md">
      <Group justify="space-between" mb={4}>
        <Title order={4}>Что размечать следующим</Title>
        <Button size="xs" onClick={() => openFrame(data.кадры[0].key)}>Размечать по очереди</Button>
      </Group>
      <Text size="sm" c="dimmed" mb="sm">
        Кадры, разметка которых больше всего добавит модели. Всего в очереди: {formatNumber(data.всего)}.
      </Text>
      <Stack gap="sm">
        {data.кадры.map((frame) => (
          <Group key={frame.key} align="flex-start" gap="sm" wrap="nowrap">
            <Image src={datasetApi.thumbUrl(frame.key)} alt={frame.имя} w={96} h={72} fit="cover" radius="sm" />
            <Stack gap={2} style={{ flex: 1 }}>
              <Group gap={6}>
                <Badge size="sm" variant="light">польза {frame.польза}</Badge>
                <Text size="xs" c="dimmed">{frame.имя}</Text>
              </Group>
              <List size="xs" spacing={0}>
                {frame.причины.map((reason) => <List.Item key={reason}>{reason}</List.Item>)}
              </List>
            </Stack>
            <Button size="xs" variant="subtle" onClick={() => openFrame(frame.key)}>Открыть</Button>
          </Group>
        ))}
      </Stack>
    </Card>
  );
}
