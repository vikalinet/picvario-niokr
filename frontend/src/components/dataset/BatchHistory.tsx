"use client";

// История партий загрузки: что, когда, с каким правом и откуда пришло в набор
// и сколько из этого уже разобрано. Право записано и на каждой картинке, но
// для проверки прав при поставке нужен взгляд по загрузкам, а не по файлам.

import { Badge, Card, Group, Progress, Table, Text, Title, Tooltip } from "@mantine/core";
import { useEffect, useState } from "react";

import { formatNumber } from "@/lib/api";
import { type Batch, datasetApi } from "@/lib/dataset";

import { useDataset } from "./DatasetContext";

const formatDate = (iso: string) =>
  new Date(iso).toLocaleString("ru-RU", { day: "2-digit", month: "2-digit", year: "numeric", hour: "2-digit", minute: "2-digit" });

function source(batch: Batch): string {
  const parts = [...batch.файлы];
  if (batch.картинок_отдельно) parts.push(`${formatNumber(batch.картинок_отдельно)} картинок отдельно`);
  return parts.join(", ") || "—";
}

export function BatchHistory() {
  const { listingVersion, statsVersion } = useDataset();
  const [batches, setBatches] = useState<Batch[] | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    datasetApi.batches()
      .then(({ batches: data }) => { if (!cancelled) { setBatches(data); setError(""); } })
      .catch((reason) => { if (!cancelled) setError((reason as Error).message); });
    return () => { cancelled = true; };
  }, [listingVersion, statsVersion]);

  return (
    <Card withBorder padding="md">
      <Group justify="space-between" mb="sm">
        <Title order={4}>История загрузок</Title>
        <Text size="xs" c="dimmed">новые сверху</Text>
      </Group>
      {!batches && <Text size="sm" c={error ? "red" : "dimmed"}>{error || "Загрузка…"}</Text>}
      {batches && !batches.length && <Text size="sm" c="dimmed">Загрузок пока не было.</Text>}
      {batches && batches.length > 0 && (
        <Table.ScrollContainer minWidth={720}>
          <Table fz="sm" verticalSpacing={6} highlightOnHover>
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Когда</Table.Th>
                <Table.Th>Право</Table.Th>
                <Table.Th>Откуда</Table.Th>
                <Table.Th>Принято</Table.Th>
                <Table.Th w={220}>Разобрано</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {batches.map((batch) => {
                const done = batch.размечено + batch.без_логотипа;
                return (
                  <Table.Tr key={batch.id}>
                    <Table.Td>
                      <Text size="sm">{formatDate(batch.создана)}</Text>
                      {batch.восстановлена && (
                        <Tooltip label="Загружено до учёта партий: сведено по праву, дню и пометке" multiline w={260}>
                          <Text size="xs" c="dimmed" style={{ cursor: "help" }}>до учёта партий</Text>
                        </Tooltip>
                      )}
                    </Table.Td>
                    <Table.Td>
                      <Group gap={6} wrap="nowrap">
                        <Text size="sm">{batch.право_название}</Text>
                        {!batch.поставка && <Badge size="xs" color="orange" variant="light">не для поставки</Badge>}
                      </Group>
                      {batch.пометка && <Text size="xs" c="dimmed">{batch.пометка}</Text>}
                    </Table.Td>
                    <Table.Td><Text size="xs" lineClamp={2} title={source(batch)}>{source(batch)}</Text></Table.Td>
                    <Table.Td>
                      <Text size="sm">{formatNumber(batch.картинок)}</Text>
                      {(batch.дубли > 0 || batch.отклонено > 0) && (
                        <Text size="xs" c="dimmed">
                          {batch.дубли ? `дублей ${formatNumber(batch.дубли)}` : ""}
                          {batch.дубли && batch.отклонено ? " · " : ""}
                          {batch.отклонено ? `отклонено ${formatNumber(batch.отклонено)}` : ""}
                        </Text>
                      )}
                    </Table.Td>
                    <Table.Td>
                      <Progress.Root size="md">
                        <Progress.Section value={batch.картинок ? (batch.размечено / batch.картинок) * 100 : 0} color="teal" />
                        <Progress.Section value={batch.картинок ? (batch.без_логотипа / batch.картинок) * 100 : 0} color="orange" />
                      </Progress.Root>
                      <Text size="xs" c="dimmed" mt={2}>
                        {formatNumber(done)} из {formatNumber(batch.картинок)}: размечено {formatNumber(batch.размечено)},
                        без логотипа {formatNumber(batch.без_логотипа)}
                        {batch.в_корзине ? `, в корзине ${formatNumber(batch.в_корзине)}` : ""}
                        {batch.удалено ? `, удалено ${formatNumber(batch.удалено)}` : ""}
                      </Text>
                    </Table.Td>
                  </Table.Tr>
                );
              })}
            </Table.Tbody>
          </Table>
        </Table.ScrollContainer>
      )}
    </Card>
  );
}
