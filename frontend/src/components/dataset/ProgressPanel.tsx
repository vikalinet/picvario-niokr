"use client";

// Панель прогресса набора: цели, пригодность для поставки, размеры логотипов
// против эталона, доля рамок, поставленных конвейером без правки.

import {
  Anchor,
  Button,
  Card,
  Collapse,
  Group,
  NumberInput,
  Progress,
  SimpleGrid,
  Stack,
  Table,
  Text,
  Title,
  Tooltip,
} from "@mantine/core";
import { notifications } from "@mantine/notifications";
import { useEffect, useState } from "react";

import { formatNumber, formatPercent } from "@/lib/api";
import { type DatasetStats, datasetApi } from "@/lib/dataset";

interface Props {
  /** Меняется после загрузки или сохранения разметки — сводка перечитывается. */
  version: number;
}

function Goal({ label, value, goal }: { label: string; value: number; goal: number }) {
  return (
    <div>
      <Group justify="space-between" mb={4}>
        <Text size="sm">{label}</Text>
        <Text size="sm" fw={600}>{formatNumber(value)} из {formatNumber(goal)}</Text>
      </Group>
      <Progress value={goal ? Math.min(100, (value / goal) * 100) : 0} size="lg" />
    </div>
  );
}

function Fact({ term, children }: { term: string; children: React.ReactNode }) {
  return (
    <>
      <Text size="sm" c="dimmed">{term}</Text>
      <Text size="sm">{children}</Text>
    </>
  );
}

export function ProgressPanel({ version }: Props) {
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [error, setError] = useState("");
  const [editing, setEditing] = useState(false);
  const [goalImages, setGoalImages] = useState<number | string>(0);
  const [goalBoxes, setGoalBoxes] = useState<number | string>(0);
  const [reload, setReload] = useState(0);

  useEffect(() => {
    let cancelled = false;
    datasetApi.stats()
      .then((data) => {
        if (cancelled) return;
        setStats(data);
        setGoalImages(data.цели.изображений);
        setGoalBoxes(data.цели.рамок);
        setError("");
      })
      .catch((reason) => { if (!cancelled) setError((reason as Error).message); });
    return () => { cancelled = true; };
  }, [version, reload]);

  const saveGoals = async () => {
    try {
      await datasetApi.setGoals(Number(goalImages), Number(goalBoxes));
      setEditing(false);
      setReload((value) => value + 1);
    } catch (reason) {
      notifications.show({ title: "Цели не сохранены", message: (reason as Error).message, color: "red" });
    }
  };

  if (!stats) {
    return (
      <Card withBorder padding="md">
        <Title order={4}>Прогресс</Title>
        <Text size="sm" c={error ? "red" : "dimmed"} mt="sm">{error || "Загрузка…"}</Text>
      </Card>
    );
  }

  const automation = stats.автоматика;
  const sizes = stats.размеры;
  const split = stats.по_выборке;

  return (
    <Card withBorder padding="md">
      <Group justify="space-between" mb="sm">
        <Title order={4}>Прогресс</Title>
        <Tooltip label={stats.цели._о_целях} multiline w={320}>
          <Text size="xs" c="dimmed" style={{ cursor: "help" }}>цели ориентировочные, не измерены</Text>
        </Tooltip>
      </Group>

      <Stack gap="sm">
        <Goal label="Размечено картинок" value={stats.по_статусу.annotated} goal={stats.цели.изображений} />
        <Goal label="Рамок" value={stats.рамок} goal={stats.цели.рамок} />

        <Anchor component="button" size="xs" onClick={() => setEditing((value) => !value)} ta="left">
          {editing ? "Скрыть" : "Изменить цели"}
        </Anchor>
        <Collapse expanded={editing}>
          <Group align="flex-end">
            <NumberInput label="картинок" min={1} value={goalImages} onChange={setGoalImages} w={120} size="xs" />
            <NumberInput label="рамок" min={1} value={goalBoxes} onChange={setGoalBoxes} w={120} size="xs" />
            <Button size="xs" variant="light" onClick={() => void saveGoals()}>Сохранить</Button>
          </Group>
        </Collapse>

        <SimpleGrid cols={2} spacing={4} verticalSpacing={4} style={{ gridTemplateColumns: "max-content 1fr" }}>
          <Fact term="Всего загружено">
            {formatNumber(stats.картинок)} (не размечено {formatNumber(stats.по_статусу.pending)})
          </Fact>
          <Fact term="Логотипа нет в кадре">{formatNumber(stats.по_статусу.rejected)}</Fact>
          <Fact term="Годится для поставки">
            {formatNumber(stats.для_поставки.картинок)} картинок, {formatNumber(stats.для_поставки.рамок)} рамок
          </Fact>
          <Fact term="Обучение / отложено">
            {formatNumber(split.обучение.картинок)} / {formatNumber(split.отложенная.картинок)} картинок
          </Fact>
          <Fact term="Брендов указано">
            {stats.брендов.length
              ? `${stats.брендов.length}: ${stats.брендов.slice(0, 12).join(", ")}${stats.брендов.length > 12 ? "…" : ""}`
              : "пока ни одного — бренд необязателен"}
          </Fact>
          <Fact term="Поставил конвейер без правки">
            {automation.доля_без_правки === null
              ? "ещё нет данных"
              : `${formatPercent(automation.доля_без_правки)} рамок (${formatNumber(automation.принято_без_правки)} из ${formatNumber(automation.в_итоговой_разметке)})`}
          </Fact>
          {automation.кадров > 0 && (
            <Fact term="Правки оператора">
              лишних удалено {automation.по_роду.spurious}, дорисовано {automation.по_роду.missed},
              {" "}поправлено {automation.по_роду.imprecise}
            </Fact>
          )}
        </SimpleGrid>

        <div>
          <Text fw={600} size="sm">Размер логотипов — доля высоты кадра</Text>
          <Text size="xs" c="dimmed" mb={6}>
            Совпадение с эталоном важнее объёма: прошлая попытка дообучения не дала прироста
            именно из-за того, что мелких логотипов в наборе было мало.
          </Text>
          <Stack gap={4}>
            {sizes.ступени.map((label, index) => (
              <Group key={label} gap="sm" wrap="nowrap">
                <Text size="xs" w={78}>{label}</Text>
                <Stack gap={2} style={{ flex: 1 }}>
                  <Tooltip label={`наш набор: ${formatPercent(sizes.доли[index])}`}>
                    <Progress value={sizes.доли[index] * 100 * 2} size="md" />
                  </Tooltip>
                  <Tooltip label={`эталон: ${formatPercent(sizes.эталон.доли[index])}`}>
                    <Progress value={sizes.эталон.доли[index] * 100 * 2} size="md" color="gray" />
                  </Tooltip>
                </Stack>
                <Text size="xs" w={96} ta="right" c="dimmed">
                  {formatPercent(sizes.доли[index])} / {formatPercent(sizes.эталон.доли[index])}
                </Text>
              </Group>
            ))}
          </Stack>
          <Text size="xs" c="dimmed" mt={4}>
            цветная полоса — наш набор (медиана {sizes.медиана === null ? "—" : formatPercent(sizes.медиана)}),
            серая — эталон QMUL-OpenLogo (медиана {formatPercent(sizes.эталон.медиана)})
          </Text>
        </div>

        <div>
          <Text fw={600} size="sm" mb={4}>По праву использования</Text>
          <Table fz="xs" verticalSpacing={2}>
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Право</Table.Th>
                <Table.Th>Для поставки</Table.Th>
                <Table.Th>Картинок</Table.Th>
                <Table.Th>Размечено</Table.Th>
                <Table.Th>Рамок</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {Object.entries(stats.по_праву).filter(([, row]) => row.картинок).map(([key, row]) => (
                <Table.Tr key={key}>
                  <Table.Td>{row.название}</Table.Td>
                  <Table.Td>{row.поставка ? "да" : "нет"}</Table.Td>
                  <Table.Td>{formatNumber(row.картинок)}</Table.Td>
                  <Table.Td>{formatNumber(row.размечено)}</Table.Td>
                  <Table.Td>{formatNumber(row.рамок)}</Table.Td>
                </Table.Tr>
              ))}
              {!stats.картинок && (
                <Table.Tr><Table.Td colSpan={5}>Картинок пока нет</Table.Td></Table.Tr>
              )}
            </Table.Tbody>
          </Table>
        </div>
      </Stack>
    </Card>
  );
}
