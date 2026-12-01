"use client";

// Названия брендов в разметке. Переименование меняет название во всех кадрах;
// если новое название уже есть — это слияние: похожие логотипы, подписанные
// по-разному («Милка», «milka», «Milka»), сводятся под одно имя. Открепить
// одну рамку от общего названия — правка названия в ней самой, на холсте.

import { Alert, Autocomplete, Button, Card, Group, Stack, Table, Text, Title } from "@mantine/core";
import { notifications } from "@mantine/notifications";
import { useCallback, useEffect, useState } from "react";

import { formatNumber } from "@/lib/api";
import { type BrandName, datasetApi } from "@/lib/dataset";

import { useDataset } from "./DatasetContext";

function RenameRow({ brand, names, onDone }: { brand: BrandName; names: string[]; onDone: () => void }) {
  const [value, setValue] = useState("");
  const [busy, setBusy] = useState(false);
  const target = value.trim();
  const merge = target !== brand.название && names.includes(target);

  const submit = async () => {
    if (!target || target === brand.название) return;
    setBusy(true);
    try {
      const result = await datasetApi.renameBrand(brand.название, target);
      notifications.show({
        color: "green",
        message: `«${result.было}» → «${result.стало}»: ${formatNumber(result.рамок)} рамок в ${formatNumber(result.кадров)} кадрах`,
      });
      setValue("");
      onDone();
    } catch (error) {
      notifications.show({ color: "red", message: error instanceof Error ? error.message : String(error) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <Table.Tr>
      <Table.Td fw={500}>{brand.название}</Table.Td>
      <Table.Td>{formatNumber(brand.рамок)}</Table.Td>
      <Table.Td>{formatNumber(brand.кадров)}</Table.Td>
      <Table.Td>
        <Group gap="xs" wrap="nowrap">
          <Autocomplete
            size="xs"
            placeholder="новое название"
            data={names.filter((name) => name !== brand.название)}
            value={value}
            onChange={setValue}
            onKeyDown={(event) => { if (event.key === "Enter") void submit(); }}
            aria-label={`Новое название для ${brand.название}`}
            w={200}
          />
          <Button size="xs" variant={merge ? "filled" : "default"} loading={busy} disabled={!target || target === brand.название} onClick={submit}>
            {merge ? "Объединить" : "Переименовать"}
          </Button>
        </Group>
      </Table.Td>
    </Table.Tr>
  );
}

export function BrandNames() {
  const { statsVersion } = useDataset();
  const [brands, setBrands] = useState<BrandName[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    datasetApi.brands()
      .then((data) => { setBrands(data); setError(null); })
      .catch((reason) => setError(reason instanceof Error ? reason.message : String(reason)));
  }, []);

  useEffect(load, [load, statsVersion]);

  const names = brands?.map((brand) => brand.название) ?? [];

  return (
    <Stack gap="md" maw={960}>
      <Title order={3}>Названия</Title>
      <Text size="sm" c="dimmed">
        Переименование меняет название во всех кадрах сразу. Если выбрать уже существующее название —
        два названия объединятся в одно. Чтобы отделить одну рамку от общего названия, поменяйте
        название в ней самой на холсте разметки.
      </Text>

      {error && <Alert color="red" title="Не удалось загрузить названия">{error}</Alert>}

      <Card withBorder padding={0}>
        {brands && brands.length === 0 ? (
          <Text size="sm" c="dimmed" p="md">
            Пока ни одной рамки с названием: все подписаны просто «логотип».
          </Text>
        ) : (
          <Table striped highlightOnHover verticalSpacing="xs">
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Название</Table.Th>
                <Table.Th>Рамок</Table.Th>
                <Table.Th>Кадров</Table.Th>
                <Table.Th>Переименовать во всех кадрах</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {(brands ?? []).map((brand) => (
                <RenameRow key={brand.название} brand={brand} names={names} onDone={load} />
              ))}
            </Table.Tbody>
          </Table>
        )}
      </Card>
    </Stack>
  );
}
