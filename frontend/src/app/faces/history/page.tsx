"use client";

import { Button, Paper, Table, Title } from "@mantine/core";
import { useCallback, useEffect, useState } from "react";

import { getResults, type HistoryEntry } from "@/lib/face";

export default function HistoryPage() {
  const [results, setResults] = useState<HistoryEntry[]>([]);

  const refresh = useCallback(() => {
    getResults().then((data) => setResults(data.results));
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  return (
    <Paper withBorder p="lg" radius="md" mb="md">
      <Title order={4} mb="sm">
        Последние запросы
      </Title>
      <Button variant="outline" size="xs" mb="md" onClick={refresh}>
        Обновить
      </Button>
      <Table>
        <Table.Thead>
          <Table.Tr>
            <Table.Th></Table.Th>
            <Table.Th>Время (UTC)</Table.Th>
            <Table.Th>Режим</Table.Th>
            <Table.Th>Итог</Table.Th>
            <Table.Th>Версия</Table.Th>
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {results.map((r, i) => (
            <Table.Tr key={i}>
              <Table.Td>
                {r.thumb_b64 && (
                  <img src={r.thumb_b64} style={{ width: 48, height: 48, objectFit: "cover", borderRadius: 6 }} alt="" />
                )}
              </Table.Td>
              <Table.Td>{r.timestamp}</Table.Td>
              <Table.Td>{r.kind}</Table.Td>
              <Table.Td>{r.summary}</Table.Td>
              <Table.Td>{r.model_version}</Table.Td>
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
    </Paper>
  );
}
