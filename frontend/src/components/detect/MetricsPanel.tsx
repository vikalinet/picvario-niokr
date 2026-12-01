"use client";

// Измеренные показатели последних прогонов — перенесено из web/app.js
// (loadMetrics, buildMetricsTable). Числа на РЕАЛЬНЫХ фотографиях, не на
// синтетике — см. routes_web.py::CONFIGURATIONS.

import { Card, Table, Text, Title } from "@mantine/core";
import { useEffect, useState } from "react";

import { type MetricsConfiguration, detectApi, formatNumberOrDash, formatPercentOrDash } from "@/lib/detect";

const ROWS: { key: keyof MetricsConfiguration; title: string; percent: boolean }[] = [
  { key: "classification_accuracy", title: "Точность сопоставления", percent: true },
  { key: "mAP", title: "mAP@0.5", percent: false },
  { key: "recall", title: "Полнота", percent: true },
  { key: "precision", title: "Точность", percent: true },
  { key: "proposal_recall", title: "Полнота предложений", percent: true },
];

function bestIndex(configurations: MetricsConfiguration[], key: keyof MetricsConfiguration): number {
  return configurations.reduce((best, item, index) => {
    const current = item[key] as number | null;
    const leader = configurations[best][key] as number | null;
    if (current == null) return best;
    if (leader == null) return index;
    return current > leader ? index : best;
  }, 0);
}

export function MetricsPanel() {
  const [configurations, setConfigurations] = useState<MetricsConfiguration[] | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    detectApi.loadMetrics()
      .then((response) => setConfigurations(response.configurations))
      .catch(() => setError(true));
  }, []);

  return (
    <Card withBorder padding="md">
      <Title order={4} mb="xs">Измеренные показатели</Title>
      <Text size="xs" c="dimmed" mb="sm">последний прогон испытаний · data/results</Text>

      {error && <Text c="dimmed">Не удалось загрузить показатели.</Text>}
      {!error && configurations === null && <Text c="dimmed">Загрузка…</Text>}
      {configurations?.length === 0 && (
        <Text c="dimmed">Сводки испытаний не найдены. Запустите scripts/run_experiment.py.</Text>
      )}
      {configurations && configurations.length > 0 && (
        <>
          <Table.ScrollContainer minWidth={420}>
            <Table withTableBorder={false}>
              <Table.Caption>
                {configurations.every((item) => item.images === configurations[0].images)
                  ? `Реальные фотографии: ${configurations[0].images} кадров, ${configurations[0].classes} брендов, `
                    + `${configurations[0].objects ?? "—"} размеченных объектов`
                  : "Реальные фотографии; выборки прогонов различаются по числу кадров — столбцы между собой не сравнимы"}
              </Table.Caption>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th></Table.Th>
                  {configurations.map((item) => <Table.Th key={item.tag}>{item.title}</Table.Th>)}
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {ROWS.map(({ key, title, percent }) => {
                  const best = bestIndex(configurations, key);
                  return (
                    <Table.Tr key={key}>
                      <Table.Td>{title}</Table.Td>
                      {configurations.map((item, index) => (
                        <Table.Td key={item.tag} fw={index === best ? 700 : undefined}>
                          {percent ? formatPercentOrDash(item[key] as number | null) : formatNumberOrDash(item[key] as number | null)}
                        </Table.Td>
                      ))}
                    </Table.Tr>
                  );
                })}
              </Table.Tbody>
            </Table>
          </Table.ScrollContainer>
          <Text size="xs" c="dimmed" mt="sm">
            Целевые значения ТЗ: mAP@0.5 ≥ 0,78 · FPR ≤ 2 % · ввод логотипа ≤ 5 мин/класс.
            Измерения выполнены на CPU, без дообучения моделей.
          </Text>
        </>
      )}
    </Card>
  );
}
