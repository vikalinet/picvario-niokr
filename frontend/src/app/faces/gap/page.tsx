"use client";

import { Group, Paper, Stack, Text } from "@mantine/core";
import { useEffect, useState } from "react";

import { getGap, type GapInfo } from "@/lib/face";

const GROUP_LABEL_RU: Record<string, string> = {
  asian_females: "азиатки",
  asian_males: "азиаты",
  black_females: "африканки",
  black_males: "африканцы",
  indian_females: "индианки",
  indian_males: "индийцы",
  white_females: "белые женщины",
  white_males: "белые мужчины",
};

const COLORS = ["#2a78d6", "#eb6834", "#1baf7a"];

export default function GapPage() {
  const [data, setData] = useState<GapInfo | null>(null);

  useEffect(() => {
    getGap().then(setData);
  }, []);

  if (!data) return <Text c="dimmed">загружаю...</Text>;

  const modelNames = Object.keys(data.models);
  const order = [...data.groups.keys()].sort((a, b) => {
    const avg = (i: number) => modelNames.reduce((s, m) => s + data.models[m][i], 0) / modelNames.length;
    return avg(a) - avg(b);
  });

  return (
    <Paper withBorder p="lg" radius="md" mb="md">
      <Text fw={600} mb="sm">
        Разрыв между подгруппами (TAR@FAR=10⁻³)
      </Text>
      <Text c="dimmed" size="xs" mb="md">
        Это не живой расчёт на твоих фото — подгруппы (этничность×пол) у загруженных фото неизвестны. Это замер на
        BFW (20 тыс. фото, A10), тот же, что в статус-доке.
      </Text>

      <Text size="sm" mb="sm">
        Разрыв (худшая минус лучшая подгруппа), цель заявки ≤ {data.target_pp} п.п.:{" "}
        {modelNames.map((m, i) => (
          <span key={m}>
            {i > 0 && " · "}
            {m}:{" "}
            <b style={{ color: data.gap_pp[m] > data.target_pp ? "var(--mantine-color-red-6)" : undefined }}>
              {data.gap_pp[m]} п.п.
            </b>
          </span>
        ))}
        <br />
        <Text component="span" c="dimmed">
          Источник: {data.source}
        </Text>
      </Text>

      <Group gap="lg" mb="md">
        {modelNames.map((m, i) => (
          <Group key={m} gap={6}>
            <span style={{ width: 9, height: 9, borderRadius: "50%", background: COLORS[i], display: "inline-block" }} />
            <Text size="xs" c="dimmed">
              {m}
            </Text>
          </Group>
        ))}
      </Group>

      <Stack gap={0}>
        {order.map((i) => {
          const group = data.groups[i];
          return (
            <Group key={group} wrap="nowrap" gap="md" py={5} style={{ borderTop: "1px solid var(--mantine-color-default-border)" }}>
              <Text size="sm" w={120}>
                {GROUP_LABEL_RU[group] ?? group}
              </Text>
              <Stack gap={2} style={{ flex: 1 }}>
                {modelNames.map((m, mi) => {
                  const v = data.models[m][i];
                  return (
                    <Group key={m} wrap="nowrap" gap={8}>
                      <div style={{ flex: 1, height: 7, background: "var(--mantine-color-default-border)", borderRadius: 3, position: "relative" }}>
                        <div style={{ position: "absolute", inset: 0, width: `${v}%`, background: COLORS[mi], borderRadius: 3 }} />
                      </div>
                      <Text size="xs" c="dimmed" w={32} ta="right">
                        {v.toFixed(1)}
                      </Text>
                    </Group>
                  );
                })}
              </Stack>
            </Group>
          );
        })}
      </Stack>
    </Paper>
  );
}
