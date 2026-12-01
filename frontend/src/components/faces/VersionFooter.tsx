"use client";

import { Divider, Stack, Text } from "@mantine/core";
import { useEffect, useState } from "react";

import { getVersion, type VersionInfo } from "@/lib/face";

export function VersionFooter() {
  const [version, setVersion] = useState<VersionInfo | null>(null);

  useEffect(() => {
    getVersion()
      .then(setVersion)
      .catch(() => {
        /* не критично для работы демо */
      });
  }, []);

  if (!version) return null;

  return (
    <Stack gap={2} mt="xl">
      <Divider mb="xs" />
      <Text c="dimmed" size="xs">
        Версия пайплайна <b>{version.version}</b> ({version.date}) · детектор: {version.detector}
      </Text>
      {Object.entries(version.models).map(([name, w]) => (
        <Text c="dimmed" size="xs" key={name}>
          {name} — {w}
        </Text>
      ))}
      <Text c="dimmed" size="xs">
        {version.changes}
      </Text>
    </Stack>
  );
}
