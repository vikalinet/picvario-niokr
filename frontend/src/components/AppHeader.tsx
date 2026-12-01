"use client";

// Шапка страниц интерфейса.

import { ActionIcon, Anchor, Badge, Group, Text, useMantineColorScheme } from "@mantine/core";
import Link from "next/link";

interface Props {
  title: string;
  chip?: string;
}

export function AppHeader({ title, chip }: Props) {
  const { toggleColorScheme } = useMantineColorScheme();
  return (
    <Group
      justify="space-between"
      px="lg"
      py="sm"
      style={{ borderBottom: "1px solid var(--mantine-color-default-border)" }}
    >
      <Group gap="sm">
        <Anchor component={Link} href="/" underline="never" c="inherit">
          <Text fw={700}>{title}</Text>
        </Anchor>
        {chip && <Badge variant="light">{chip}</Badge>}
      </Group>
      <ActionIcon variant="default" onClick={toggleColorScheme} aria-label="Светлая или тёмная тема">
        ◐
      </ActionIcon>
    </Group>
  );
}
