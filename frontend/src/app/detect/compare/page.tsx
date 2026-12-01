"use client";

import { Anchor, Stack, Text } from "@mantine/core";
import Link from "next/link";

import { ComparePanel } from "@/components/detect/ComparePanel";
import { useDetect } from "@/components/detect/DetectContext";

export default function ComparePage() {
  const { classes } = useDetect();

  return (
    <Stack gap="md">
      {classes.length === 0 ? (
        <Text c="dimmed" py="lg">
          Сначала добавьте хотя бы один бренд на странице{" "}
          <Anchor component={Link} href="/detect/brands">«Логотипы»</Anchor> — сравнивать нечего.
        </Text>
      ) : (
        <ComparePanel />
      )}
    </Stack>
  );
}
