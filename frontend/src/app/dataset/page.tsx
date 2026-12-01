"use client";

import { SimpleGrid, Stack } from "@mantine/core";

import { useDataset } from "@/components/dataset/DatasetContext";
import { NextSteps } from "@/components/dataset/NextSteps";
import { ProgressPanel } from "@/components/dataset/ProgressPanel";
import { IssuesPanel, NextToAnnotate } from "@/components/dataset/SelfLearningPanel";

export default function DatasetOverviewPage() {
  const { statsVersion } = useDataset();
  return (
    <SimpleGrid cols={{ base: 1, lg: 2 }} spacing="md">
      <Stack gap="md">
        <NextSteps />
        <NextToAnnotate />
        <IssuesPanel />
      </Stack>
      <ProgressPanel version={statsVersion} />
    </SimpleGrid>
  );
}
