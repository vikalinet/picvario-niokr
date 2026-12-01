"use client";

import { Stack } from "@mantine/core";

import { BatchHistory } from "@/components/dataset/BatchHistory";
import { useDataset } from "@/components/dataset/DatasetContext";
import { UploadPanel } from "@/components/dataset/UploadPanel";

export default function DatasetUploadPage() {
  const { licences, notifyUploaded } = useDataset();
  return (
    <Stack gap="md" maw={1100}>
      <UploadPanel licences={licences} onUploaded={notifyUploaded} />
      <BatchHistory />
    </Stack>
  );
}
