"use client";

import { Anchor, Stack, Tabs, Text } from "@mantine/core";
import Link from "next/link";
import { useState } from "react";

import { useDetect } from "@/components/detect/DetectContext";
import { ImageDetect } from "@/components/detect/ImageDetect";
import { PresetDetectorSelect } from "@/components/detect/PresetDetectorSelect";
import { VideoDetect } from "@/components/detect/VideoDetect";

export default function CheckPage() {
  const { classes } = useDetect();
  const [rerunKey, setRerunKey] = useState(0);
  const [switchError, setSwitchError] = useState<string | null>(null);
  const ready = classes.length > 0;

  return (
    <Stack gap="md">
      <PresetDetectorSelect
        disabled={false}
        onChanged={() => setRerunKey((value) => value + 1)}
        onError={setSwitchError}
      />
      {switchError && <Text size="sm" c="red">{switchError}</Text>}

      {!ready ? (
        <Text c="dimmed" py="lg">
          Сначала добавьте хотя бы один бренд на странице{" "}
          <Anchor component={Link} href="/detect/brands">«Логотипы»</Anchor> — искать пока не из чего.
        </Text>
      ) : (
        <Tabs defaultValue="image">
          <Tabs.List>
            <Tabs.Tab value="image">Обработка картинки</Tabs.Tab>
            <Tabs.Tab value="video">Обработка видео</Tabs.Tab>
          </Tabs.List>
          <Tabs.Panel value="image" pt="md">
            <ImageDetect disabled={false} rerunKey={rerunKey} />
          </Tabs.Panel>
          <Tabs.Panel value="video" pt="md">
            <VideoDetect disabled={false} />
          </Tabs.Panel>
        </Tabs>
      )}
    </Stack>
  );
}
