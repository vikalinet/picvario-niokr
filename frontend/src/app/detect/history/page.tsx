"use client";

import { Tabs } from "@mantine/core";

import { CheckHistory } from "@/components/detect/CheckHistory";
import { VideoCheckHistory } from "@/components/detect/VideoCheckHistory";

export default function HistoryPage() {
  return (
    <Tabs defaultValue="images">
      <Tabs.List>
        <Tabs.Tab value="images">Картинки</Tabs.Tab>
        <Tabs.Tab value="videos">Видео</Tabs.Tab>
      </Tabs.List>
      <Tabs.Panel value="images" pt="md">
        <CheckHistory />
      </Tabs.Panel>
      <Tabs.Panel value="videos" pt="md">
        <VideoCheckHistory />
      </Tabs.Panel>
    </Tabs>
  );
}
