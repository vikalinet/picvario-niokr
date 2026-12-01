"use client";

import {
  Alert, Anchor, Button, Card, FileInput, Group, NumberInput, Paper, ScrollArea, SimpleGrid, Table, Text, Title,
} from "@mantine/core";
import { useEffect, useRef, useState } from "react";

import { FrameBox } from "@/components/FrameBox";
import { fetchDemoFile, getDemoSamples, type DemoVideo } from "@/lib/demo";
import {
  exportCsvUrl, exportJsonUrl, formatMs, jobStatus, submitVideo, type VideoFrame, type VideoJob,
} from "@/lib/video";

export default function VideoPage() {
  const [file, setFile] = useState<File | null>(null);
  const [threshold, setThreshold] = useState(0.35);
  const [sampledFps, setSampledFps] = useState(1);
  const [job, setJob] = useState<VideoJob | null>(null);
  const [frames, setFrames] = useState<VideoFrame[]>([]);
  const [status, setStatus] = useState("");
  const [sample, setSample] = useState<DemoVideo | null>(null);
  const cancelRef = useRef(false);

  useEffect(() => () => {
    cancelRef.current = true;
  }, []);

  useEffect(() => {
    getDemoSamples()
      .then((data) => setSample(data.video))
      .catch(() => setSample(null));
  }, []);

  async function runVideo(media: File) {
    cancelRef.current = false;
    setFrames([]);
    setJob(null);
    setStatus("запись принята, идёт разбор…");

    try {
      let state = await submitVideo(media, threshold, sampledFps);
      setJob(state);
      const collected: VideoFrame[] = [];

      while (state.status === "queued" || state.status === "processing") {
        if (cancelRef.current) return;
        await new Promise((r) => setTimeout(r, 800));
        state = await jobStatus(state.job_id, collected.length);
        collected.push(...state.frames);
        setFrames([...collected]);
        setJob(state);
        setStatus(`обработка: ${state.status}… (${collected.length} кадров)`);
      }

      if (state.status !== "done") {
        setStatus(`не удалось обработать запись: ${state.error ?? "неизвестная ошибка"}`);
        return;
      }
      setStatus("");
    } catch (e) {
      setStatus("ошибка: " + (e as Error).message);
    }
  }

  async function go() {
    if (!file) {
      setStatus("выбери видеофайл");
      return;
    }
    await runVideo(file);
  }

  async function useSample() {
    if (!sample) return;
    setStatus("беру демо-ролик...");
    try {
      const media = await fetchDemoFile(sample.url, "demo_clip.mp4");
      setFile(media);
      await runVideo(media);
    } catch (e) {
      setStatus("ошибка: " + (e as Error).message);
    }
  }

  return (
    <>
      <Paper withBorder p="lg" radius="md" mb="md">
        <Title order={4} mb="sm">
          Распознавание на видео
        </Title>
        <Text c="dimmed" size="xs" mb="sm">
          Покадровая сверка с галереей на прореженных кадрах — не непрерывный трек лица между кадрами (его в
          проекте пока нет).
        </Text>
        <Group align="flex-end" wrap="wrap">
          <FileInput placeholder="видео" accept="video/*" value={file} onChange={setFile} w={220} />
          <NumberInput label="порог сходства" value={threshold} onChange={(v) => setThreshold(Number(v) || 0)} step={0.05} min={-1} max={1} w={140} />
          <NumberInput label="кадров/с для разбора" value={sampledFps} onChange={(v) => setSampledFps(Number(v) || 1)} step={0.5} min={0.5} max={10} w={160} />
          <Button onClick={go}>Разобрать</Button>
          {sample && (
            <Button variant="light" onClick={useSample}>
              Демо-ролик
            </Button>
          )}
        </Group>
        {sample && (
          <Text size="xs" c="dimmed" mt={6}>
            Демо-ролик: {sample.label}
          </Text>
        )}
        <Text c="dimmed" size="sm" mt="sm">
          {status}
        </Text>
      </Paper>

      {job && job.log.length > 0 && (
        <Paper withBorder p="lg" radius="md" mb="md">
          <Title order={5} mb="xs">
            Ход разбора
          </Title>
          <ScrollArea h={120}>
            {job.log.map((line, i) => (
              <Text key={i} size="xs" c="dimmed">
                {line}
              </Text>
            ))}
          </ScrollArea>
        </Paper>
      )}

      {job?.status === "done" && job.presence && (
        <Paper withBorder p="lg" radius="md" mb="md">
          <Group justify="space-between" mb="sm">
            <Title order={5}>Кто и когда появился</Title>
            <Group gap="xs">
              <Anchor href={exportJsonUrl(job.job_id)} target="_blank" size="xs">
                экспорт JSON
              </Anchor>
              <Anchor href={exportCsvUrl(job.job_id)} target="_blank" size="xs">
                экспорт CSV
              </Anchor>
            </Group>
          </Group>
          {job.presence.length === 0 ? (
            <Text c="dimmed" size="sm">
              никто из галереи не узнан
            </Text>
          ) : (
            <Table>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Имя</Table.Th>
                  <Table.Th>Первое появление</Table.Th>
                  <Table.Th>Последнее появление</Table.Th>
                  <Table.Th>Кадров</Table.Th>
                  <Table.Th>Лучшее сходство</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {job.presence.map((p) => (
                  <Table.Tr key={p.name}>
                    <Table.Td>{p.name}</Table.Td>
                    <Table.Td>{formatMs(p.first_seen_ms)}</Table.Td>
                    <Table.Td>{formatMs(p.last_seen_ms)}</Table.Td>
                    <Table.Td>{p.frames_present}</Table.Td>
                    <Table.Td>{p.best_sim.toFixed(3)}</Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          )}
        </Paper>
      )}

      {job?.status === "failed" && (
        <Alert color="red" mb="md">
          {job.error}
        </Alert>
      )}

      {frames.length > 0 && (
        <Paper withBorder p="lg" radius="md" mb="md">
          <Title order={5} mb="sm">
            Кадры ({frames.length})
          </Title>
          <SimpleGrid cols={{ base: 2, sm: 4 }}>
            {frames.map((f, i) => (
              <Card key={i} withBorder padding="xs">
                <FrameBox
                  frameB64={f.frame_b64}
                  boxes={f.faces.map((face) => ({
                    bbox_frac: face.bbox_frac,
                    label: face.match ? face.match.name : "не узнан",
                    unmatched: !face.match,
                  }))}
                />
                <Text size="xs" c="dimmed" mt={4}>
                  {formatMs(f.timestamp_ms)}
                </Text>
              </Card>
            ))}
          </SimpleGrid>
        </Paper>
      )}
    </>
  );
}
