"use client";

// Группировка архива: кто на каких снимках — один и тот же человек. Модель
// сравнивается по ЭМБЕДДИНГАМ, поэтому выбор модели меняет и число групп:
// лёгкая MobileFaceNet grouping'ает грубее, тяжёлая ResNet50 — точнее.

import {
  Alert, Badge, Button, Card, Group, NumberInput, Paper, SegmentedControl, SimpleGrid, Stack, Text, Title,
} from "@mantine/core";
import { useEffect, useState } from "react";

import { PhotoDropzone } from "@/components/PhotoDropzone";
import { FrameBox } from "@/components/FrameBox";
import { getVersion, groupPhotos, type GroupResponse } from "@/lib/face";

const short = (model: string) => model.split("(")[0].trim();
export default function GroupPage() {
  const [files, setFiles] = useState<File[]>([]);
  const [threshold, setThreshold] = useState(0.35);
  const [models, setModels] = useState<string[]>([]);
  const [model, setModel] = useState("");
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<GroupResponse | null>(null);

  useEffect(() => {
    getVersion()
      .then((v) => {
        const keys = Object.keys(v.models);
        setModels(keys);
        setModel(keys[keys.length - 1] ?? "");
      })
      .catch(() => {});
  }, []);

  const faceCount = result ? result.groups.reduce((n, members) => n + members.length, 0) : 0;

  async function go() {
    if (files.length < 2) {
      setStatus("Нужно хотя бы 2 фото — группировать одно лицо не с чем.");
      return;
    }
    setStatus("");
    setBusy(true);
    setResult(null);
    try {
      setResult(await groupPhotos(files, threshold, model));
    } catch (e) {
      setStatus((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Paper withBorder p="lg" radius="md" mb="md">
        <Stack gap="md">
          <Stack gap={2}>
            <Title order={4}>Разложить архив по людям</Title>
            <Text size="xs" c="dimmed">
              Загрузи снимки — сервис сам разложит лица по группам: одинаковые соберутся вместе, разные попадут в
              отдельные группы. Это не поиск по галерее, здесь людей сравниваем только между собой.
            </Text>
          </Stack>

          {models.length > 0 && (
            <Stack gap={4}>
              <Text size="sm" fw={500}>
                Модель сравнения
              </Text>
              <SegmentedControl
                value={model}
                onChange={setModel}
                data={models.map((m) => ({ value: m, label: short(m) }))}
                disabled={busy}
              />
              <Text size="xs" c="dimmed">
                Лёгкая — быстрее и грубее, тяжёлая — медленнее и точнее. На разных моделях число групп может
                различаться.
              </Text>
            </Stack>
          )}

          <Stack gap={6}>
            <Text size="sm" fw={500}>
              Фото
            </Text>
            <PhotoDropzone files={files} onChange={setFiles} disabled={busy} hint="от 2 штук" />
          </Stack>

          <NumberInput
            label="Порог, чтобы посчитать лица одним человеком"
            description="Не откалиброван под конкретный FAR — прикидка; для реальной оценки см. experiments/."
            value={threshold}
            onChange={(v) => setThreshold(Number(v) || 0)}
            step={0.05}
            decimalScale={2}
            min={0}
            max={1}
            disabled={busy}
            w={320}
          />

          <Group>
            <Button onClick={go} loading={busy} disabled={files.length < 2}>
              Сгруппировать
            </Button>
            <Text size="xs" c="dimmed">
              Лиц будет больше, чем файлов: на групповом снимке сравнивается каждое лицо
            </Text>
          </Group>

          {status && (
            <Alert color="yellow">
              {status}
            </Alert>
          )}
        </Stack>
      </Paper>

      {result && (
        <>
          <Paper withBorder p="lg" radius="md" mb="md">
            <Group justify="space-between" wrap="wrap" mb="sm">
              <Title order={4}>Группы</Title>
              <Group gap="xs">
                <Badge size="sm" variant="light">
                  {short(result.model)}
                </Badge>
                <Badge size="sm" variant="light">
                  порог {result.threshold}
                </Badge>
                <Badge size="sm" variant="outline">
                  {result.groups.length} {result.groups.length === 1 ? "группа" : "групп"} · {faceCount} лиц
                </Badge>
              </Group>
            </Group>

            {result.groups.map((members, gi) => (
              <div key={gi} style={{ marginBottom: 16 }}>
                <Text size="sm" fw={500} mb={6}>
                  Человек {gi + 1} · {members.length} {members.length === 1 ? "лицо" : "лиц"}
                  {members.length === 1 ? " — больше ни на одном снимке не повторилось" : ""}
                </Text>
                <SimpleGrid cols={{ base: 3, sm: 5, lg: 7 }}>
                  {members.map((m, mi) => (
                    <Card key={mi} withBorder padding="xs">
                      <img
                        src={m.crop_b64}
                        alt={m.filename}
                        style={{ width: "100%", aspectRatio: "1", objectFit: "cover", borderRadius: 6 }}
                      />
                      <Text size="xs" mt={4} style={{ wordBreak: "break-all" }} lineClamp={1}>
                        {m.filename}
                      </Text>
                      <Text size="xs" c="dimmed">
                        уверенность детекции {m.score}
                      </Text>
                    </Card>
                  ))}
                </SimpleGrid>
              </div>
            ))}
          </Paper>

          <Paper withBorder p="lg" radius="md" mb="md">
            <Title order={5} mb="sm">
              Где кто в кадре
            </Title>
            <Text size="xs" c="dimmed" mb="md">
              Те же фото с рамками: цвет и номер — группа, в которую попало лицо. Наведи курсор на рамку, чтобы увидеть
              подпись; кликни по фото, чтобы рассмотреть крупнее.
            </Text>
            <SimpleGrid cols={{ base: 1, sm: 2 }}>
              {result.photos.map((p, i) => (
                <Card key={i} withBorder padding="sm">
                  {p.frame_b64 ? (
                    <FrameBox
                      frameB64={p.frame_b64}
                      boxes={p.faces.map((f) => ({ bbox_frac: f.bbox_frac, label: `Человек ${f.group}` }))}
                    />
                  ) : (
                    <Alert color="red" withCloseButton={false}>
                      {p.error}
                    </Alert>
                  )}
                  <Text size="xs" c="dimmed" mt={6} style={{ wordBreak: "break-all" }}>
                    {p.filename}
                  </Text>
                </Card>
              ))}
            </SimpleGrid>
          </Paper>
        </>
      )}
    </>
  );
}
