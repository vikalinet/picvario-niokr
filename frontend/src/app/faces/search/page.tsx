"use client";

// Поиск по галерее, отдельно от её наполнения. Модель выбирается здесь же:
// решение «узнан / не узнан» принимается по выбранной модели, а все три
// сходства показываются в карточке — видно, насколько ответ устойчив.

import {
  Badge, Button, Card, Group, NumberInput, Paper, SegmentedControl, SimpleGrid, Stack, Text, Title,
} from "@mantine/core";
import { useEffect, useState } from "react";
import Link from "next/link";

import { PhotoDropzone } from "@/components/PhotoDropzone";
import { FrameBox } from "@/components/FrameBox";
import { fetchDemoFile, getDemoSamples, type DemoPhoto } from "@/lib/demo";
import { getVersion, searchPhoto, type SearchResponse } from "@/lib/face";

const short = (model: string) => model.split("(")[0].trim();

export default function SearchPage() {
  const [files, setFiles] = useState<File[]>([]);
  const [threshold, setThreshold] = useState(0.35);
  const [models, setModels] = useState<string[]>([]);
  const [model, setModel] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [samples, setSamples] = useState<DemoPhoto[]>([]);

  useEffect(() => {
    getVersion()
      .then((v) => {
        const keys = Object.keys(v.models);
        setModels(keys);
        setModel(keys[keys.length - 1] ?? "");
      })
      .catch(() => {});
    getDemoSamples()
      .then((data) => setSamples(data.photos))
      .catch(() => setSamples([]));
  }, []);

  async function runSearch(query: File) {
    setError("");
    setBusy(true);
    setResult(null);
    try {
      const data = await searchPhoto(query, threshold, model);
      if (data.error) {
        setError(data.error);
        return;
      }
      setResult(data);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function go() {
    if (!files.length) {
      setError("Выбери фото, по которому ищем.");
      return;
    }
    await runSearch(files[0]);
  }

  async function takeSample(sample: DemoPhoto) {
    setError("");
    setBusy(true);
    try {
      const media = await fetchDemoFile(sample.url, `${sample.id}.jpg`);
      setFiles([media]);
      await runSearch(media);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  // Подписи к рамкам — по модели, реально участвовавшей в решении (её вернул
  // сервер), а не по текущему выбору в форме.
  const answerModel = result?.heavy_model ?? model;
  const boxes = result?.frame_b64
    ? result.faces.map((f) => ({
        bbox_frac: f.bbox_frac,
        label: f.match ? `${f.match.name} · ${f.match.sims[answerModel].toFixed(3)}` : "не найден",
        unmatched: !f.match,
      }))
    : [];

  return (
    <>
      <Paper withBorder p="lg" radius="md" mb="md">
        <Stack gap="md">
          <Stack gap={2}>
            <Title order={4}>Найти человека по фото</Title>
            <Text size="xs" c="dimmed">
              Загрузи снимок — сервис найдёт на нём все лица и покажет, кто из галереи ближе всего.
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
                Решение «узнан / не узнан» принимается по выбранной модели; сходства по всем моделям видно в
                карточках результата.
              </Text>
            </Stack>
          )}

          <NumberInput
            label="Порог сходства"
            description="Ниже — больше ложных узнаваний, выше — чаще «не найден»."
            value={threshold}
            onChange={(v) => setThreshold(Number(v) || 0)}
            step={0.05}
            decimalScale={2}
            min={0}
            max={1}
            disabled={busy}
            w={200}
          />

          <Stack gap={6}>
            <Text size="sm" fw={500}>
              Фото запроса
            </Text>
            <PhotoDropzone files={files} onChange={(v) => setFiles(v.slice(0, 1))} disabled={busy} hint="одно фото" />
            {files.length > 1 && (
              <Text size="xs" c="yellow">
                Искать будет только по первому фото — лишние убери.
              </Text>
            )}
          </Stack>

          <Group>
            <Button onClick={go} loading={busy} disabled={files.length === 0}>
              Найти
            </Button>
          </Group>

          {samples.length > 0 && (
            <Stack gap={6}>
              <Text size="xs" c="dimmed">
                Нет своих фото — возьми готовое (это люди из галереи, но в других ракурсах):
              </Text>
              <Group gap="xs">
                {samples.map((s) => (
                  <Button key={s.id} size="sm" variant="light" onClick={() => takeSample(s)} disabled={busy}>
                    {s.label}
                  </Button>
                ))}
              </Group>
            </Stack>
          )}

          {error && (
            <Paper withBorder p="sm" radius="md" style={{ borderColor: "var(--mantine-color-red-6)" }}>
              <Text size="sm">
                {error}{" "}
                {error.includes("галерея пуста") && (
                  <Link href="/faces/gallery" style={{ textDecoration: "underline" }}>
                    Добавить людей →
                  </Link>
                )}
              </Text>
            </Paper>
          )}
        </Stack>
      </Paper>

      {result && result.frame_b64 && (
        <Paper withBorder p="lg" radius="md" mb="md">
          <Group justify="space-between" wrap="wrap" mb="sm">
            <Title order={4}>Результат</Title>
            <Group gap="xs">
              <Badge size="sm" variant="light">
                {short(answerModel)}
              </Badge>
              <Badge size="sm" variant="light">
                порог {result.threshold}
              </Badge>
              <Badge size="sm" variant="outline">
                лиц в кадре: {result.faces.length}
              </Badge>
            </Group>
          </Group>

          <Text size="xs" c="dimmed" mb="md">
            Наведи курсор на рамку, чтобы увидеть имя и сходство; кликни по фото, чтобы рассмотреть крупнее.
          </Text>
          <FrameBox frameB64={result.frame_b64} boxes={boxes} />

          {result.faces.some((f) => f.match) ? (
            <SimpleGrid cols={{ base: 2, sm: 4 }} mt="md">
              {result.faces
                .filter((f) => f.match)
                .map((f, i) => (
                  <Card key={i} withBorder padding="xs">
                    {f.match!.crop_b64 && (
                      <img
                        src={f.match!.crop_b64}
                        alt={f.match!.name}
                        style={{ width: "100%", aspectRatio: "1", objectFit: "cover", borderRadius: 6 }}
                      />
                    )}
                    <Text size="sm" fw={600} mt={8} style={{ wordBreak: "break-all" }}>
                      {f.match!.name}
                    </Text>
                    <Text size="xs" c="dimmed">
                      {f.match!.n_photos} эталон{f.match!.n_photos === 1 ? "" : "ов"} в галерее
                    </Text>
                    <Stack gap={0} mt={4}>
                      {Object.entries(f.match!.sims).map(([m, v]) => {
                        const used = m === answerModel;
                        return (
                          <Group key={m} gap={6} wrap="nowrap">
                            <Text size="xs" c={used ? undefined : "dimmed"} fw={used ? 700 : 400} style={{ flex: 1 }}>
                              {short(m)}
                            </Text>
                            <Text size="xs" fw={used ? 700 : 400} c={used ? "brand.7" : "dimmed"}>
                              {v.toFixed(3)}
                            </Text>
                          </Group>
                        );
                      })}
                    </Stack>
                  </Card>
                ))}
            </SimpleGrid>
          ) : (
            <Text c="dimmed" size="sm" mt="md">
              Совпадений нет. Снизь порог, выбери другую модель или добавь этого человека в галерею.
            </Text>
          )}
        </Paper>
      )}
    </>
  );
}
