"use client";

// Объединённый поиск: одно фото — и люди из галереи, и логотипы на кадре.
// Если заполнено текстовое поле — дополнительно ищет бренды по описанию.
//
// Кадр для показа берётся из раздела лиц (уже уменьшенный), а рамки логотипов
// переводятся в те же доли ширины/высоты исходника (bbox_frac), так что один
// FrameBox рисует оба домена без искажений.

import { Button, Card, Checkbox, Group, NumberInput, Paper, SegmentedControl, SimpleGrid, Stack, Text, TextInput, Title } from "@mantine/core";
import { useCallback, useEffect, useRef, useState } from "react";

import { FrameBox, type FrameBoxItem } from "@/components/FrameBox";
import { PhotoDropzone } from "@/components/PhotoDropzone";
import { getVersion } from "@/lib/face";
import { combinedSearch, type CombinedSearchResponse } from "@/lib/search";

const short = (model: string) => model.split("(")[0].trim();

export default function SearchPage() {
  const [files, setFiles] = useState<File[]>([]);
  const [threshold, setThreshold] = useState(0.35);
  const [logoThreshold, setLogoThreshold] = useState(0);
  const [model, setModel] = useState("");
  const [models, setModels] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<CombinedSearchResponse | null>(null);
  const [searchFaces, setSearchFaces] = useState(true);
  const [searchLogos, setSearchLogos] = useState(true);
  const [textQuery, setTextQuery] = useState("");
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    getVersion()
      .then((v) => {
        const keys = Object.keys(v.models);
        setModels(keys);
        setModel(keys[keys.length - 1] ?? "");
      })
      .catch(() => {});
  }, []);

  const search = useCallback(async () => {
    if (files.length === 0 && !textQuery.trim()) {
      setError("Загрузи фото или введи описание бренда.");
      return;
    }
    if (!searchFaces && !searchLogos) {
      setError("Выбери хотя бы один домен для поиска.");
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setError("");
    setBusy(true);
    setResult(null);
    try {
      const data = await combinedSearch(
        files[0] ?? null,
        textQuery,
        searchFaces,
        searchLogos,
        threshold,
        model,
        logoThreshold,
        8,
        controller.signal,
      );
      setResult(data);
    } catch (e) {
      if (!controller.signal.aborted) setError((e as Error).message);
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }, [files, textQuery, searchFaces, searchLogos, threshold, model, logoThreshold]);

  const boxes: FrameBoxItem[] = [
    ...(result?.faces ?? []).map((f) => ({
      bbox_frac: f.bbox_frac,
      label: f.match ? `${f.match.name} · ${f.match.sims[result!.face_model].toFixed(3)}` : "не найден",
      kind: "face" as const,
    })),
    ...(result?.logos ?? []).map((l) => ({
      bbox_frac: l.bbox_frac,
      label: `${l.class_name} · ${l.confidence.toFixed(3)}`,
      kind: "logo" as const,
    })),
  ];

  return (
    <Stack gap="md">
      {/* === Форма === */}
      <Paper withBorder p="lg" radius="md">
        <Stack gap="md">
          <Stack gap={2}>
            <Title order={4}>Найди людей и логотипы на одном фото</Title>
            <Text size="xs" c="dimmed">
              Загрузи кадр — сервис покажет, кто из галереи лиц и какие бренды на нём.
              Если заполнить описание — будут найдены похожие бренды.
            </Text>
          </Stack>

          <Stack gap={4}>
            <Text size="sm" fw={500}>Домены поиска</Text>
            <Checkbox
              label="Искать людей в галерее"
              checked={searchFaces}
              onChange={(e) => setSearchFaces(e.currentTarget.checked)}
            />
            <Checkbox
              label="Искать логотипы на кадре"
              checked={searchLogos}
              onChange={(e) => setSearchLogos(e.currentTarget.checked)}
            />
          </Stack>

          {searchFaces && (
            <Stack gap={6}>
              <Text size="sm" fw={500}>Фото запроса</Text>
              <PhotoDropzone files={files} onChange={(v) => setFiles(v.slice(0, 1))} disabled={busy} hint="одно фото" />
            </Stack>
          )}

          <TextInput
            label="Описание бренда"
            description="Название или описание — сервис найдёт похожие бренды по галерее"
            placeholder="например, Coca-Cola logo"
            value={textQuery}
            onChange={(e) => setTextQuery(e.currentTarget.value)}
            disabled={busy}
            w={320}
          />

          {searchFaces && models.length > 0 && (
            <Stack gap={4}>
              <Text size="sm" fw={500}>Модель сравнения людей</Text>
              <SegmentedControl
                value={model}
                onChange={setModel}
                data={models.map((m) => ({ value: m, label: short(m) }))}
                disabled={busy}
                fullWidth
              />
              <NumberInput
                label="Порог сходства"
                description="Ниже — больше ложных узнаваний, выше — чаще «не найден»"
                value={threshold}
                onChange={(v) => setThreshold(Number(v) || 0)}
                step={0.05}
                decimalScale={2}
                min={0}
                max={1}
                disabled={busy}
                w={200}
              />
            </Stack>
          )}

          {searchLogos && (
            <NumberInput
              label="Порог логотипов"
              description="Применяется и к находкам на кадре, и к брендам по описанию. 0 — показывать всё, что отобрал конвейер"
              value={logoThreshold}
              onChange={(v) => setLogoThreshold(Number(v) || 0)}
              step={0.05}
              decimalScale={2}
              min={0}
              max={1}
              disabled={busy}
              w={200}
            />
          )}

          <Group>
            <Button onClick={search} loading={busy} disabled={!files.length && !textQuery.trim()}>
              Найти
            </Button>
          </Group>
        </Stack>
      </Paper>

      {error && (
        <Paper withBorder p="sm" radius="md" style={{ borderColor: "var(--mantine-color-red-6)" }}>
          <Text size="sm">{error}</Text>
        </Paper>
      )}

      {result && result.notes.length > 0 && (
        <Paper withBorder p="sm" radius="md" bg="var(--mantine-color-gray-0)">
          <Text size="xs" fw={500} mb={4}>Примечания:</Text>
          <Stack gap={2}>
            {result.notes.map((note, i) => (
              <Text key={i} size="xs" c="dimmed">{note}</Text>
            ))}
          </Stack>
        </Paper>
      )}

      {result && (
        <>
          {result.frame_b64 && (
            <Paper withBorder p="lg" radius="md">
              <Group justify="space-between" wrap="wrap" mb="sm">
                <Title order={4}>Кадр</Title>
                <Group gap="xs">
                  {result.search_faces && (
                    <Text size="xs" c="dimmed">люди: {result.faces.length}, найдено {result.faces.filter((f) => f.match).length}</Text>
                  )}
                  {result.search_logos && (
                    <Text size="xs" c="dimmed">логотипы: {result.logos.length}</Text>
                  )}
                </Group>
              </Group>
              <Text size="xs" c="dimmed" mb="md">
                Наведи курсор на рамку, чтобы увидеть подпись; кликни по фото, чтобы рассмотреть крупнее.
              </Text>
              <FrameBox frameB64={result.frame_b64} boxes={boxes} />
            </Paper>
          )}

          {result.faces.some((f) => f.match) && (
            <Paper withBorder p="lg" radius="md">
              <Title order={4} mb="sm">Найденные люди</Title>
              <SimpleGrid cols={{ base: 2, sm: 3, md: 4 }}>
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
                      <Text size="sm" fw={600} mt={8} style={{ wordBreak: "break-all" }}>{f.match!.name}</Text>
                      <Text size="xs" c="dimmed">{f.match!.n_photos} фото в галерее</Text>
                      <Text size="xs" c="brand.7" fw={700} mt={2}>
                        сходство: {f.match!.sims[result.face_model].toFixed(3)}
                      </Text>
                    </Card>
                  ))}
              </SimpleGrid>
            </Paper>
          )}

          {result.logos.length > 0 && (
            <Paper withBorder p="lg" radius="md">
              <Title order={4} mb="sm">Найденные логотипы</Title>
              <SimpleGrid cols={{ base: 2, sm: 3, md: 4 }}>
                {result.logos.map((l, i) => (
                  <Card key={i} withBorder padding="xs">
                    {l.preview_b64 ? (
                      <img
                        src={l.preview_b64}
                        alt={l.class_name}
                        style={{ width: "100%", aspectRatio: "1", objectFit: "contain", borderRadius: 6, background: "var(--mantine-color-gray-1)" }}
                      />
                    ) : (
                      <div style={{ width: "100%", aspectRatio: "1", background: "var(--mantine-color-gray-1)", borderRadius: 6, display: "flex", alignItems: "center", justifyContent: "center" }}>
                        <Text size="xs" c="dimmed">нет превью</Text>
                      </div>
                    )}
                    <Text size="sm" fw={600} mt={8} style={{ wordBreak: "break-all" }}>{l.class_name}</Text>
                    <Text size="xs" c="dimmed">бренд: {l.brand_name}</Text>
                    <Text size="xs" c="brand.7" fw={700} mt={2}>
                      уверенность: {l.confidence.toFixed(3)}
                    </Text>
                  </Card>
                ))}
              </SimpleGrid>
            </Paper>
          )}

          {result.text_matches.length > 0 && (
            <Paper withBorder p="lg" radius="md">
              <Title order={4} mb="sm">Бренды по описанию</Title>
              <Text size="xs" c="dimmed" mb="sm">
                Запрос: «{result.text_query}» — показаны бренды, наиболее похожие по описанию.
              </Text>
              <SimpleGrid cols={{ base: 2, sm: 3, md: 4 }}>
                {result.text_matches.map((m, i) => (
                  <Card key={i} withBorder padding="xs">
                    {m.preview_b64 ? (
                      <img
                        src={m.preview_b64}
                        alt={m.class_name}
                        style={{ width: "100%", aspectRatio: "1", objectFit: "contain", borderRadius: 6, background: "var(--mantine-color-gray-1)" }}
                      />
                    ) : (
                      <div style={{ width: "100%", aspectRatio: "1", background: "var(--mantine-color-gray-1)", borderRadius: 6, display: "flex", alignItems: "center", justifyContent: "center" }}>
                        <Text size="xs" c="dimmed">нет превью</Text>
                      </div>
                    )}
                    <Text size="sm" fw={600} mt={8} style={{ wordBreak: "break-all" }}>{m.class_name}</Text>
                    <Text size="xs" c="dimmed">бренд: {m.brand_name}</Text>
                    <Text size="xs" c="brand.7" fw={700} mt={2}>
                      сходство: {m.similarity.toFixed(3)}
                    </Text>
                  </Card>
                ))}
              </SimpleGrid>
            </Paper>
          )}
        </>
      )}
    </Stack>
  );
}
