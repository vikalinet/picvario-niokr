"use client";

// Раздел «История» — сохранённые проверки картинок, сгруппированные по
// загрузкам: один выбор файлов или папки на странице «Проверка» — одна запись
// со всеми кадрами. В заголовке — чем считали: модель каждой ступени, версия
// весов и на чём они дообучены (снимок, сохранённый вместе с загрузкой).
// Перепроверка той же папки другой моделью — новая загрузка с тем же именем,
// так что эксперименты видны рядом.

import {
  ActionIcon, Badge, Button, Card, Collapse, Group, SegmentedControl, Slider, Stack, Table, Text, Tooltip,
} from "@mantine/core";
import { useEffect, useRef, useState } from "react";

import { type BatchModels, type CheckBatch, type CheckSummary, detectApi, type ModelPassport } from "@/lib/detect";

import { GalleryItem, GalleryModal } from "./GalleryModal";
import { MediaBoxes } from "./MediaBoxes";
import { VirtualTileGrid } from "./VirtualTileGrid";

const BATCHES_PAGE_SIZE = 20;

type FoundFilter = "all" | "found" | "not_found";

export function CheckHistory() {
  const [batches, setBatches] = useState<CheckBatch[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [foundFilter, setFoundFilter] = useState<FoundFilter>("all");
  // Доли, не процентов: совпадает с Detection.confidence из API.
  const [minConfidence, setMinConfidence] = useState(0);
  // Список загрузок растёт без ограничения — подгружается страницами по
  // прокрутке (ленивая подгрузка), а не весь разом (детали — lib/detect.ts).
  const [hasMore, setHasMore] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const sentinelRef = useRef<HTMLDivElement>(null);

  const loadMore = async () => {
    if (loadingMore || !hasMore) return;
    setLoadingMore(true);
    try {
      const response = await detectApi.listBatches(BATCHES_PAGE_SIZE, batches?.length ?? 0);
      setBatches((previous) => [...(previous ?? []), ...response.batches]);
      if (response.batches.length < BATCHES_PAGE_SIZE) setHasMore(false);
    } catch (requestError) {
      setError((requestError as Error).message);
    } finally {
      setLoadingMore(false);
    }
  };

  // Первая страница — отдельно (нужна до того, как есть на что смотреть
  // наблюдателю пересечений ниже).
  useEffect(() => {
    detectApi.listBatches(BATCHES_PAGE_SIZE, 0)
      .then((response) => {
        setBatches(response.batches);
        if (response.batches.length < BATCHES_PAGE_SIZE) setHasMore(false);
      })
      .catch((requestError) => setError((requestError as Error).message));
  }, []);

  // Подгрузка следующей страницы, когда нижний маячок показался на экране —
  // тот же приём, что у бесконечной ленты: наблюдатель пересечений дешевле
  // опроса scroll-события.
  useEffect(() => {
    const node = sentinelRef.current;
    if (!node) return;
    const observer = new IntersectionObserver((entries) => {
      if (entries[0]?.isIntersecting) void loadMore();
    });
    observer.observe(node);
    return () => observer.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps -- loadMore читает актуальные batches/hasMore из замыкания каждого рендера
  }, [batches, hasMore, loadingMore]);

  const removeBatch = (id: string) =>
    setBatches((previous) => previous?.filter((item) => item.id !== id) ?? previous);

  const deleteBatch = async (id: string) => {
    try {
      await detectApi.deleteBatch(id);
      removeBatch(id);
    } catch (requestError) {
      setError((requestError as Error).message);
    }
  };

  if (error) return <Text c="red">{error}</Text>;
  if (batches === null) return <Text c="dimmed">Загрузка…</Text>;

  return (
    <Stack gap="md">
      <Group gap="xl" wrap="wrap" align="flex-end">
        <div>
          <Text size="sm" fw={500} mb={4}>Найдено</Text>
          <SegmentedControl
            value={foundFilter}
            onChange={(value) => setFoundFilter(value as FoundFilter)}
            data={[
              { label: "Все", value: "all" },
              { label: "Найдено", value: "found" },
              { label: "Не найдено", value: "not_found" },
            ]}
          />
        </div>
        <div style={{ width: 240 }}>
          <Text size="sm" fw={500} mb={4}>Уверенность не ниже {Math.round(minConfidence * 100)} %</Text>
          <Slider
            min={0} max={1} step={0.01}
            value={minConfidence}
            onChange={setMinConfidence}
            label={(value) => `${Math.round(value * 100)} %`}
            marks={[{ value: 0 }, { value: 0.5 }, { value: 1 }]}
          />
        </div>
      </Group>

      {batches.length === 0 ? (
        <Text c="dimmed" py="lg">Пока ничего не сохранено — результаты проверки попадают сюда автоматически.</Text>
      ) : (
        <>
          {batches.map((batch, index) => (
            <BatchCard
              key={batch.id} batch={batch} defaultOpen={index === 0}
              foundFilter={foundFilter} minConfidence={minConfidence}
              onDelete={() => void deleteBatch(batch.id)}
              onEmpty={() => removeBatch(batch.id)}
            />
          ))}
          {/* Маячок для подгрузки следующей страницы — пустой, высота только
             чтобы было что пересечь наблюдателю до конца списка. */}
          <div ref={sentinelRef} style={{ height: 1 }} />
          {loadingMore && <Text c="dimmed" size="sm" ta="center">Загрузка…</Text>}
        </>
      )}
    </Stack>
  );
}

interface BatchCardProps {
  batch: CheckBatch;
  defaultOpen: boolean;
  foundFilter: FoundFilter;
  minConfidence: number;
  onDelete: () => void;
  onEmpty: () => void;
}

function BatchCard({ batch, defaultOpen, foundFilter, minConfidence, onDelete, onEmpty }: BatchCardProps) {
  const [open, setOpen] = useState(defaultOpen || batch.total <= 1);
  const [showModels, setShowModels] = useState(false);
  const [checks, setChecks] = useState<CheckSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [openIndex, setOpenIndex] = useState<number | null>(null);

  // Кадры грузим при первом раскрытии: в истории десятки загрузок по сотне кадров.
  useEffect(() => {
    if (!open || checks !== null) return;
    detectApi.listBatchChecks(batch.id)
      .then((response) => setChecks(response.checks))
      .catch((requestError) => setError((requestError as Error).message));
  }, [open, checks, batch.id]);

  const deleteCheck = async (id: string) => {
    try {
      await detectApi.deleteCheck(id);
      const rest = (checks ?? []).filter((item) => item.id !== id);
      setChecks(rest);
      if (!rest.length) onEmpty();
    } catch (requestError) {
      setError((requestError as Error).message);
    }
  };

  const filtered = (checks ?? []).filter((item) => {
    const found = item.detections.length > 0;
    if (foundFilter === "found" && !found) return false;
    if (foundFilter === "not_found" && found) return false;
    // «Не найдено» не имеет уверенности, которую можно сравнивать с порогом —
    // отсекается только фильтром «найдено / не найдено» выше, не этим.
    if (minConfidence > 0 && found && !item.detections.some((d) => d.confidence >= minConfidence)) return false;
    return true;
  });

  const galleryItems: GalleryItem[] = filtered.map((item) => ({
    src: detectApi.checkImageUrl(item.id),
    alt: item.source_name,
    caption: describeCheck(item),
    detections: item.detections,
    frameWidth: item.width,
  }));

  return (
    <Card withBorder padding="sm">
      <Group justify="space-between" wrap="nowrap" align="flex-start">
        <div style={{ minWidth: 0 }}>
          <Group gap="xs" wrap="wrap">
            <Text fw={600} truncate>{batch.name}</Text>
            <Badge variant="light" color="gray">{batch.total} фото</Badge>
            <Badge variant="light" color={batch.found ? "brand" : "gray"}>найдено на {batch.found}</Badge>
          </Group>
          <Text size="xs" c="dimmed">{new Date(batch.created_at).toLocaleString("ru-RU")}</Text>
          <Group gap={6} mt={6} wrap="wrap">
            {modelChips(batch.models).map((chip) => (
              <Tooltip key={chip.label} label={chip.hint} disabled={!chip.hint} multiline maw={320}>
                <Badge variant="outline" color="gray" tt="none">{chip.label}</Badge>
              </Tooltip>
            ))}
          </Group>
        </div>
        <Group gap="xs" wrap="nowrap">
          <Button size="compact-xs" variant="subtle" onClick={() => setShowModels((value) => !value)}>
            {showModels ? "Скрыть модели" : "Модели"}
          </Button>
          <Button size="compact-xs" variant="light" onClick={() => setOpen((value) => !value)}>
            {open ? "Свернуть" : "Показать кадры"}
          </Button>
          <Tooltip label="Удалить загрузку целиком">
            <ActionIcon variant="subtle" color="red" onClick={onDelete} aria-label="Удалить загрузку">✕</ActionIcon>
          </Tooltip>
        </Group>
      </Group>

      <Collapse expanded={showModels}>
        <ModelsTable models={batch.models} />
      </Collapse>

      <Collapse expanded={open}>
        <div style={{ marginTop: 12 }}>
          {error ? (
            <Text c="red">{error}</Text>
          ) : checks === null ? (
            <Text c="dimmed" size="sm">Загрузка…</Text>
          ) : filtered.length === 0 ? (
            <Text c="dimmed" size="sm">Ничего не подходит под фильтр.</Text>
          ) : (
            <VirtualTileGrid
              items={filtered} getKey={(item) => item.id}
              renderItem={(item, index) => (
                <HistoryTile item={item} onOpen={() => setOpenIndex(index)} onDelete={() => void deleteCheck(item.id)} />
              )}
            />
          )}
        </div>
      </Collapse>

      <GalleryModal
        items={galleryItems} index={openIndex}
        onClose={() => setOpenIndex(null)}
        onNavigate={(next) => setOpenIndex(((next % galleryItems.length) + galleryItems.length) % galleryItems.length)}
      />
    </Card>
  );
}

const LEGACY_HINT = "Запись сохранена до появления паспортов моделей: версия весов неизвестна.";

const shortVersion = (version: string) => version.replace(/^google\//, "");

function presetName(models: BatchModels): string | null {
  if (!models.preset) return null;
  return typeof models.preset === "string" ? models.preset : models.preset.name;
}

/** Короткие подписи для заголовка загрузки: «что считало» одним взглядом. */
function modelChips(models: BatchModels): { label: string; hint?: string }[] {
  if (models.legacy || !models.stage1) {
    return [models.detector, models.encoder, presetName(models)]
      .filter((value): value is string => Boolean(value))
      .map((label) => ({ label, hint: LEGACY_HINT }));
  }
  const describe = (passport: ModelPassport) => ({
    label: `${passport.name} · ${shortVersion(passport.version)}`,
    hint: `Дообучено на: ${passport.trained_on}`,
  });
  const chips: { label: string; hint?: string }[] = models.stage1.map(describe);
  if (models.stage2) chips.push(describe(models.stage2));
  const preset = presetName(models);
  if (preset) chips.push({ label: `режим: ${preset}` });
  return chips;
}

function ModelsTable({ models }: { models: BatchModels }) {
  if (models.legacy || !models.stage1) {
    return (
      <Text size="sm" c="dimmed" mt="xs">
        {LEGACY_HINT} Известно только, что считали: {[models.detector, models.encoder, presetName(models)].join(" / ")}.
      </Text>
    );
  }
  const rows: { stage: string; passport: ModelPassport }[] = [
    ...models.stage1.map((passport) => ({ stage: "1 · поиск областей", passport })),
    ...(models.stage2 ? [{ stage: "2 · сравнение с эталонами", passport: models.stage2 }] : []),
  ];
  return (
    <Table mt="xs" fz="xs" withTableBorder withColumnBorders>
      <Table.Thead>
        <Table.Tr>
          <Table.Th>Ступень</Table.Th><Table.Th>Модель</Table.Th><Table.Th>Версия весов</Table.Th>
          <Table.Th>Дообучено на</Table.Th><Table.Th>Файл</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {rows.map(({ stage, passport }) => (
          <Table.Tr key={`${stage}-${passport.name}`}>
            <Table.Td>{stage}</Table.Td>
            <Table.Td>{passport.name}<br /><Text span c="dimmed" fz="xs">{passport.model}</Text></Table.Td>
            <Table.Td>{passport.version}</Table.Td>
            <Table.Td>{passport.trained_on}</Table.Td>
            <Table.Td>
              {passport.file ?? "—"}
              {passport.sha256 && <><br /><Text span c="dimmed" fz="xs">sha256 {passport.sha256}</Text></>}
              {passport.file_date && <><br /><Text span c="dimmed" fz="xs">от {passport.file_date}</Text></>}
            </Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}

function describeCheck(item: CheckSummary): string {
  const found = item.detections.length
    ? item.detections.map((d) => `${d.class_name} ${d.confidence.toFixed(2).replace(".", ",")}`).join(", ")
    : "ничего не найдено";
  const when = new Date(item.created_at).toLocaleString("ru-RU");
  return `${found} · ${when}`;
}

function HistoryTile({ item, onOpen, onDelete }: { item: CheckSummary; onOpen: () => void; onDelete: () => void }) {
  const ref = useRef<HTMLImageElement>(null);
  const found = item.detections.length > 0;
  return (
    <Card withBorder padding={0} onClick={onOpen} style={{ cursor: "pointer", overflow: "hidden" }}>
      <div style={{ position: "relative" }}>
        {/* eslint-disable-next-line @next/next/no-img-element -- сохранённый кадр из истории проверок */}
        <img
          ref={ref} src={detectApi.checkThumbUrl(item.id)} alt={item.source_name}
          loading="lazy" decoding="async"
          style={{ width: "100%", display: "block", aspectRatio: "4 / 3", objectFit: "cover" }}
        />
        <MediaBoxes mediaRef={ref} detections={item.detections} frameWidth={item.width} />
        <Badge
          variant="filled" color={found ? "brand" : "gray"} size="sm"
          style={{ position: "absolute", top: 4, left: 4 }}
        >
          {found ? "найдено" : "не найдено"}
        </Badge>
        <Tooltip label="Убрать из истории">
          <ActionIcon
            variant="filled" color="red" size="sm" radius="xl"
            style={{ position: "absolute", top: 4, right: 4 }}
            onClick={(event) => { event.stopPropagation(); onDelete(); }}
            aria-label="Убрать из истории"
          >
            ✕
          </ActionIcon>
        </Tooltip>
      </div>
      <Text fz={11} p={4} c="dimmed" lineClamp={2}>{describeCheck(item)}</Text>
    </Card>
  );
}
