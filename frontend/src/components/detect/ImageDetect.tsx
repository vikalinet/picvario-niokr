"use client";

// Проверка на картинке — одиночной и пакетной. Перенесено из web/app.js
// (runDetection, runBatch, openBatchCard, downloadBatchResults).

import { Badge, Button, Card, FileButton, Group, Progress, SimpleGrid, Stack, Table, Text } from "@mantine/core";
import { useEffect, useRef, useState } from "react";

import { type CheckSummary, type Detection, type DetectionResult, detectApi, formatSeconds } from "@/lib/detect";

import { GalleryItem, GalleryModal } from "./GalleryModal";
import { MediaBoxes } from "./MediaBoxes";
import { VirtualTileGrid } from "./VirtualTileGrid";

interface BatchCard {
  file: File;
  url: string;
  result: DetectionResult | null;
  error: string | null;
  /** naturalWidth картинки — заполняется по onLoad, нужна рамкам в галерее. */
  width: number;
}

interface Props {
  disabled: boolean;
  /** Меняется при смене пресета/детектора — перепроверить последний кадр/пакет. */
  rerunKey: number;
}

export function ImageDetect({ disabled, rerunKey }: Props) {
  const [single, setSingle] = useState<{ file: File; url: string; result: DetectionResult | null; width: number } | null>(null);
  const [batch, setBatch] = useState<BatchCard[] | null>(null);
  const [status, setStatus] = useState<{ text: string; error?: boolean }>({ text: "" });
  const [busy, setBusy] = useState(false);
  const [openIndex, setOpenIndex] = useState<number | null>(null);
  const stageRef = useRef<HTMLImageElement>(null);
  const firstRun = useRef(true);
  // Текущий запрос к /detect/image — отмена закрывает соединение. stopRef
  // нужен отдельно: controllerRef.current?.abort() между кадрами пакета
  // отменил бы уже завершённый запрос и ничего не дал бы — следующий кадр
  // всё равно ушёл бы на сервер, пока сам цикл не проверит этот флаг.
  const controllerRef = useRef<AbortController | null>(null);
  const stopRef = useRef(false);
  // Архив — третий вид загрузки, рядом с одиночным кадром и пачкой: разбор
  // идёт на сервере в фоне (routes_checks.py::upload_archive), поэтому у него
  // своё состояние (ход и уже сохранённые кадры), а не File[] на клиенте.
  const [archive, setArchive] = useState<{ batchId: string; name: string } | null>(null);
  const [archiveProgress, setArchiveProgress] = useState<{ done: number; total: number | null; found: number } | null>(null);
  const [archiveItems, setArchiveItems] = useState<CheckSummary[] | null>(null);
  const archiveFileRef = useRef<File | null>(null);

  const stop = () => {
    stopRef.current = true;
    controllerRef.current?.abort();
  };

  const runSingle = async (file: File, url: string) => {
    setStatus({ text: "Обрабатываем кадр…" });
    setBusy(true);
    stopRef.current = false;
    const controller = new AbortController();
    controllerRef.current = controller;
    const started = performance.now();
    try {
      const result = await detectApi.detectImage(file, controller.signal);
      const seconds = formatSeconds(performance.now() - started);
      setStatus({
        text: result.detections.length
          ? `Найдено логотипов: ${result.detections.length} · ${seconds} с`
          : `Ничего не найдено · ${seconds} с — бренда нет в галерее или он неразличим на кадре`,
      });
      setSingle((previous) => ({ file, url, result, width: previous?.width ?? 0 }));
      // Каждая проверка — в историю, автоматически: с детектором/кодировщиком/
      // режимом, которые реально применялись (сервис берёт их сам). Ошибка
      // сохранения не должна портить уже показанный результат — не блокируем.
      void detectApi.saveCheck(file, file.name, result.detections).catch((error: unknown) => {
        console.error("Не удалось сохранить результат в историю:", error);
      });
    } catch (error) {
      if (controller.signal.aborted) {
        setStatus({ text: "Проверка остановлена оператором." });
      } else {
        setStatus({ text: (error as Error).message, error: true });
        setSingle((previous) => ({ file, url, result: null, width: previous?.width ?? 0 }));
      }
    } finally {
      setBusy(false);
    }
  };

  const runBatch = async (files: File[]) => {
    // Один выбор файлов — одна загрузка в истории: общий id и имя, а какими
    // моделями считали, сервер запоминает сам.
    const batchInfo = { id: crypto.randomUUID(), name: `${files.length} файлов` };
    const cards: BatchCard[] = files.map((file) => ({ file, url: URL.createObjectURL(file), result: null, error: null, width: 0 }));
    setBatch(cards);
    setSingle(null);
    setOpenIndex(null);
    setBusy(true);
    stopRef.current = false;
    const started = performance.now();
    let withLogos = 0;
    let failed = 0;
    let stopped = false;
    for (const [index, card] of cards.entries()) {
      if (stopRef.current) {
        stopped = true;
        break;
      }
      const controller = new AbortController();
      controllerRef.current = controller;
      setStatus({ text: `Обрабатываем ${index + 1} из ${cards.length}…` });
      try {
        const result = await detectApi.detectImage(card.file, controller.signal);
        if (result.detections.length) withLogos += 1;
        setBatch((previous) => previous?.map((item, i) => (i === index ? { ...item, result } : item)) ?? previous);
        void detectApi.saveCheck(card.file, card.file.name, result.detections, batchInfo).catch((error: unknown) => {
          console.error("Не удалось сохранить результат в историю:", error);
        });
      } catch (error) {
        if (controller.signal.aborted) {
          stopped = true;
          break;
        }
        failed += 1;
        setBatch((previous) => previous?.map((item, i) => (i === index ? { ...item, error: (error as Error).message } : item)) ?? previous);
      }
    }
    const seconds = formatSeconds(performance.now() - started);
    setStatus(
      stopped
        ? { text: `Остановлено оператором · обработано картинок, логотипы найдены на ${withLogos} · ${seconds} с` }
        : {
            text: `Готово: ${cards.length} картинок, логотипы найдены на ${withLogos}` + (failed ? `, с ошибкой ${failed}` : "") + ` · ${seconds} с`,
            error: failed > 0,
          },
    );
    setBusy(false);
  };

  // Несколько файлов за раз — архив (ZIP) или пачка картинок; различать по
  // содержимому, не по кнопке: один общий выбор, как просил оператор.
  const isZip = (file: File) =>
    file.type === "application/zip" || file.type === "application/x-zip-compressed"
    || file.name.toLowerCase().endsWith(".zip");

  const pollArchive = async (batchId: string) => {
    for (;;) {
      const archiveStatus = await detectApi.archiveStatus(batchId);
      setArchiveProgress({ done: archiveStatus.done, total: archiveStatus.total, found: archiveStatus.found });
      if (!archiveStatus.running) {
        if (archiveStatus.error) {
          setStatus({ text: `Архив не разобран: ${archiveStatus.error}`, error: true });
        } else {
          const { checks } = await detectApi.listBatchChecks(batchId);
          setArchiveItems(checks);
          setStatus({
            text: `Готово: ${archiveStatus.done} картинок, логотипы найдены на ${archiveStatus.found}`
              + (archiveStatus.refused ? `, пропущено не-картинок ${archiveStatus.refused}` : ""),
          });
        }
        setBusy(false);
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 500));
    }
  };

  const runArchive = async (file: File) => {
    archiveFileRef.current = file;
    setSingle(null);
    setBatch(null);
    setArchiveItems(null);
    setArchiveProgress(null);
    setOpenIndex(null);
    setBusy(true);
    setStatus({ text: "Архив загружен, разбираем…" });
    try {
      const { batch_id: batchId } = await detectApi.uploadArchive(file);
      setArchive({ batchId, name: file.name });
      await pollArchive(batchId);
    } catch (error) {
      setStatus({ text: (error as Error).message, error: true });
      setBusy(false);
    }
  };

  const onPick = (files: File[]) => {
    if (!files.length) return;
    if (files.length === 1 && isZip(files[0])) {
      void runArchive(files[0]);
      return;
    }
    if (files.length > 1) {
      void runBatch(files);
      return;
    }
    const file = files[0];
    void runSingle(file, URL.createObjectURL(file));
  };

  // Перепроверка последнего кадра/пакета/архива при смене пресета или
  // детектора — так разница между ними видна сразу, без повторной загрузки.
  // Архив при этом уходит НОВОЙ загрузкой (своим batch_id): так же, как
  // повторная проверка пачки, это разные записи истории под одним именем —
  // варианты видно рядом (см. CheckHistory.tsx).
  useEffect(() => {
    if (firstRun.current) {
      firstRun.current = false;
      return;
    }
    if (single) void runSingle(single.file, single.url);
    else if (batch) void runBatch(batch.map((item) => item.file));
    else if (archiveFileRef.current) void runArchive(archiveFileRef.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- срабатывает только на внешний сигнал rerunKey
  }, [rerunKey]);

  const withResults = (batch ?? []).filter((item) => item.result);
  const galleryItems: GalleryItem[] = withResults.map((item) => ({
    src: item.url, alt: item.file.name,
    caption: item.result!.detections.length
      ? item.result!.detections.map((d) => `${d.class_name} ${d.confidence.toFixed(2).replace(".", ",")}`).join(", ")
      : "ничего не найдено",
    detections: item.result!.detections,
    frameWidth: item.width,
  }));

  const downloadBatch = () => {
    const payload = (batch ?? [])
      .filter((item) => item.result)
      .map((item) => ({ файл: item.file.name, ...item.result }));
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `logo-detection-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const openCard = batch?.find((item) => item.result) && openIndex != null ? withResults[openIndex] : null;

  const archiveGalleryItems: GalleryItem[] = (archiveItems ?? []).map((item) => ({
    src: detectApi.checkImageUrl(item.id), alt: item.source_name,
    caption: item.detections.length
      ? item.detections.map((d) => `${d.class_name} ${d.confidence.toFixed(2).replace(".", ",")}`).join(", ")
      : "ничего не найдено",
    detections: item.detections,
    frameWidth: item.width,
  }));
  // Архив занимает модалку, пока он открыт — пачка клиентских файлов и архив
  // не показываются одновременно (runArchive/runBatch сбрасывают друг друга).
  const activeGalleryItems = archive ? archiveGalleryItems : galleryItems;
  // В разборе архива (POST дошёл, ход опрашивается) отменить нечем — сервер
  // уже ведёт фоновый поток без ручки отмены; кнопка «Остановить» здесь была
  // бы нерабочей, поэтому её не показываем.
  const inArchiveProgress = archive !== null && archiveItems === null;

  return (
    <Stack gap="sm">
      <FileButton onChange={onPick} accept="image/*,.zip,application/zip,application/x-zip-compressed" multiple disabled={disabled}>
        {(props) => (
          <Button {...props} variant="default">
            Загрузить кадры — можно выбрать сразу несколько или ZIP-архив (как папка), они обработаются по очереди
          </Button>
        )}
      </FileButton>

      {status.text && (
        <Group gap="xs">
          {busy && <Badge variant="light">идёт обработка</Badge>}
          <Text size="sm" c={status.error ? "red" : "dimmed"}>{status.text}</Text>
          {busy && !inArchiveProgress && (
            <Button size="compact-xs" variant="light" color="red" onClick={stop}>
              Остановить проверку
            </Button>
          )}
        </Group>
      )}

      {inArchiveProgress && (
        <Progress.Root size="lg">
          <Progress.Section
            value={archiveProgress?.total ? (100 * archiveProgress.done) / archiveProgress.total : 0}
            color="brand"
            striped={!archiveProgress?.total} animated={!archiveProgress?.total}
          >
            <Progress.Label>
              {archiveProgress ? `${archiveProgress.done}${archiveProgress.total ? ` из ${archiveProgress.total}` : ""}` : "разбираем…"}
            </Progress.Label>
          </Progress.Section>
        </Progress.Root>
      )}

      {single && (
        <div style={{ position: "relative", display: "inline-block" }}>
          {/* eslint-disable-next-line @next/next/no-img-element -- проверяемый кадр из файла оператора */}
          <img
            ref={stageRef} src={single.url} alt="Проверяемый кадр с отмеченными логотипами"
            style={{ maxWidth: "100%", display: "block" }}
            onLoad={(event) => setSingle((previous) => previous && { ...previous, width: event.currentTarget.naturalWidth })}
          />
          {single.result && <MediaBoxes mediaRef={stageRef} detections={single.result.detections} frameWidth={single.width} />}
        </div>
      )}
      {single?.result && <DetectionsTable detections={single.result.detections} />}

      {batch && (
        <>
          <SimpleGrid cols={{ base: 2, sm: 3, md: 4 }} spacing="sm">
            {batch.map((card, index) => (
              <BatchTile
                key={card.url} card={card}
                onLoadWidth={(width) => setBatch((previous) => previous?.map((item, i) => (i === index ? { ...item, width } : item)) ?? previous)}
                onOpen={card.result ? () => setOpenIndex(withResults.indexOf(card)) : undefined}
              />
            ))}
          </SimpleGrid>
          {withResults.length > 0 && (
            <Button variant="subtle" size="xs" onClick={downloadBatch} style={{ alignSelf: "flex-start" }}>
              Скачать все размеченные данные
            </Button>
          )}
          {openCard?.result && <DetectionsTable detections={openCard.result.detections} />}
        </>
      )}

      {archiveItems && (
        <VirtualTileGrid
          items={archiveItems}
          getKey={(item) => item.id}
          renderItem={(item, index) => (
            <ArchiveTile item={item} onOpen={() => setOpenIndex(index)} />
          )}
        />
      )}

      <GalleryModal
        items={activeGalleryItems} index={openIndex}
        onClose={() => setOpenIndex(null)}
        onNavigate={(next) => setOpenIndex(((next % activeGalleryItems.length) + activeGalleryItems.length) % activeGalleryItems.length)}
      />
    </Stack>
  );
}

function BatchTile({ card, onOpen, onLoadWidth }: { card: BatchCard; onOpen?: () => void; onLoadWidth: (width: number) => void }) {
  const ref = useRef<HTMLImageElement>(null);
  const label = card.error
    ? `${card.file.name} · ошибка: ${card.error}`
    : card.result
      ? (card.result.detections.length
          ? `${card.file.name} · ${card.result.detections.map((d) => `${d.class_name} ${d.confidence.toFixed(2).replace(".", ",")}`).join(", ")}`
          : `${card.file.name} · ничего не найдено`)
      : `${card.file.name} · в очереди`;
  return (
    <Card withBorder padding={0} onClick={onOpen} style={{ cursor: onOpen ? "pointer" : "default", overflow: "hidden" }}>
      <div style={{ position: "relative" }}>
        {/* eslint-disable-next-line @next/next/no-img-element -- сохранённый кадр из файла оператора */}
        <img
          ref={ref} src={card.url} alt={card.file.name}
          loading="lazy" decoding="async"
          style={{ width: "100%", display: "block", aspectRatio: "4 / 3", objectFit: "cover" }}
          onLoad={(event) => onLoadWidth(event.currentTarget.naturalWidth)}
        />
        {card.result && <MediaBoxes mediaRef={ref} detections={card.result.detections} frameWidth={card.width} />}
      </div>
      <Text fz={11} p={4} c={card.error ? "red" : "dimmed"} lineClamp={2}>{label}</Text>
    </Card>
  );
}

/** Плитка архива — кадр уже на сервере (routes_checks.py::upload_archive),
 * картинка грузится по checkImageUrl, не из blob-ссылки локального File. */
function ArchiveTile({ item, onOpen }: { item: CheckSummary; onOpen: () => void }) {
  const ref = useRef<HTMLImageElement>(null);
  const label = item.detections.length
    ? `${item.source_name} · ${item.detections.map((d) => `${d.class_name} ${d.confidence.toFixed(2).replace(".", ",")}`).join(", ")}`
    : `${item.source_name} · ничего не найдено`;
  return (
    <Card withBorder padding={0} onClick={onOpen} style={{ cursor: "pointer", overflow: "hidden" }}>
      <div style={{ position: "relative" }}>
        {/* eslint-disable-next-line @next/next/no-img-element -- сохранённый кадр из архива */}
        <img
          ref={ref} src={detectApi.checkThumbUrl(item.id)} alt={item.source_name}
          loading="lazy" decoding="async"
          style={{ width: "100%", display: "block", aspectRatio: "4 / 3", objectFit: "cover" }}
        />
        <MediaBoxes mediaRef={ref} detections={item.detections} frameWidth={item.width} />
      </div>
      <Text fz={11} p={4} c="dimmed" lineClamp={2}>{label}</Text>
    </Card>
  );
}

function DetectionsTable({ detections }: { detections: Detection[] }) {
  if (!detections.length) return null;
  return (
    <Table.ScrollContainer minWidth={320}>
      <Table withTableBorder={false}>
        <Table.Tbody>
          {detections.map((detection, index) => (
            <Table.Tr key={index}>
              <Table.Td>{detection.class_name}</Table.Td>
              <Table.Td c="dimmed" ff="monospace" fz="sm">
                {Math.round(detection.bbox.x)}, {Math.round(detection.bbox.y)} · {Math.round(detection.bbox.width)}×{Math.round(detection.bbox.height)}
              </Table.Td>
              <Table.Td ff="monospace" fz="sm">{detection.confidence.toFixed(3).replace(".", ",")}</Table.Td>
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
    </Table.ScrollContainer>
  );
}
