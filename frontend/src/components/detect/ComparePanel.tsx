"use client";

// Исследовательское сравнение: один кадр прогоняется через поставляемую
// конфигурацию, два «лучших» детектора и два состава без синтетики эталонов.
// В сетке плитка показывает «как стало», клик открывает модалку со всеми
// вариантами рядом. Это демонстрация, а не измерение качества: вывод о
// качестве делается на выборке по docs/metodika_izmereniya.md.

import {
  Alert,
  Badge,
  Button,
  Card,
  FileButton,
  Group,
  Loader,
  Modal,
  Progress,
  Select,
  SimpleGrid,
  Stack,
  Table,
  Text,
} from "@mantine/core";
import { useEffect, useRef, useState } from "react";

import {
  type CompareOptions,
  type CompareResult,
  type CompareVariant,
  type Detection,
  detectApi,
  formatSeconds,
} from "@/lib/detect";

import { MediaBoxes } from "./MediaBoxes";

type BestModel = "finetuned" | "ensemble";

interface CompareItem {
  file: File;
  url: string;
  result: CompareResult | null;
  error: string | null;
  status: "queued" | "running" | "done" | "error";
}

interface Options {
  noSynthModel: BestModel;
  encoder: string;
}

const MODEL_LABELS: Record<BestModel, string> = {
  finetuned: "Дообученный детектор (быстрее)",
  ensemble: "Объединение OWL-ViT + дообученный (дороже)",
};

function resultVariant(result: CompareResult, id: string): CompareVariant | undefined {
  return result.variants.find((variant) => variant.id === id);
}

/** Вариант, который показывается на плитке как «как стало». */
function shownVariant(result: CompareResult): CompareVariant | undefined {
  const preferred = [
    resultVariant(result, "no_synth"),
    resultVariant(result, "no_synth_degraded"),
    resultVariant(result, "best_finetuned"),
    resultVariant(result, "best_ensemble"),
    resultVariant(result, "delivered"),
  ];
  return preferred.find((variant) => variant?.available) ?? result.variants[0];
}

function shownBadge(variant: CompareVariant): { label: string; color: "green" | "gray" | "blue" } {
  if (variant.id.startsWith("no_synth")) return { label: "как стало", color: "green" };
  if (variant.id === "delivered") return { label: "как было", color: "gray" };
  return { label: "лучшая", color: "blue" };
}

function detectionSummary(detections: Detection[]): string {
  return detections.length
    ? detections.map((d) => `${d.class_name} ${d.confidence.toFixed(2).replace(".", ",")}`).join(", ")
    : "ничего не найдено";
}

export function ComparePanel() {
  const [items, setItems] = useState<CompareItem[]>([]);
  const [noSynthModel, setNoSynthModel] = useState<BestModel>("finetuned");
  const [encoder, setEncoder] = useState("base");
  const [compareOptions, setCompareOptions] = useState<CompareOptions | null>(null);
  const [availability, setAvailability] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<{ text: string; error?: boolean }>({ text: "" });
  const [openIndex, setOpenIndex] = useState<number | null>(null);
  const controllerRef = useRef<AbortController | null>(null);
  const stopRef = useRef(false);

  useEffect(() => {
    detectApi
      .listDetectors()
      .then((response) =>
        setAvailability(
          Object.fromEntries(response.detectors.map((detector) => [detector.id, detector.доступен])),
        ),
      )
      .catch(() => undefined);
    detectApi.compareOptions().then(setCompareOptions).catch(() => undefined);
  }, []);

  const runItems = async (files: File[], options: Options) => {
    const created: CompareItem[] = files.map((file) => ({
      file,
      url: URL.createObjectURL(file),
      result: null,
      error: null,
      status: "queued",
    }));
    setItems((previous) => {
      previous.forEach((current) => URL.revokeObjectURL(current.url));
      return created;
    });
    setOpenIndex(null);
    setBusy(true);
    stopRef.current = false;
    let failed = 0;
    let stopped = false;
    for (const [index, item] of created.entries()) {
      if (stopRef.current) {
        stopped = true;
        break;
      }
      setStatus({ text: `Считаем ${index + 1} из ${created.length}: ${item.file.name}` });
      setItems((previous) =>
        previous.map((current, position) =>
          position === index ? { ...current, status: "running" } : current,
        ),
      );
      const controller = new AbortController();
      controllerRef.current = controller;
      try {
        const result = await detectApi.compareImage(item.file, options, controller.signal);
        setItems((previous) =>
          previous.map((current, position) =>
            position === index ? { ...current, result, status: "done" } : current,
          ),
        );
      } catch (error) {
        if (controller.signal.aborted) {
          stopped = true;
          break;
        }
        failed += 1;
        setItems((previous) =>
          previous.map((current, position) =>
            position === index
              ? { ...current, error: (error as Error).message, status: "error" }
              : current,
          ),
        );
      }
    }
    setBusy(false);
    setStatus(
      stopped
        ? { text: "Сравнение остановлено оператором." }
        : {
            text: `Готово: ${created.length} кадров` + (failed ? `, с ошибкой ${failed}` : ""),
            error: failed > 0,
          },
    );
  };

  const recompare = (options: Options) => {
    if (!items.length) return;
    void runItems(
      items.map((item) => item.file),
      options,
    );
  };

  const stop = () => {
    stopRef.current = true;
    controllerRef.current?.abort();
  };

  const currentOptions: Options = { noSynthModel, encoder };
  const encoderOptions = compareOptions?.encoders ?? [
    { id: "base", title: "Базовый SigLIP (как в поставке)", available: true, reason: "" },
  ];
  const openItem = openIndex != null ? items[openIndex] : null;
  const done = items.filter((item) => item.result).length;

  return (
    <Stack gap="md">
      <Alert color="orange" title="Это демонстрация, а не измерение качества">
        Один кадр показывает разницу между конфигурациями, но не доказывает её
        статистически. Выводы о качестве — только на выборке по методике
        `docs/metodika_izmereniya.md`. Варианты с дообученными весами QMUL
        предназначены только для исследования и в поставку не входят. Первый
        запрос после запуска или после смены кодировщика загружает модели и
        кодирует эталоны — может занять несколько минут; варианты считаются
        последовательно.
      </Alert>

      <Group align="flex-end" gap="md" wrap="wrap">
        <Select
          label="Кодировщик"
          data={encoderOptions.map((option) => ({
            value: option.id,
            label: option.available ? option.title : `${option.title} — недоступен`,
            disabled: !option.available,
          }))}
          value={encoder}
          onChange={(value) => {
            if (!value) return;
            setEncoder(value);
            recompare({ ...currentOptions, encoder: value });
          }}
          disabled={busy}
          w={300}
          allowDeselect={false}
        />
        <Select
          label="Модель для карточек «без синтетики»"
          data={(Object.keys(MODEL_LABELS) as BestModel[]).map((id) => ({
            value: id,
            label: availability[id] === false ? `${MODEL_LABELS[id]} — нет весов` : MODEL_LABELS[id],
            disabled: availability[id] === false,
          }))}
          value={noSynthModel}
          onChange={(value) => {
            if (!value) return;
            const next = value as BestModel;
            setNoSynthModel(next);
            recompare({ ...currentOptions, noSynthModel: next });
          }}
          disabled={busy}
          w={420}
          allowDeselect={false}
        />
        <Text size="xs" c="dimmed" maw={520}>
          В сравнении шесть карточек: поставка, оба «лучших» детектора, карточка с
          описанием логотипа и два состава без синтетики — только эталоны и эталоны
          с деградированными записями. Модель для последних двух выбирается здесь.
          {compareOptions
            ? ` Описаний в галерее: ${compareOptions.descriptions}.`
            : ""}
        </Text>
      </Group>

      <Group gap="sm">
        <FileButton
          onChange={(files) => files.length && void runItems(files, currentOptions)}
          accept="image/*"
          multiple
          disabled={busy}
        >
          {(props) => (
            <Button {...props} variant="default">
              Загрузить кадры для сравнения — можно сразу несколько
            </Button>
          )}
        </FileButton>
        {busy && (
          <Button size="compact-sm" variant="light" color="red" onClick={stop}>
            Остановить
          </Button>
        )}
        {busy && <Loader size="sm" />}
      </Group>

      {status.text && (
        <Text size="sm" c={status.error ? "red" : "dimmed"}>{status.text}</Text>
      )}

      {items.length > 0 && (
        <Progress.Root size="lg">
          <Progress.Section
            value={items.length ? (100 * done) / items.length : 0}
            color="brand"
            animated={busy}
          >
            <Progress.Label>{done} из {items.length}</Progress.Label>
          </Progress.Section>
        </Progress.Root>
      )}

      {items.length > 0 && (
        <SimpleGrid cols={{ base: 1, sm: 2, md: 3 }} spacing="sm">
          {items.map((item, index) => (
            <CompareTile
              key={item.url}
              item={item}
              onOpen={item.result ? () => setOpenIndex(index) : undefined}
            />
          ))}
        </SimpleGrid>
      )}

      <CompareModal
        item={openItem}
        onClose={() => setOpenIndex(null)}
      />
    </Stack>
  );
}

function CompareTile({ item, onOpen }: { item: CompareItem; onOpen?: () => void }) {
  const ref = useRef<HTMLImageElement>(null);
  const variant = item.result ? shownVariant(item.result) : undefined;
  const label = item.error
    ? `Ошибка: ${item.error}`
    : variant
      ? `${variant.title} · ${detectionSummary(variant.detections)}`
      : item.status === "running"
        ? "Считаем три варианта…"
        : "В очереди";
  return (
    <Card
      withBorder
      padding={0}
      onClick={onOpen}
      style={{ cursor: onOpen ? "pointer" : "default", overflow: "hidden" }}
    >
      <div style={{ position: "relative" }}>
        {/* eslint-disable-next-line @next/next/no-img-element -- кадр оператора из объектной ссылки */}
        <img
          ref={ref}
          src={item.url}
          alt={item.file.name}
          loading="lazy"
          decoding="async"
          style={{ width: "100%", display: "block", aspectRatio: "4 / 3", objectFit: "cover" }}
        />
        {item.result && variant && (
          <MediaBoxes
            mediaRef={ref}
            detections={variant.detections}
            frameWidth={item.result.width}
          />
        )}
        {variant && (
          <Badge
            variant="filled"
            color={shownBadge(variant).color}
            size="sm"
            style={{ position: "absolute", top: 6, left: 6 }}
          >
            {shownBadge(variant).label}
          </Badge>
        )}
      </div>
      <div style={{ padding: 6 }}>
        <Text fz={11} c="dimmed" truncate="end">{item.file.name}</Text>
        <Text fz={11} c={item.error ? "red" : "dimmed"} lineClamp={2}>{label}</Text>
      </div>
    </Card>
  );
}

function CompareModal({ item, onClose }: { item: CompareItem | null; onClose: () => void }) {
  return (
    <Modal
      opened={item !== null}
      onClose={onClose}
      size="95%"
      title={item ? `Сравнение: ${item.file.name}` : "Сравнение"}
      centered
    >
      {item?.result && (
        <Stack gap="md">
          <Text size="xs" c="dimmed">
            Слева направо: поставляемая версия, два «лучших» детектора и два
            состава галереи без синтетики. Рамки и подписи принадлежат своему
            варианту; кадр один и тот же.
          </Text>
          <SimpleGrid cols={{ base: 1, md: 3 }} spacing="md">
            {item.result.variants.map((variant) => (
              <CompareCard
                key={variant.id}
                src={item.url}
                frameWidth={item.result!.width}
                variant={variant}
              />
            ))}
          </SimpleGrid>
        </Stack>
      )}
    </Modal>
  );
}

function CompareCard({
  src,
  frameWidth,
  variant,
}: {
  src: string;
  frameWidth: number;
  variant: CompareVariant;
}) {
  const ref = useRef<HTMLImageElement>(null);
  const [naturalWidth, setNaturalWidth] = useState(0);
  const badge = variant.id === "delivered"
    ? { label: "было", color: "gray" }
    : variant.id.startsWith("no_synth")
      ? { label: "стало", color: "green" }
      : { label: "лучшая", color: "blue" };
  return (
    <Card withBorder padding="sm">
      <Group justify="space-between" align="flex-start" gap="xs">
        <div>
          <Text fw={600} size="sm">{variant.title}</Text>
          <Text size="xs" c="dimmed">{variant.subtitle}</Text>
        </div>
        <Badge color={badge.color} variant="light">{badge.label}</Badge>
      </Group>

      <div style={{ position: "relative", marginTop: 8 }}>
        {/* eslint-disable-next-line @next/next/no-img-element -- кадр оператора из объектной ссылки */}
        <img
          ref={ref}
          src={src}
          alt={variant.title}
          style={{ width: "100%", display: "block" }}
          onLoad={(event) => setNaturalWidth(event.currentTarget.naturalWidth)}
        />
        {naturalWidth > 0 && (
          <MediaBoxes
            mediaRef={ref}
            detections={variant.detections}
            frameWidth={frameWidth}
          />
        )}
      </div>

      <Text size="xs" mt="xs">
        Найдено: {variant.detections.length} · {formatSeconds(variant.seconds * 1000)} с
        {variant.available ? "" : " · недоступно"}
      </Text>
      <Text size="xs" c="dimmed">
        Детектор: {variant.detector_title} · режим: {variant.preset_title}
      </Text>
      <Text size="xs" c="dimmed">
        Кодировщик: {variant.encoder}
      </Text>
      <Text size="xs" c="dimmed">
        Галерея: эталонов {variant.gallery.exemplars}, синтетики {variant.gallery.synthetic},
        деградированных {variant.gallery.degraded}
        {variant.background_applied ? `, фоновых прототипов ${variant.background_applied}` : ""}
      </Text>
      {variant.text_prototypes > 0 && (
        <Text size="xs" c="dimmed">Описаний применено: {variant.text_prototypes}</Text>
      )}

      {!variant.available && (
        <Alert color="red" mt="xs" p="xs">{variant.unavailable_reason}</Alert>
      )}
      {variant.notes.map((note) => (
        <Alert key={note} color="yellow" mt="xs" p="xs">
          <Text size="xs">{note}</Text>
        </Alert>
      ))}

      {variant.detections.length > 0 && (
        <Table withTableBorder={false} mt="xs">
          <Table.Tbody>
            {variant.detections.map((detection, index) => (
              <Table.Tr key={`${detection.class_name}-${index}`}>
                <Table.Td>{detection.class_name}</Table.Td>
                <Table.Td ff="monospace" fz="xs">
                  {detection.confidence.toFixed(3).replace(".", ",")}
                </Table.Td>
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      )}
    </Card>
  );
}
