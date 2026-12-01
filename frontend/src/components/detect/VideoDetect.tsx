"use client";

// Проверка на видео: живой ход разбора, затем просмотр разобранной записи —
// плавно (сам загруженный файл, синхронизированный по временным меткам) или
// покадрово (если браузер не смог открыть запись), и отчёт по экспозиции
// бренда. Перенесено из web/app.js (processVideo, startSmoothPlayer,
// startVideoPlayer, buildExposureTable).

import { Alert, Badge, Button, Card, FileButton, ScrollArea, Stack, Table, Text } from "@mantine/core";
import { useEffect, useRef, useState } from "react";

import {
  type BrandExposureReport, type FrameProgress, type JobStatus,
  describeFoundLabel, detectApi, formatDuration,
} from "@/lib/detect";

import { type PlayerFrame, FramePlayer } from "./FramePlayer";
import { MediaBoxes } from "./MediaBoxes";
import classes from "./VideoDetect.module.css";

interface Props {
  disabled: boolean;
}

// Высота сцены проигрывателя считается от её верхней кромки до низа окна:
// запись занимает всю ширину раздела, но не уходит за нижний край экрана.
// Запас внизу — под кнопку «Полный экран» и подпись времени под сценой.
const BELOW_STAGE_SPACE = 48;
const MIN_PLAYER_HEIGHT = 240;
const PLAYER_HEIGHT_FALLBACK = 480;
// Журнал разбора — под записью: рядом с ней он отнимал бы у неё ширину.
const LOG_HEIGHT = 160;

export function VideoDetect({ disabled }: Props) {
  const [status, setStatus] = useState<{ text: string; error?: boolean }>({ text: "" });
  const [busy, setBusy] = useState(false);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [frames, setFrames] = useState<FrameProgress[]>([]);
  const [log, setLog] = useState<string[]>([]);
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [smoothFailed, setSmoothFailed] = useState(false);
  const [exposure, setExposure] = useState<BrandExposureReport | null>(null);
  const cancelRef = useRef(false);
  const stageTopRef = useRef<HTMLDivElement>(null);
  const playerHeight = usePlayerHeight(stageTopRef);

  useEffect(() => () => { cancelRef.current = true; }, []);

  const process = async (file: File) => {
    cancelRef.current = false;
    setVideoFile(file);
    setFrames([]);
    setLog([]);
    setExposure(null);
    setSmoothFailed(false);
    setStatus({ text: "Запись принята, идёт разбор…" });
    setBusy(true);

    try {
      let state = await detectApi.submitVideo(file);
      setJob(state);
      const collected: FrameProgress[] = [];

      while (state.status === "queued" || state.status === "processing") {
        if (cancelRef.current) return;
        await new Promise((resolve) => setTimeout(resolve, 800));
        try {
          state = await detectApi.jobStatus(state.job_id, collected.length);
        } catch {
          continue;
        }
        collected.push(...state.frames);
        setFrames([...collected]);
        setLog((previous) => mergeLog(previous, state.log));
        setStatus({ text: `Обработка: ${state.status}…` });
      }
      setLog((previous) => mergeLog(previous, state.log));
      setJob(state);

      if (state.status !== "done") {
        setStatus({ text: `Не удалось обработать запись: ${state.error ?? "неизвестная ошибка"}`, error: true });
        return;
      }

      const report = await detectApi.exposure(state.job_id);
      // В историю — независимо от того, нашлись ли бренды: как и с картинками,
      // «ничего не найдено» тоже результат проверки, который стоит видеть.
      // media_id связывает результат с mp4-превью, снятым при разборе.
      void detectApi
        .saveVideoCheck(collected, file.name, report.exposures.length ? report : null, state.media_id)
        .catch((error: unknown) => {
          console.error("Не удалось сохранить результат в историю:", error);
        });

      if (!report.exposures.length) {
        setStatus({ text: "Запись обработана, зарегистрированных брендов в ней не найдено." });
        return;
      }
      setStatus({ text: "" });
      setExposure(report);
    } catch (error) {
      setStatus({ text: `Ошибка: ${(error as Error).message}`, error: true });
    } finally {
      setBusy(false);
    }
  };

  const processing = job && (job.status === "queued" || job.status === "processing");
  const lastLive = frames.at(-1);

  return (
    <Stack gap="sm">
      <FileButton onChange={(file) => file && void process(file)} accept="video/*" disabled={disabled || busy}>
        {(props) => (
          <Button {...props} variant="default">Загрузить видео — считается экспозиция бренда</Button>
        )}
      </FileButton>

      {status.text && <Text size="sm" c={status.error ? "red" : "dimmed"}>{status.text}</Text>}

      {job && (
        <Stack gap="xs" ref={stageTopRef}>
          {processing && lastLive && (
            <LiveFrame frame={lastLive} height={playerHeight} />
          )}
          {!processing && frames.length > 0 && videoFile && !smoothFailed && (
            <SmoothFilePlayer
              file={videoFile} frames={frames} height={playerHeight}
              onFailed={() => setSmoothFailed(true)}
            />
          )}
          {!processing && frames.length > 0 && (smoothFailed || !videoFile) && (
            <FramePlayer frames={frames.map(toPlayerFrame)} maxHeight={`${playerHeight}px`} />
          )}

          {log.length > 0 && (
            <ScrollArea h={LOG_HEIGHT} type="auto">
              <Stack gap={2}>
                {log.map((line, index) => (
                  <Text key={index} size="xs" c={line.startsWith("Ошибка") ? "red" : "dimmed"}>{line}</Text>
                ))}
              </Stack>
            </ScrollArea>
          )}
        </Stack>
      )}

      {exposure && <ExposureTable report={exposure} />}
    </Stack>
  );
}

function mergeLog(previous: string[], incoming: string[]): string[] {
  return incoming.length > previous.length ? incoming : previous;
}

// Высота сцены проигрывателя — от её верхней кромки до низа окна. Пересчёт
// после каждого рендера: строки статуса и отчёт меняют положение блока, а
// лишнего обновления не будет — setState с тем же числом React пропускает.
// Кромка берётся по документу (со scrollY), а не по окну: иначе от прокрутки
// к журналу высота росла бы на каждом шаге опроса.
function usePlayerHeight(ref: React.RefObject<HTMLDivElement | null>): number {
  const [height, setHeight] = useState(PLAYER_HEIGHT_FALLBACK);
  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    const measure = () => {
      const top = node.getBoundingClientRect().top + window.scrollY;
      setHeight(Math.max(MIN_PLAYER_HEIGHT, Math.round(window.innerHeight - top - BELOW_STAGE_SPACE)));
    };
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  });
  return height;
}

/** Стиль сцены: высоту ей задаёт CSS-модуль через переменную. */
function stageStyle(height: number | string | undefined): React.CSSProperties {
  if (height == null) return {};
  return {
    "--player-height": typeof height === "number" ? `${height}px` : height,
  } as React.CSSProperties;
}

export function toPlayerFrame(frame: FrameProgress): PlayerFrame {
  return { image: frame.image, timestamp_ms: frame.timestamp_ms, width: frame.width, detections: frame.detections };
}

// Живой кадр хода обработки — тот же приём, что у страницы демонстрационных
// роликов: картинка и рамки обновляются, не пересоздаются, чтобы не мигать.
function LiveFrame({ frame, height }: { frame: FrameProgress; height: number }) {
  const ref = useRef<HTMLImageElement>(null);
  return (
    <div className={classes.stage} style={stageStyle(height)}>
      {/* eslint-disable-next-line @next/next/no-img-element -- живой кадр хода разбора, не статика */}
      <img
        ref={ref} src={frame.image} alt="Последний обработанный кадр с отмеченными логотипами"
        className={classes.media}
      />
      <MediaBoxes mediaRef={ref} detections={frame.detections} frameWidth={frame.width} />
      <Badge variant="light" className={classes.badge}>идёт разбор…</Badge>
    </div>
  );
}

// Последний обработанный кадр с отметкой времени не позже ms — тот же приём,
// что и расчёт экспозиции: кадр представляет промежуток до следующего.
function frameIndexAt(frames: FrameProgress[], ms: number): number {
  let low = 0;
  let high = frames.length - 1;
  let found = -1;
  while (low <= high) {
    const middle = (low + high) >> 1;
    if (frames[middle].timestamp_ms <= ms) {
      found = middle;
      low = middle + 1;
    } else {
      high = middle - 1;
    }
  }
  return found;
}

// Проигрывает саму запись с полной частотой кадров — покадровый разбор идёт
// лишь 2,5 кадра в секунду и рывками. Рамки берутся из последнего
// обработанного кадра не позже текущего момента. Источник — ссылка на mp4:
// у только что загруженной записи это объектная ссылка браузера, у
// сохранённой в истории — адрес превью из API.
export function SmoothVideoPlayer(
  { src, frames, height, onFailed }: {
    src: string | null; frames: FrameProgress[]; height?: number | string; onFailed: () => void;
  },
) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const [index, setIndex] = useState(0);
  const [timeLabel, setTimeLabel] = useState("");

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !src) return;
    let raf = 0;
    const tick = () => {
      const found = frameIndexAt(frames, video.currentTime * 1000);
      setIndex(found);
      const frame = frames[found];
      if (frame) {
        const seconds = video.currentTime.toFixed(1).replace(".", ",");
        setTimeLabel(`${seconds} с · ${describeFoundLabel(frame.detections)}`);
      }
      raf = requestAnimationFrame(tick);
    };
    const onLoaded = () => {
      if (!video.videoWidth) {
        onFailed();
        return;
      }
      video.play().catch(() => undefined);
      raf = requestAnimationFrame(tick);
    };
    const onError = () => onFailed();
    video.addEventListener("loadedmetadata", onLoaded, { once: true });
    video.addEventListener("error", onError, { once: true });
    return () => {
      cancelAnimationFrame(raf);
      video.removeEventListener("loadedmetadata", onLoaded);
      video.removeEventListener("error", onError);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- только при смене набора кадров/источника
  }, [frames, src]);

  const frame = frames[index];

  return (
    <div>
      <div ref={stageRef} className={classes.stage} style={stageStyle(height)}>
        <video
          ref={videoRef} src={src ?? undefined} muted loop playsInline controls
          disablePictureInPicture className={classes.media}
        />
        {frame && <MediaBoxes mediaRef={videoRef} detections={frame.detections} frameWidth={frame.width} />}
      </div>
      <Button
        variant="subtle" size="compact-xs" mt={4}
        onClick={() => void stageRef.current?.requestFullscreen()}
      >
        Полный экран
      </Button>
      {timeLabel && <Text size="xs" c="dimmed" mt={4}>{timeLabel}</Text>}
    </div>
  );
}

// Запись, загруженная только что: файл ещё в браузере, поэтому источник —
// объектная ссылка. Она создаётся и освобождается парой на каждый файл.
function SmoothFilePlayer(
  { file, frames, height, onFailed }: {
    file: File; frames: FrameProgress[]; height: number | string; onFailed: () => void;
  },
) {
  const [src, setSrc] = useState<string | null>(null);

  useEffect(() => {
    const objectUrl = URL.createObjectURL(file);
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setSrc(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);

  return <SmoothVideoPlayer src={src} frames={frames} height={height} onFailed={onFailed} />;
}

export function ExposureTable({ report }: { report: BrandExposureReport }) {
  return (
    <Card withBorder padding="md">
      <Table.ScrollContainer minWidth={560}>
        <Table withTableBorder={false}>
          <Table.Caption>
            Запись {formatDuration(report.video_duration_ms)}, обработано {report.frames_processed} кадров{" "}
            ({report.sampled_fps} из {report.source_fps} к/с) · длительность кратна шагу {report.duration_granularity_ms} мс · расчёт занял {report.seconds_spent} с
          </Table.Caption>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>Бренд</Table.Th>
              <Table.Th>Длительность</Table.Th>
              <Table.Th>Появлений</Table.Th>
              <Table.Th>Площадь кадра</Table.Th>
              <Table.Th>Интервал</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {report.exposures.map((item) => {
              const share = report.video_duration_ms ? item.duration_ms / report.video_duration_ms : 0;
              return (
                <Table.Tr key={item.class_id}>
                  <Table.Td>{item.class_name}</Table.Td>
                  <Table.Td>{formatDuration(item.duration_ms)} ({Math.round(share * 100)} % записи)</Table.Td>
                  <Table.Td>{item.appearances}</Table.Td>
                  <Table.Td>{(item.avg_frame_area_share * 100).toFixed(1)} % · до {(item.max_frame_area_share * 100).toFixed(1)} %</Table.Td>
                  <Table.Td>{formatDuration(item.first_seen_ms)} — {formatDuration(item.last_seen_ms)}</Table.Td>
                </Table.Tr>
              );
            })}
          </Table.Tbody>
        </Table>
      </Table.ScrollContainer>
      {report.forbidden_pairs.length > 0 && (
        <Alert variant="light" color="orange" mt="sm">
          Встречены запретные сочетания брендов: {report.forbidden_pairs.map((pair) => pair.join(" + ")).join(", ")}
        </Alert>
      )}
    </Card>
  );
}
