"use client";

// Покадровый проигрыватель с перемоткой — общий для запасного режима проверки
// видео (когда браузер не смог открыть саму запись) и для сохранённых проверок
// в истории. Перенесено из web/app.js (videoPlayerState).

import { ActionIcon, Group, Slider, Text } from "@mantine/core";
import { useEffect, useRef, useState } from "react";

import type { Detection } from "@/lib/detect";
import { describeFoundLabel } from "@/lib/detect";

import { MediaBoxes } from "./MediaBoxes";

export interface PlayerFrame {
  /** data URI или URL кадра. */
  image: string;
  timestamp_ms: number;
  width: number;
  detections: Detection[];
}

interface Props {
  frames: PlayerFrame[];
  /** Шаг по умолчанию, мс — используется, пока кадров меньше двух. */
  defaultStepMs?: number;
  autoplay?: boolean;
  /** Высота сцены (CSS-значение) — без неё вертикальная запись растягивается
   * на всю ширину контейнера без ограничения по высоте. С ней сцена получает
   * ровно эту высоту, а кадр вписывается в неё целиком. */
  maxHeight?: string;
}

export function FramePlayer({ frames, defaultStepMs = 400, autoplay = true, maxHeight }: Props) {
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(autoplay && frames.length > 0);
  const imageRef = useRef<HTMLImageElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const [fullscreen, setFullscreen] = useState(false);

  // Шаг — по факту между первыми двумя кадрами, а не константа: если видео
  // разбиралось с другой частотой (sampled_fps), проигрыватель должен идти с
  // той же скоростью, что и настоящий разбор.
  const stepMs = frames.length > 1 ? frames[1].timestamp_ms - frames[0].timestamp_ms : defaultStepMs;

  // Новый набор кадров — сброс к началу. Прямо в теле рендера (не в эффекте):
  // тот же приём, что у draftFor в BoxCanvas — одно лишнее обновление вместо
  // каскада рендер → эффект → ещё рендер.
  const [framesFor, setFramesFor] = useState(frames);
  if (framesFor !== frames) {
    setFramesFor(frames);
    setIndex(0);
    setPlaying(autoplay && frames.length > 0);
  }

  useEffect(() => {
    if (timerRef.current) clearInterval(timerRef.current);
    if (!playing || frames.length < 2) return;
    timerRef.current = setInterval(() => {
      setIndex((previous) => (previous + 1) % frames.length);
    }, stepMs);
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [playing, stepMs, frames.length]);

  useEffect(() => {
    const handler = () => setFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", handler);
    return () => document.removeEventListener("fullscreenchange", handler);
  }, []);

  const frame = frames[index];
  const step = (delta: number) => {
    setPlaying(false);
    setIndex((previous) => (previous + delta + frames.length) % frames.length);
  };

  if (!frames.length) return null;

  // С потолком высоты сцена задаёт размер кадра, а картинка вписывается в неё
  // целиком (contain) — иначе кадр прижимался бы к левому краю, оставляя
  // пустое место справа. Без потолка (страница роликов) — прежнее поведение:
  // кадр на всю ширину, высота по пропорциям.
  const stageHeight = fullscreen ? "100%" : maxHeight;
  const imageStyle: React.CSSProperties =
    maxHeight || fullscreen
      ? { display: "block", width: "100%", height: "100%", objectFit: "contain" }
      : { display: "block", width: "100%" };

  return (
    <div>
      <div
        ref={stageRef}
        style={{
          position: "relative",
          height: stageHeight,
          background: "var(--mantine-color-default-hover)",
          borderRadius: "var(--mantine-radius-sm)",
          overflow: "hidden",
        }}
      >
        {/* eslint-disable-next-line @next/next/no-img-element -- кадр из API/данных, не статика */}
        <img
          ref={imageRef} src={frame.image} alt="Обработанный кадр с отмеченными логотипами"
          style={imageStyle}
        />
        <MediaBoxes mediaRef={imageRef} detections={frame.detections} frameWidth={frame.width} />
      </div>
      <Group gap="xs" mt="xs" wrap="nowrap">
        <ActionIcon variant="default" onClick={() => step(-1)} aria-label="Предыдущий кадр">←</ActionIcon>
        <ActionIcon variant="default" onClick={() => setPlaying((value) => !value)}>
          {playing ? "Пауза" : "Играть"}
        </ActionIcon>
        <ActionIcon variant="default" onClick={() => step(1)} aria-label="Следующий кадр">→</ActionIcon>
        <Slider
          flex={1}
          min={0}
          max={frames.length - 1}
          step={1}
          value={index}
          onChange={(value) => { setPlaying(false); setIndex(value); }}
          label={null}
        />
        <ActionIcon
          variant="default"
          onClick={() => {
            if (document.fullscreenElement) void document.exitFullscreen();
            else void stageRef.current?.requestFullscreen();
          }}
        >
          {fullscreen ? "⤡" : "⤢"}
        </ActionIcon>
      </Group>
      <Text size="xs" c="dimmed" mt={4}>
        {(frame.timestamp_ms / 1000).toFixed(1).replace(".", ",")} с · кадр {index + 1} из {frames.length} ·{" "}
        {describeFoundLabel(frame.detections)}
      </Text>
    </div>
  );
}
