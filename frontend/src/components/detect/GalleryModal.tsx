"use client";

// Просмотр крупным планом с перелистыванием — общий для вариантов эталона
// бренда и для пакетной проверки картинок. Перенесено из web/app.js
// (openGallery/closeGallery и разметка #gallery-modal в index.html).

import { ActionIcon, Group, Text } from "@mantine/core";
import { useEffect, useRef, useState } from "react";

import type { Detection } from "@/lib/detect";

import { MediaBoxes } from "./MediaBoxes";

export interface GalleryItem {
  src: string;
  alt: string;
  caption: string;
  detections?: Detection[];
  frameWidth?: number;
}

interface Props {
  items: GalleryItem[];
  /** null — закрыто. */
  index: number | null;
  onClose: () => void;
  onNavigate: (index: number) => void;
}

// Кнопки закрепляются за экран, а не за кадр: у разных превью (квадратный
// эталон, узкая полоска вклейки) разная сторона, и фигура, подогнанная под
// содержимое, меняла бы размер при перелистывании — крестик и стрелки,
// привязанные к её углам, скакали бы вместе с ней. Сцена ниже — фиксированного
// размера, картинка любых пропорций вписывается внутрь неё, не меняя её саму.
const STAGE_WIDTH = "min(860px, 86vw)";
const STAGE_HEIGHT = "min(600px, 72vh)";

export function GalleryModal({ items, index, onClose, onNavigate }: Props) {
  const [zoomed, setZoomed] = useState(false);
  const imageRef = useRef<HTMLImageElement>(null);
  const open = index !== null && items.length > 0;
  const safeIndex = open ? ((index as number) % items.length + items.length) % items.length : 0;
  const item = open ? items[safeIndex] : null;

  // Другая рамка — снять приближение. Прямо в теле рендера, не в эффекте: тот
  // же приём, что у FramePlayer и у draftFor в BoxCanvas.
  const [zoomedFor, setZoomedFor] = useState(index);
  if (zoomedFor !== index) {
    setZoomedFor(index);
    setZoomed(false);
  }

  useEffect(() => {
    if (!open) return;
    const handler = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
      if (event.key === "ArrowLeft") onNavigate((index as number) - 1);
      if (event.key === "ArrowRight") onNavigate((index as number) + 1);
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [open, index, onClose, onNavigate]);

  if (!open || !item) return null;

  return (
    <div style={{ position: "fixed", inset: 0, zIndex: 300 }}>
      <div
        style={{ position: "absolute", inset: 0, background: "rgba(0, 0, 0, 0.72)" }}
        onClick={onClose}
      />

      {/* Крестик и стрелки — fixed к окну просмотра, независимо от сцены. */}
      <ActionIcon
        variant="filled" color="dark" radius="xl" size="lg"
        style={{ position: "fixed", top: 16, right: 16, zIndex: 2 }}
        onClick={onClose} aria-label="Закрыть"
      >
        ✕
      </ActionIcon>
      {items.length > 1 && (
        <>
          <ActionIcon
            variant="filled" color="dark" radius="xl" size="lg"
            style={{ position: "fixed", left: 16, top: "50%", transform: "translateY(-50%)", zIndex: 2 }}
            onClick={() => onNavigate(safeIndex - 1)} aria-label="Предыдущий"
          >
            ‹
          </ActionIcon>
          <ActionIcon
            variant="filled" color="dark" radius="xl" size="lg"
            style={{ position: "fixed", right: 16, top: "50%", transform: "translateY(-50%)", zIndex: 2 }}
            onClick={() => onNavigate(safeIndex + 1)} aria-label="Следующий"
          >
            ›
          </ActionIcon>
        </>
      )}

      <div
        style={{
          position: "relative", zIndex: 1, height: "100%",
          display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 10,
          padding: "16px 72px", pointerEvents: "none",
        }}
      >
        <div
          style={{
            width: STAGE_WIDTH, height: STAGE_HEIGHT,
            display: "flex", alignItems: "center", justifyContent: "center",
            overflow: "hidden", pointerEvents: "auto",
          }}
        >
          <div
            style={{
              position: "relative", maxWidth: "100%", maxHeight: "100%",
              transition: "transform 0.15s ease", transform: zoomed ? "scale(1.8)" : undefined,
            }}
          >
            {/* eslint-disable-next-line @next/next/no-img-element -- превью из API (data URI/объектная ссылка) */}
            <img
              ref={imageRef}
              src={item.src}
              alt={item.alt}
              onClick={() => setZoomed((value) => !value)}
              style={{
                display: "block", maxWidth: STAGE_WIDTH, maxHeight: STAGE_HEIGHT, objectFit: "contain",
                background: "var(--mantine-color-body)", borderRadius: 4,
                cursor: zoomed ? "zoom-out" : "zoom-in",
              }}
            />
            {item.detections && item.frameWidth && (
              <MediaBoxes mediaRef={imageRef} detections={item.detections} frameWidth={item.frameWidth} />
            )}
          </div>
        </div>
        <Text size="xs" c="white" ta="center" style={{ pointerEvents: "auto" }}>
          {item.alt} · {item.caption} ({safeIndex + 1}/{items.length})
        </Text>
        <Text fz={11} c="rgba(255, 255, 255, 0.6)" style={{ pointerEvents: "auto" }}>
          Клик по изображению — приблизить · ← → — листать · Esc — закрыть
        </Text>
      </div>
    </div>
  );
}

export function GalleryTrigger({ caption, alt, src, onOpen }: { caption: string; alt: string; src: string; onOpen: () => void }) {
  return (
    <figure
      onClick={onOpen}
      style={{ margin: 0, cursor: "pointer", textAlign: "center", width: 96 }}
      title={caption ? `${alt} · ${caption}` : alt}
    >
      {/* eslint-disable-next-line @next/next/no-img-element -- превью из API (data URI) */}
      <img
        src={src}
        alt={alt}
        loading="lazy"
        style={{ width: 96, height: 96, objectFit: "cover", borderRadius: 6, border: "1px solid var(--mantine-color-default-border)" }}
      />
      <Group justify="center">
        <Text fz={11} c="dimmed" truncate="end" maw={96}>{caption}</Text>
      </Group>
    </figure>
  );
}
