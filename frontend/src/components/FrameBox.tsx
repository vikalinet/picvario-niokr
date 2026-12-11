"use client";

// Рамки детекции: HTML/CSS поверх <img>, не впечатаны в картинку — не едут
// при любом масштабе показа, подпись (имя) обновляется мгновенно. Клик по
// кадру открывает его крупнее в модалке (стили — globals.css, .framebox).

import { Modal } from "@mantine/core";
import { useState } from "react";

import type { Bbox } from "@/lib/face";

export interface FrameBoxItem {
  bbox_frac: Bbox;
  label?: string;
  unmatched?: boolean;
  /** Домен находки. Нужен объединённому поиску, где на одном кадре рисуются
   * и лица, и логотипы: без разного цвета рамки не отличить друг от друга. */
  kind?: "face" | "logo";
}

function Frame({ frameB64, boxes, zoomed }: { frameB64: string; boxes: FrameBoxItem[]; zoomed?: boolean }) {
  return (
    <div className={`framebox${zoomed ? " zoomed" : ""}`}>
      <img src={frameB64} alt="кадр" />
      {boxes.map((b, i) => {
        const [x1, y1, x2, y2] = b.bbox_frac;
        return (
          <div
            key={i}
            className={`bbox${b.unmatched ? " unmatched" : ""}${b.kind === "logo" ? " logo" : ""}`}
            style={{ left: `${x1 * 100}%`, top: `${y1 * 100}%`, width: `${(x2 - x1) * 100}%`, height: `${(y2 - y1) * 100}%` }}
          >
            {b.label && <div className="tag">{b.label}</div>}
          </div>
        );
      })}
    </div>
  );
}

export function FrameBox({ frameB64, boxes, zoomable = true }: { frameB64: string; boxes: FrameBoxItem[]; zoomable?: boolean }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <div onClick={zoomable ? () => setOpen(true) : undefined}>
        <Frame frameB64={frameB64} boxes={boxes} />
      </div>
      <Modal opened={open} onClose={() => setOpen(false)} size="auto" centered withCloseButton={false} padding={0}>
        <div onClick={() => setOpen(false)}>
          <Frame frameB64={frameB64} boxes={boxes} zoomed />
        </div>
      </Modal>
    </>
  );
}
