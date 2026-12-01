"use client";

// Рамки поверх картинки или видео — общие для одиночной проверки, пакетной
// сетки, живого хода разбора видео и проигрывателя исходной записи. Перенесено
// из старого интерфейса (drawMediaBoxes в web/app.js — было у каждой страницы
// своей копией).

import { useEffect, useState } from "react";

import type { Detection } from "@/lib/detect";

interface Props {
  /** Элемент, по размеру которого считается масштаб (img или video). */
  mediaRef: React.RefObject<HTMLElement | null>;
  detections: Detection[];
  /** Ширина ИСХОДНОГО кадра в пикселях — координаты рамок в этих единицах. */
  frameWidth: number;
}

interface Geometry {
  width: number;
  /** Смещение элемента внутри родителя: ноль в обычном показе, но ненулевое
   * в полноэкранном режиме, где контейнер растянут на весь экран, а медиа
   * отцентровано внутри него (letterbox). */
  left: number;
  top: number;
}

/** Рамка поверх кадра, с подписью бренда и уверенности. */
export function MediaBoxes({ mediaRef, detections, frameWidth }: Props) {
  // Размер элемента — только из эффекта/наблюдателя, не из ref.current в теле
  // рендера: тем же приёмом, что холст разметки (BoxCanvas), меряет area.
  //
  // Размер самого элемента (clientWidth) — это размер ЕГО РАМКИ, не обязательно
  // видимой картинки внутри: при object-fit: contain картинка вписывается с
  // полями, при object-fit: cover — заполняет рамку с обрезкой краёв. В обоих
  // случаях видимая часть картинки меньше или больше clientWidth, и расчёт
  // напрямую от него сдвигает рамки. Приводим к реальному видимому
  // прямоугольнику картинки через её истинные (natural/video) размеры.
  const [geometry, setGeometry] = useState<Geometry | null>(null);
  useEffect(() => {
    const node = mediaRef.current;
    if (!node) return;
    const measure = () => {
      const boxWidth = node.clientWidth;
      const boxHeight = node.clientHeight;
      const natural =
        node instanceof HTMLImageElement
          ? { width: node.naturalWidth, height: node.naturalHeight }
          : node instanceof HTMLVideoElement
            ? { width: node.videoWidth, height: node.videoHeight }
            : null;
      const fit = node instanceof HTMLElement ? getComputedStyle(node).objectFit : "fill";

      let contentWidth = boxWidth;
      let contentHeight = boxHeight;
      if (natural && natural.width && natural.height && (fit === "contain" || fit === "cover")) {
        const fitScale =
          fit === "contain"
            ? Math.min(boxWidth / natural.width, boxHeight / natural.height)
            : Math.max(boxWidth / natural.width, boxHeight / natural.height);
        contentWidth = natural.width * fitScale;
        contentHeight = natural.height * fitScale;
      }

      setGeometry({
        width: contentWidth,
        left: node.offsetLeft + (boxWidth - contentWidth) / 2,
        top: node.offsetTop + (boxHeight - contentHeight) / 2,
      });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    // Размер элемента может быть задан сценой (width/height: 100%) и при
    // загрузке картинки/записи уже не меняется — ResizeObserver о таком не
    // сообщит, а без natural/video размеров поля от contain не посчитать.
    // Поэтому меряем ещё и по факту загрузки.
    node.addEventListener("load", measure);
    node.addEventListener("loadedmetadata", measure);
    return () => {
      observer.disconnect();
      node.removeEventListener("load", measure);
      node.removeEventListener("loadedmetadata", measure);
    };
  }, [mediaRef]);

  if (!geometry || !frameWidth) return null;
  const scale = geometry.width / frameWidth;
  if (!scale) return null;

  return (
    <div style={{ position: "absolute", inset: 0, pointerEvents: "none" }}>
      {detections.map((detection, index) => (
        <div
          key={`${detection.class_id}-${index}`}
          style={{
            position: "absolute",
            left: geometry.left + detection.bbox.x * scale,
            top: geometry.top + detection.bbox.y * scale,
            width: detection.bbox.width * scale,
            height: detection.bbox.height * scale,
            border: "2px solid var(--mantine-color-brand-6)",
            boxSizing: "border-box",
          }}
        >
          <span
            style={{
              position: "absolute",
              left: 0,
              top: -20,
              background: "var(--mantine-color-brand-6)",
              color: "#fff",
              fontSize: 12,
              padding: "1px 5px",
              borderRadius: 3,
              whiteSpace: "nowrap",
            }}
          >
            {detection.class_name} {detection.confidence.toFixed(2).replace(".", ",")}
          </span>
        </div>
      ))}
    </div>
  );
}
