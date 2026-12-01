"use client";

// Виртуализированная сетка плиток истории: при раскрытой загрузке с сотнями
// кадров (архив на станице «Проверка» — до 2000, см. check_archive.py) рендер
// всех плиток разом вешает вкладку — у каждой свои <img> и MediaBoxes со
// своим ResizeObserver. Виртуализация по окну, не по собственному скроллу:
// карточка загрузки живёт в обычном потоке страницы (с историей выше и ниже),
// отдельная прокрутка внутри нее была бы лишней — рендерятся только строки,
// видимые в окне, плюс небольшой запас (overscan).

import { useWindowVirtualizer } from "@tanstack/react-virtual";
import { useEffect, useRef, useState } from "react";

const GAP = 10; // совпадает с spacing="sm" у SimpleGrid в остальных местах

/** Число колонок и ширина контейнера — как у SimpleGrid cols={{ base: 2, sm: 3, md: 4 }}
 * (брейкпоинты Mantine: sm 48em/768px, md 62em/992px). Ширина нужна, чтобы
 * оценить высоту плитки до первого замера: иначе виртуализатор стартует с
 * грубой константы и «прыгает» при прокрутке. */
function useColumns(ref: React.RefObject<HTMLElement | null>): { columns: number; width: number } {
  const [state, setState] = useState({ columns: 2, width: 0 });
  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    const measure = () => {
      const width = node.clientWidth;
      const columns = width >= 992 ? 4 : width >= 768 ? 3 : 2;
      setState((previous) =>
        previous.columns === columns && previous.width === width ? previous : { columns, width },
      );
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, [ref]);
  return state;
}

interface Props<T> {
  items: T[];
  getKey: (item: T) => string;
  renderItem: (item: T, index: number) => React.ReactNode;
  /** Начальная оценка высоты плитки (с подписью) — виртуализатор уточняет её
   * сам после первого рендера каждой строки (measureElement). */
  estimateTileHeight?: number;
}

export function VirtualTileGrid<T>({ items, getKey, renderItem, estimateTileHeight = 150 }: Props<T>) {
  const containerRef = useRef<HTMLDivElement>(null);
  const { columns, width } = useColumns(containerRef);
  const rowCount = Math.ceil(items.length / columns);
  // Точная стартовая оценка: картинка держит aspectRatio 4/3 (высота = ширина
  // столбца × 3/4), под ней подпись в две строки (~36 px). measureElement всё
  // равно уточнит по факту, но с верной оценкой прокрутка не дёргается.
  const columnWidth = width > 0 ? (width - GAP * (columns - 1)) / columns : 0;
  const estimatedTile = columnWidth > 0 ? Math.round(columnWidth * 0.75) + 36 : estimateTileHeight;

  // Смещение карточки относительно начала документа: без него строки
  // виртуализатора считались бы от верха окна, а не от своего места на
  // странице (выше — другие загрузки истории). offsetTop тут не годится: он
  // считается от ближайшего position:relative-предка (у Card/Collapse из
  // Mantine он есть), а не от начала документа — тот же случай, что уже был
  // в VideoDetect.tsx (usePlayerHeight), решение то же — getBoundingClientRect
  // + текущий scrollY. Читать ref.current прямо при рендере нельзя
  // (react-hooks/refs) — меряем в эффекте; пересчитываем по скроллу и
  // резайзу, а не только при монтировании: раскрытие соседней карточки выше
  // сдвигает эту, не меняя её собственный размер (на него среагировал бы
  // ResizeObserver в useColumns, а на чужой сдвиг — нет).
  const [scrollMargin, setScrollMargin] = useState(0);
  useEffect(() => {
    const node = containerRef.current;
    if (!node) return;
    const measure = () => {
      const next = node.getBoundingClientRect().top + window.scrollY;
      setScrollMargin((previous) => (previous === next ? previous : next));
    };
    measure();
    window.addEventListener("resize", measure);
    window.addEventListener("scroll", measure, { passive: true });
    return () => {
      window.removeEventListener("resize", measure);
      window.removeEventListener("scroll", measure);
    };
  }, []);

  const virtualizer = useWindowVirtualizer({
    count: rowCount,
    estimateSize: () => estimatedTile + GAP,
    overscan: 3,
    scrollMargin,
  });

  return (
    <div ref={containerRef} style={{ position: "relative", height: virtualizer.getTotalSize(), width: "100%" }}>
      {virtualizer.getVirtualItems().map((virtualRow) => {
        const start = virtualRow.index * columns;
        const rowItems = items.slice(start, start + columns);
        return (
          <div
            key={virtualRow.key}
            ref={virtualizer.measureElement}
            data-index={virtualRow.index}
            style={{
              position: "absolute", top: 0, left: 0, width: "100%",
              display: "grid", gridTemplateColumns: `repeat(${columns}, 1fr)`, gap: GAP,
              transform: `translateY(${virtualRow.start - virtualizer.options.scrollMargin}px)`,
            }}
          >
            {rowItems.map((item, offset) => <div key={getKey(item)}>{renderItem(item, start + offset)}</div>)}
          </div>
        );
      })}
    </div>
  );
}
