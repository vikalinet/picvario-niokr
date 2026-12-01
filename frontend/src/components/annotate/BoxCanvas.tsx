"use client";

// Холст разметки: кадр и рамки поверх него. Рамку можно нарисовать, выбрать,
// перетащить, потянуть за угол или сторону; кадр — увеличить колесом и
// сдвинуть.
//
// Координаты рамок хранятся в пикселях ИСХОДНОГО кадра, а не экранных: кадр
// показывается в любом масштабе, и привязка к экрану дала бы разметку,
// зависящую от размера окна. Перевод в экранные — только при отрисовке.
//
// Рамки рисуются на холсте размером с видимую область, а не с картинку:
// так линии и ручки остаются тонкими и чёткими при любом увеличении. Без
// увеличения логотипы в 20–30 пикселей не обвести точно, а таких в реальной
// съёмке около пятой части.

import { Autocomplete, Button, Group, Loader, Paper, Stack, Tooltip } from "@mantine/core";
import { useCallback, useEffect, useRef, useState } from "react";

import type { Bbox, Box } from "@/lib/dataset";

import classes from "./BoxCanvas.module.css";

// Экранных пикселей: короткий росчерк мышью — это клик, а не рамка.
const MIN_BOX_SIDE = 6;
// Половина стороны ручки и запас попадания по ней, экранных пикселей.
const HANDLE = 4;
const HANDLE_HIT = 7;
// Наибольшее увеличение: экранных пикселей на пиксель кадра. Восьми хватает,
// чтобы рамка логотипа в 20 пикселей заняла на экране 160.
const MAX_SCALE = 8;
const WHEEL_STEP = 1.15;

const COLOR = "#0E6E6C";
const COLOR_SELECTED = "#C2632C";

interface Props {
  src: string;
  /** Размер исходного кадра — в этих координатах лежат рамки. */
  width: number;
  height: number;
  boxes: Box[];
  selected: number;
  onAdd: (bbox: Bbox) => void;
  onSelect: (index: number) => void;
  /** Рамку передвинули или изменили размер. */
  onChange: (index: number, bbox: Bbox) => void;
  /** Название логотипа выбранной рамки исправлено. */
  onRename: (index: number, name: string) => void;
  onDelete: (index: number) => void;
  /** Подсказки для поля названия: что уже встречалось. */
  labelOptions: string[];
}

// Ширина панели выбранной рамки и её отступ от рамки, экранных пикселей.
const PANEL_WIDTH = 260;
const PANEL_GAP = 6;
const PANEL_HEIGHT = 92;

/** Вид: экранных пикселей на пиксель кадра и положение кадра в области. */
interface View {
  scale: number;
  x: number;
  y: number;
}

// Что тянут мышью: стороны рамки, которые двигаются вместе с курсором.
type Edges = { left: boolean; top: boolean; right: boolean; bottom: boolean };

type Drag =
  | { kind: "draw"; startX: number; startY: number; nowX: number; nowY: number }
  | { kind: "pan"; startX: number; startY: number; view: View }
  | { kind: "edit"; index: number; edges: Edges; startX: number; startY: number; bbox: Bbox; moved: boolean };

const MOVE: Edges = { left: true, top: true, right: true, bottom: true };

const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

export function BoxCanvas({
  src, width, height, boxes, selected, onAdd, onSelect, onChange, onRename, onDelete, labelOptions,
}: Props) {
  const areaRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const labelRef = useRef<HTMLInputElement>(null);
  // Название в поле панели: правится локально и уходит наверх по Enter или
  // при уходе из поля — каждая буква не должна помечать кадр изменённым.
  const [labelDraft, setLabelDraft] = useState("");
  const dragRef = useRef<Drag | null>(null);
  const [drag, setDrag] = useState<Drag | null>(null);
  // Рамка под правкой — показывается, пока тянут, и уходит наверх по отпусканию:
  // так перерисовка во время перетаскивания не гоняет состояние всей страницы.
  const [draft, setDraft] = useState<{ index: number; bbox: Bbox } | null>(null);
  const [view, setView] = useState<View>({ scale: 1, x: 0, y: 0 });
  const [fitScale, setFitScale] = useState(1);
  const [area, setArea] = useState({ w: 0, h: 0 });
  const [spaceHeld, setSpaceHeld] = useState(false);
  const [cursor, setCursor] = useState("crosshair");
  // Пока новая картинка не загрузилась, старая не показывается вместе с уже
  // обновившимися рамками — иначе рамки нового кадра на секунду оказываются
  // поверх предыдущего кадра, что выглядит как рассинхронизация. loadedSrc
  // обновляется только по onLoad (кэш браузера тоже проходит через него, просто
  // почти мгновенно); отдельный сброс на смену src не нужен — пока не пришёл
  // onLoad нового кадра, loadedSrc хранит прежний src и сам не совпадает с новым.
  const [loadedSrc, setLoadedSrc] = useState<string | null>(null);
  const ready = loadedSrc === src;

  // Вписать кадр в область целиком — при открытии кадра и по клавише F.
  const fit = useCallback(() => {
    const node = areaRef.current;
    if (!node || !width || !height) return;
    const w = node.clientWidth;
    const h = node.clientHeight;
    const scale = Math.min(w / width, h / height);
    setFitScale(scale);
    setView({ scale, x: (w - width * scale) / 2, y: (h - height * scale) / 2 });
  }, [width, height]);

  // Новый кадр — новый вид.
  useEffect(() => { fit(); }, [fit, src]);

  // Размер области меняется с окном: холст под неё, вид вписывается заново.
  useEffect(() => {
    const node = areaRef.current;
    if (!node) return;
    const observer = new ResizeObserver(() => {
      setArea({ w: node.clientWidth, h: node.clientHeight });
      fit();
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, [fit]);

  const toScreen = useCallback(
    ([x, y, w, h]: Bbox) => ({ x: view.x + x * view.scale, y: view.y + y * view.scale, w: w * view.scale, h: h * view.scale }),
    [view],
  );
  const toImage = useCallback(
    (sx: number, sy: number) => ({ x: (sx - view.x) / view.scale, y: (sy - view.y) / view.scale }),
    [view],
  );

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !area.w || !area.h) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = area.w * ratio;
    canvas.height = area.h * ratio;
    const context = canvas.getContext("2d");
    if (!context) return;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, area.w, area.h);
    // Пока картинка не догрузилась, рамки не рисуются вовсе: иначе на экране
    // мелькают рамки нового кадра поверх ещё предыдущей картинки.
    if (!ready) return;

    boxes.forEach((box, index) => {
      const bbox = draft && draft.index === index ? draft.bbox : box.bbox;
      const r = toScreen(bbox);
      const isSelected = index === selected;
      const color = isSelected ? COLOR_SELECTED : COLOR;
      context.lineWidth = isSelected ? 2 : 1.5;
      context.strokeStyle = color;
      context.strokeRect(r.x, r.y, r.w, r.h);

      // На рамке — только название: по нему разметчик и сверяет связность
      // («Geico» здесь и там). Номер рамки остаётся в таблице под кадром.
      const label = box.class_name;
      context.font = '12px "Segoe UI", system-ui, sans-serif';
      const textWidth = context.measureText(label).width + 8;
      context.fillStyle = color;
      context.fillRect(r.x, Math.max(0, r.y - 16), textWidth, 16);
      context.fillStyle = "#FFFFFF";
      context.fillText(label, r.x + 4, Math.max(11, r.y - 4));

      if (isSelected) {
        context.fillStyle = "#FFFFFF";
        context.strokeStyle = COLOR_SELECTED;
        context.lineWidth = 1.5;
        for (const [hx, hy] of handlePoints(r)) {
          context.fillRect(hx - HANDLE, hy - HANDLE, HANDLE * 2, HANDLE * 2);
          context.strokeRect(hx - HANDLE, hy - HANDLE, HANDLE * 2, HANDLE * 2);
        }
      }
    });

    if (drag?.kind === "draw") {
      context.lineWidth = 2;
      context.setLineDash([5, 4]);
      context.strokeStyle = COLOR_SELECTED;
      context.strokeRect(
        Math.min(drag.startX, drag.nowX), Math.min(drag.startY, drag.nowY),
        Math.abs(drag.nowX - drag.startX), Math.abs(drag.nowY - drag.startY),
      );
      context.setLineDash([]);
    }
  }, [area, boxes, drag, draft, ready, selected, toScreen]);

  useEffect(() => { draw(); }, [draw]);

  // Выбрана другая рамка или её переименовали — в поле её название. Сброс
  // прямо при отрисовке, а не в эффекте: так поле не мелькает прежним текстом.
  const selectedName = selected >= 0 ? boxes[selected]?.class_name ?? "" : "";
  const draftKey = `${selected}\u0000${selectedName}`;
  const [draftFor, setDraftFor] = useState(draftKey);
  if (draftFor !== draftKey) {
    setDraftFor(draftKey);
    setLabelDraft(selectedName);
  }

  // Набранное, но ещё не применённое название — вместе с рамкой, к которой
  // оно относится. Хранится в ref, а не берётся из поля в момент ухода: щелчок
  // по другой рамке переключает выбор РАНЬШЕ, чем поле теряет фокус, и к тому
  // моменту в поле уже название новой рамки — набранное терялось.
  const pendingRef = useRef<{ index: number; name: string } | null>(null);

  const commitLabel = useCallback(() => {
    const pending = pendingRef.current;
    pendingRef.current = null;
    if (!pending) return;
    const name = pending.name.trim();
    const before = boxes[pending.index]?.class_name;
    if (name && before !== undefined && name !== before) onRename(pending.index, name);
  }, [boxes, onRename]);

  const editLabel = (value: string) => {
    setLabelDraft(value);
    if (selected >= 0) pendingRef.current = { index: selected, name: value };
  };

  const focusLabel = () => {
    // Панель появляется после выбора рамки — фокус на следующем кадре отрисовки.
    requestAnimationFrame(() => { labelRef.current?.focus(); labelRef.current?.select(); });
  };

  // Enter при выбранной рамке — перейти к правке названия.
  useEffect(() => {
    const down = (event: KeyboardEvent) => {
      const tag = (event.target as HTMLElement).tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (event.key === "Enter" && selected >= 0) { event.preventDefault(); focusLabel(); }
    };
    window.addEventListener("keydown", down);
    return () => window.removeEventListener("keydown", down);
  }, [selected]);

  // Пробел с мышью — сдвиг кадра, как в графических редакторах. F или 0 —
  // вписать кадр целиком.
  useEffect(() => {
    const isTyping = (event: KeyboardEvent) => {
      const tag = (event.target as HTMLElement).tagName;
      return tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA";
    };
    const down = (event: KeyboardEvent) => {
      if (isTyping(event)) return;
      if (event.code === "Space") { event.preventDefault(); setSpaceHeld(true); }
      if (event.key === "f" || event.key === "F" || event.key === "0") fit();
    };
    const up = (event: KeyboardEvent) => { if (event.code === "Space") setSpaceHeld(false); };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keyup", up); };
  }, [fit]);

  // Колесо — увеличение вокруг курсора: точка кадра под курсором остаётся на
  // месте. Слушатель вешается вручную, а не через onWheel: React делает его
  // пассивным, и прокрутка страницы не отменялась бы.
  useEffect(() => {
    const node = areaRef.current;
    if (!node) return;
    const wheel = (event: WheelEvent) => {
      event.preventDefault();
      const rect = node.getBoundingClientRect();
      const sx = event.clientX - rect.left;
      const sy = event.clientY - rect.top;
      setView((current) => {
        const factor = event.deltaY < 0 ? WHEEL_STEP : 1 / WHEEL_STEP;
        const scale = clamp(current.scale * factor, fitScale, Math.max(fitScale, MAX_SCALE));
        const k = scale / current.scale;
        return { scale, x: sx - (sx - current.x) * k, y: sy - (sy - current.y) * k };
      });
    };
    node.addEventListener("wheel", wheel, { passive: false });
    return () => node.removeEventListener("wheel", wheel);
  }, [fitScale]);

  const localPoint = (event: React.PointerEvent) => {
    const rect = areaRef.current!.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  };

  /** Что под курсором: ручка или тело выбранной рамки, иначе тело любой. */
  const hitTest = (sx: number, sy: number): { index: number; edges: Edges } | null => {
    if (selected >= 0 && boxes[selected]) {
      const r = toScreen(boxes[selected].bbox);
      const edges = edgesAt(r, sx, sy);
      if (edges) return { index: selected, edges };
    }
    // Из перекрывающихся берётся самая маленькая: крупную рамку проще
    // ухватить за свободный край, а мелкая внутри неё иначе недоступна.
    let best = -1;
    let bestArea = Infinity;
    boxes.forEach((box, index) => {
      const r = toScreen(box.bbox);
      if (sx >= r.x && sx <= r.x + r.w && sy >= r.y && sy <= r.y + r.h && r.w * r.h < bestArea) {
        best = index;
        bestArea = r.w * r.h;
      }
    });
    return best >= 0 ? { index: best, edges: MOVE } : null;
  };

  const startDrag = (next: Drag) => { dragRef.current = next; setDrag(next); };

  const handleDown = (event: React.PointerEvent<HTMLDivElement>) => {
    // Набранное название применяется до того, как щелчок сменит выбор.
    commitLabel();
    event.currentTarget.setPointerCapture(event.pointerId);
    const { x, y } = localPoint(event);
    // Средняя кнопка или пробел — сдвиг кадра.
    if (event.button === 1 || spaceHeld) {
      event.preventDefault();
      startDrag({ kind: "pan", startX: x, startY: y, view });
      return;
    }
    if (event.button !== 0) return;
    const hit = hitTest(x, y);
    if (hit) {
      if (hit.index !== selected) onSelect(hit.index);
      startDrag({ kind: "edit", index: hit.index, edges: hit.edges, startX: x, startY: y,
        bbox: [...boxes[hit.index].bbox] as Bbox, moved: false });
      return;
    }
    startDrag({ kind: "draw", startX: x, startY: y, nowX: x, nowY: y });
  };

  const handleMove = (event: React.PointerEvent) => {
    const { x, y } = localPoint(event);
    const current = dragRef.current;
    if (!current) {
      setCursor(cursorFor(spaceHeld ? null : hitTest(x, y), spaceHeld));
      return;
    }
    if (current.kind === "pan") {
      setView({ ...current.view, x: current.view.x + x - current.startX, y: current.view.y + y - current.startY });
      return;
    }
    if (current.kind === "draw") {
      startDrag({ ...current, nowX: x, nowY: y });
      return;
    }
    const dx = (x - current.startX) / view.scale;
    const dy = (y - current.startY) / view.scale;
    if (!current.moved && Math.hypot(x - current.startX, y - current.startY) < 3) return;
    dragRef.current = { ...current, moved: true };
    setDraft({ index: current.index, bbox: applyEdit(current.bbox, current.edges, dx, dy, width, height) });
  };

  const handleUp = (event: React.PointerEvent) => {
    const current = dragRef.current;
    dragRef.current = null;
    setDrag(null);
    if (!current) return;

    if (current.kind === "edit") {
      if (current.moved && draft) onChange(current.index, draft.bbox);
      setDraft(null);
      return;
    }
    if (current.kind !== "draw") return;

    const { x, y } = localPoint(event);
    const w = Math.abs(x - current.startX);
    const h = Math.abs(y - current.startY);
    if (w < MIN_BOX_SIDE || h < MIN_BOX_SIDE) {
      onSelect(-1); // щелчок по пустому месту снимает выделение
      return;
    }
    const a = toImage(Math.min(x, current.startX), Math.min(y, current.startY));
    const b = toImage(Math.max(x, current.startX), Math.max(y, current.startY));
    const x0 = clamp(a.x, 0, width);
    const y0 = clamp(a.y, 0, height);
    const x1 = clamp(b.x, 0, width);
    const y1 = clamp(b.y, 0, height);
    if (x1 - x0 < 1 || y1 - y0 < 1) return;
    onAdd([Math.round(x0), Math.round(y0), Math.round(x1 - x0), Math.round(y1 - y0)]);
  };

  const handleDoubleClick = (event: React.MouseEvent) => {
    const rect = areaRef.current!.getBoundingClientRect();
    const hit = hitTest(event.clientX - rect.left, event.clientY - rect.top);
    if (!hit) return;
    if (hit.index !== selected) onSelect(hit.index);
    focusLabel();
  };

  const zoomPercent = Math.round(view.scale * 100);

  // Панель выбранной рамки — под ней, а если снизу не хватает места, над ней;
  // по горизонтали не выходит за область. Пока рамку тянут, панель скрыта:
  // она ездила бы за курсором и закрывала кадр.
  let panel: { left: number; top: number } | null = null;
  if (selected >= 0 && boxes[selected] && !drag && area.w) {
    const r = toScreen(boxes[selected].bbox);
    const below = r.y + r.h + PANEL_GAP;
    const top = below + PANEL_HEIGHT <= area.h ? below : Math.max(0, r.y - PANEL_GAP - PANEL_HEIGHT - 16);
    panel = { left: clamp(r.x, 0, Math.max(0, area.w - PANEL_WIDTH)), top };
  }

  return (
    <div className={classes.wrap}>
      <div className={classes.viewport}>
      <div
        ref={areaRef}
        className={classes.area}
        style={{ cursor: drag?.kind === "pan" ? "grabbing" : cursor }}
        onPointerDown={handleDown}
        onPointerMove={handleMove}
        onPointerUp={handleUp}
        onPointerCancel={handleUp}
        onDoubleClick={handleDoubleClick}
        onAuxClick={(event) => event.preventDefault()}
      >
        {/* eslint-disable-next-line @next/next/no-img-element -- кадр из API, не статика: next/image здесь не подходит */}
        <img
          // key=src — новый элемент на каждый кадр: иначе браузер держит на
          // экране старую картинку, пока не загрузится новая, и та видна
          // вперемешку с уже обновившимися рамками.
          key={src}
          src={src}
          alt="Размечаемый кадр"
          className={classes.image}
          draggable={false}
          onLoad={() => setLoadedSrc(src)}
          style={{
            width: width * view.scale,
            height: height * view.scale,
            transform: `translate(${view.x}px, ${view.y}px)`,
            opacity: ready ? 1 : 0,
          }}
        />
        <canvas ref={canvasRef} className={classes.overlay} style={{ width: area.w, height: area.h }} />
        {!ready && (
          <div className={classes.loading}>
            <Loader size="sm" />
          </div>
        )}
      </div>
      {panel && (
        <Paper
          shadow="sm"
          withBorder
          p={6}
          className={classes.panel}
          style={{ left: panel.left, top: panel.top, width: PANEL_WIDTH }}
        >
          <Stack gap={6}>
            <Autocomplete
              ref={labelRef}
              size="xs"
              label={`Название логотипа, рамка ${selected + 1}`}
              placeholder="например, Geico"
              value={labelDraft}
              onChange={editLabel}
              data={labelOptions}
              onBlur={commitLabel}
              onOptionSubmit={(value) => {
                pendingRef.current = { index: selected, name: value };
                commitLabel();
              }}
              onKeyDown={(event) => {
                if (event.key === "Enter") { commitLabel(); event.currentTarget.blur(); }
                if (event.key === "Escape") {
                  pendingRef.current = null;
                  setLabelDraft(selectedName);
                  event.currentTarget.blur();
                }
              }}
            />
            <Group gap={6} justify="space-between" wrap="nowrap">
              <Button
                size="compact-xs"
                disabled={!labelDraft.trim() || labelDraft.trim() === selectedName}
                onClick={commitLabel}
              >
                Сохранить название
              </Button>
              <Tooltip label="Убрать эту рамку с кадра (клавиша Delete)">
                <Button size="compact-xs" variant="outline" color="red" onClick={() => onDelete(selected)}>
                  Удалить рамку
                </Button>
              </Tooltip>
            </Group>
          </Stack>
        </Paper>
      )}
      </div>
      <div className={classes.hud}>
        {zoomPercent}% · колесо — увеличение · пробел или средняя кнопка — сдвиг · F — целиком
      </div>
    </div>
  );
}

/** Восемь ручек: углы и середины сторон. */
function handlePoints(r: { x: number; y: number; w: number; h: number }): [number, number][] {
  const cx = r.x + r.w / 2;
  const cy = r.y + r.h / 2;
  return [
    [r.x, r.y], [cx, r.y], [r.x + r.w, r.y],
    [r.x, cy], [r.x + r.w, cy],
    [r.x, r.y + r.h], [cx, r.y + r.h], [r.x + r.w, r.y + r.h],
  ];
}

/** Ручка или сторона выбранной рамки под курсором; внутри рамки — перемещение. */
function edgesAt(r: { x: number; y: number; w: number; h: number }, sx: number, sy: number): Edges | null {
  const near = (a: number, b: number) => Math.abs(a - b) <= HANDLE_HIT;
  const inX = sx >= r.x - HANDLE_HIT && sx <= r.x + r.w + HANDLE_HIT;
  const inY = sy >= r.y - HANDLE_HIT && sy <= r.y + r.h + HANDLE_HIT;
  if (!inX || !inY) return null;
  const left = near(sx, r.x);
  const right = !left && near(sx, r.x + r.w);
  const top = near(sy, r.y);
  const bottom = !top && near(sy, r.y + r.h);
  if (left || right || top || bottom) return { left, top, right, bottom };
  if (sx > r.x && sx < r.x + r.w && sy > r.y && sy < r.y + r.h) return MOVE;
  return null;
}

/** Сдвиг сторон рамки на dx, dy пикселей кадра, в пределах кадра. */
function applyEdit(bbox: Bbox, edges: Edges, dx: number, dy: number, width: number, height: number): Bbox {
  const [x, y, w, h] = bbox;
  if (edges === MOVE) {
    const nx = clamp(x + dx, 0, width - w);
    const ny = clamp(y + dy, 0, height - h);
    return [Math.round(nx), Math.round(ny), w, h];
  }
  let x0 = x;
  let y0 = y;
  let x1 = x + w;
  let y1 = y + h;
  if (edges.left) x0 = clamp(x + dx, 0, x1 - 1);
  if (edges.right) x1 = clamp(x + w + dx, x0 + 1, width);
  if (edges.top) y0 = clamp(y + dy, 0, y1 - 1);
  if (edges.bottom) y1 = clamp(y + h + dy, y0 + 1, height);
  return [Math.round(x0), Math.round(y0), Math.round(x1 - x0), Math.round(y1 - y0)];
}

function cursorFor(hit: { edges: Edges } | null, panning: boolean): string {
  if (panning) return "grab";
  if (!hit) return "crosshair";
  const { left, right, top, bottom } = hit.edges;
  if (left && top && right && bottom) return "move";
  if ((left && top) || (right && bottom)) return "nwse-resize";
  if ((right && top) || (left && bottom)) return "nesw-resize";
  if (left || right) return "ew-resize";
  return "ns-resize";
}
