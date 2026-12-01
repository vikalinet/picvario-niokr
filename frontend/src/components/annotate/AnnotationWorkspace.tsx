"use client";

// Полуавтоматическая разметка: при открытии неразмеченного кадра конвейер сам
// ставит рамки, оператор удаляет лишнее, поправляет, дорисовывает и сохраняет.
// Каждое сохранение сервер сравнивает с показанной подсказкой и пишет в журнал
// правок — отсюда «доля рамок без правки» на панели прогресса.

import {
  ActionIcon,
  Anchor,
  Badge,
  Box as MantineBox,
  Button,
  Card,
  Group,
  Kbd,
  Loader,
  ScrollArea,
  SegmentedControl,
  Select,
  Stack,
  Table,
  Text,
  TextInput,
  Title,
  Tooltip,
} from "@mantine/core";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { type Filter, inFilter, useDataset } from "@/components/dataset/DatasetContext";
import {
  type AnnotationStatus,
  type Bbox,
  type Box,
  type ListingItem,
  type SuggestMode,
  GENERIC_CLASS,
  SUGGEST_MODES,
  datasetApi,
} from "@/lib/dataset";

const MODE_STORAGE_KEY = "logos.suggestMode";

import { BoxCanvas } from "./BoxCanvas";
import classes from "./AnnotationWorkspace.module.css";

// Группы списка (DatasetContext.inFilter). Первые три — неразмеченные фото по
// итогу автоматической сортировки (этап 1): второй этап идёт с «с логотипом»,
// а «без логотипа» удобнее проверять сеткой на отдельной странице.

interface Current {
  key: string;
  name: string;
  width: number;
  height: number;
}

const STATUS_COLOR: Record<AnnotationStatus, string> = {
  pending: "gray",
  annotated: "teal",
  rejected: "orange",
};

export function AnnotationWorkspace() {
  const { listingVersion, licences, notifySaved: onSaved, pendingOpen, requestOpen } = useDataset();
  const [items, setItems] = useState<ListingItem[]>([]);
  const [filter, setFilter] = useState<Filter>("to_mark");
  const [current, setCurrent] = useState<Current | null>(null);
  const [boxes, setBoxes] = useState<Box[]>([]);
  const [selected, setSelected] = useState(-1);
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ text: string; kind?: "ok" | "err" }>({ text: "" });
  const [label, setLabel] = useState(GENERIC_CLASS);
  // Ключ открытого кадра — для проверки, не ушёл ли оператор с кадра, пока
  // шёл запрос подсказки.
  const currentKey = useRef<string | null>(null);

  const visible = useMemo(
    () => items.filter((item) => inFilter(item, filter)),
    [items, filter],
  );

  // Режим подсказок выбирает разметчик; запоминается в браузере между
  // сеансами. Хранилище браузера бывает недоступно — тогда просто «Полнота».
  const [mode, setMode] = useState<SuggestMode>(() => {
    try {
      const saved = window.localStorage.getItem(MODE_STORAGE_KEY);
      if (SUGGEST_MODES.some((item) => item.value === saved)) return saved as SuggestMode;
    } catch { /* недоступно — по умолчанию */ }
    return "recall";
  });
  const modeRef = useRef(mode);
  useEffect(() => {
    modeRef.current = mode;
    try { window.localStorage.setItem(MODE_STORAGE_KEY, mode); } catch { /* не сохраним — не беда */ }
  }, [mode]);

  // replace — заменить рамки подсказкой, а не добавить к ним: при смене режима
  // на нетронутом кадре.
  const suggest = useCallback(async (automatic: boolean, replace = false) => {
    const key = currentKey.current;
    if (!key) return;
    setBusy(true);
    setMessage({ text: "конвейер ищет логотипы…" });
    try {
      const payload = await datasetApi.suggest(key, modeRef.current);
      if (currentKey.current !== key) return;
      const suggested = payload.proposals.map((p) => ({ bbox: p.bbox, class_name: p.class_name || GENERIC_CLASS }));
      setBoxes((previous) => (replace ? suggested : [...previous, ...suggested]));
      if (replace) setSelected(-1);
      // Автоподсказка — ещё не правка: уйти с кадра без вопроса можно,
      // пока оператор ничего не тронул.
      setDirty(!automatic);
      // Названия по похожим рамкам — догадка: разметчик должен знать, что их проверить.
      const named = payload.proposals.filter((p) => p.name_source === "разметка").length;
      setMessage({
        text: payload.proposals.length
          ? `предложено рамок: ${payload.proposals.length}${
              named ? `, из них ${named} названы по похожим — проверьте названия` : ""
            } — поправьте и сохраните`
          : "конвейер ничего не нашёл — нарисуйте рамки или отметьте «логотипа нет»",
      });
    } catch (error) {
      setMessage({ text: `подсказка не получилась: ${(error as Error).message}`, kind: "err" });
    } finally {
      setBusy(false);
    }
  }, []);

  // Принимает сам элемент списка, а не ключ: так открытие не зависит от
  // состояния списка и годится сразу после его загрузки, когда состояние ещё
  // не обновилось.
  const open = useCallback(async (item: ListingItem, force = false) => {
    if (!force && dirty && !window.confirm("Правки не сохранены. Перейти к другому кадру?")) return;
    const { key } = item;
    setBusy(true);
    setMessage({ text: "" });
    try {
      const record = await datasetApi.record(key);
      currentKey.current = key;
      setCurrent({ key, name: item.name, width: record.width, height: record.height });
      setBoxes(record.boxes.map((box) => ({ bbox: [...box.bbox] as Bbox, class_name: box.class_name })));
      setSelected(-1);
      setDirty(false);
      if (record.status !== "pending") {
        setMessage({ text: record.status === "rejected" ? "отмечен: логотипа нет" : "сохранён ранее", kind: "ok" });
      }
      setBusy(false);
      if (!record.saved && !record.boxes.length) await suggest(true);
    } catch (error) {
      setMessage({ text: `не удалось открыть: ${(error as Error).message}`, kind: "err" });
      setBusy(false);
    }
  }, [dirty, suggest]);

  // Последние open и фильтр — для обработчика загрузки списка: сам список
  // перечитывается только при пополнении набора, а не при каждой правке.
  const openRef = useRef(open);
  const filterRef = useRef(filter);
  useEffect(() => { openRef.current = open; }, [open]);
  useEffect(() => { filterRef.current = filter; }, [filter]);

  // Кадр, о котором попросила другая страница (сетка проверки). Читается
  // через ref: запрос живёт до первой загрузки списка и после неё снимается.
  const pendingRef = useRef(pendingOpen);
  useEffect(() => { pendingRef.current = pendingOpen; }, [pendingOpen]);

  // Список перечитывается при каждом пополнении набора; если кадр ещё не
  // открыт — открывается запрошенный или первый подходящий под фильтр.
  useEffect(() => {
    let cancelled = false;
    datasetApi.images()
      .then(({ images }) => {
        if (cancelled) return;
        setItems(images);
        const requested = pendingRef.current && images.find((item) => item.key === pendingRef.current);
        if (requested) {
          requestOpen(null);
          // Запрошенный кадр может не входить в текущую группу — показываем все.
          if (!inFilter(requested, filterRef.current)) setFilter("all");
          void openRef.current(requested, true);
          return;
        }
        if (!currentKey.current) {
          const first = images.find((item) => inFilter(item, filterRef.current));
          if (first) void openRef.current(first, true);
        }
      })
      .catch((error) => setMessage({ text: `список не получен: ${(error as Error).message}`, kind: "err" }));
    return () => { cancelled = true; };
  }, [listingVersion, requestOpen]);

  const step = useCallback((offset: number, list = visible) => {
    if (!list.length) return;
    const index = current ? list.findIndex((item) => item.key === current.key) : -1;
    const next = list[Math.min(list.length - 1, Math.max(0, index + offset))];
    if (next && next.key !== current?.key) void open(next);
  }, [current, open, visible]);

  // Любой кадр — в корзину: загружен по ошибке (не тот файл, не то право).
  // Вернуть или удалить навсегда — в разделе «Корзина».
  const removeCurrent = useCallback(async () => {
    if (!current) return;
    if (!window.confirm("Убрать этот кадр в корзину? Вернуть можно из раздела «Корзина».")) return;
    const list = visible;
    const index = list.findIndex((item) => item.key === current.key);
    const next = list[index + 1] ?? list[index - 1];
    setBusy(true);
    try {
      await datasetApi.remove([current.key]);
      setItems((previous) => previous.filter((item) => item.key !== current.key));
      onSaved();
      setDirty(false);
      if (next && next.key !== current.key) void open(next, true);
      setMessage({ text: "кадр убран в корзину", kind: "ok" });
    } catch (error) {
      setMessage({ text: `не удалось убрать: ${(error as Error).message}`, kind: "err" });
    } finally {
      setBusy(false);
    }
  }, [current, visible, onSaved, open]);

  const save = useCallback(async (status: "annotated" | "rejected") => {
    if (!current) return;
    const toSave = status === "rejected" ? [] : boxes;
    if (status === "annotated" && !toSave.length) {
      setMessage({ text: "ни одной рамки — нарисуйте или отметьте «логотипа нет»", kind: "err" });
      return;
    }
    setBusy(true);
    try {
      const record = await datasetApi.save(current.key, status, toSave);
      const updated = items.map((item) =>
        item.key === current.key ? { ...item, status: record.status, box_count: record.boxes.length } : item);
      setItems(updated);
      setDirty(false);
      setMessage({ text: status === "rejected" ? "отмечено: логотипа нет" : "сохранено", kind: "ok" });
      onSaved();
      // К следующему кадру того же фильтра. Список берётся уже обновлённый:
      // в фильтре «не размечено» только что сохранённый кадр из него выпал.
      const list = updated.filter((item) => inFilter(item, filter));
      const stillListed = list.findIndex((item) => item.key === current.key);
      const position = visible.findIndex((item) => item.key === current.key);
      const next = list[stillListed >= 0 ? stillListed + 1 : Math.max(position, 0)];
      if (next && next.key !== current.key) void open(next, true);
    } catch (error) {
      setMessage({ text: `не сохранилось: ${(error as Error).message}`, kind: "err" });
    } finally {
      setBusy(false);
    }
  }, [boxes, current, filter, items, onSaved, open, visible]);

  // Смена режима действует на следующие подсказки. Если на открытом кадре ещё
  // ничего не трогали и он не сохранён, подсказка сразу пересчитывается в
  // новом режиме — иначе разница была бы видна только на следующем кадре.
  const changeMode = (value: SuggestMode) => {
    setMode(value);
    modeRef.current = value;
    const status = items.find((item) => item.key === current?.key)?.status;
    if (current && !dirty && status === "pending") void suggest(true, true);
  };

  const removeBox = useCallback((index: number) => {
    setBoxes((previous) => previous.filter((_, i) => i !== index));
    setSelected(-1);
    setDirty(true);
  }, []);

  const changeBox = useCallback((index: number, bbox: Bbox) => {
    setBoxes((previous) => previous.map((box, i) => (i === index ? { ...box, bbox } : box)));
    setDirty(true);
  }, []);

  // Названия, встречавшиеся за сеанс, — подсказки в поле названия рамки:
  // один и тот же бренд не должен расходиться в написании от кадра к кадру.
  const [usedNames, setUsedNames] = useState<string[]>([]);
  const remember = useCallback((name: string) => {
    setUsedNames((previous) => (previous.includes(name) ? previous : [...previous, name]));
  }, []);

  // Названия из всей разметки, а не только из сеанса: разметчик, открывший
  // набор назавтра или впервые, получает то же написание, что уже в базе.
  useEffect(() => {
    let cancelled = false;
    datasetApi.brands()
      .then((names) => {
        if (!cancelled) setUsedNames((previous) => [...new Set([...previous, ...names.map((n) => n.название)])]);
      })
      .catch(() => undefined);
    return () => { cancelled = true; };
  }, []);

  const renameBox = useCallback((index: number, name: string) => {
    setBoxes((previous) => previous.map((box, i) => (i === index ? { ...box, class_name: name } : box)));
    remember(name);
    setDirty(true);
  }, [remember]);

  const labelOptions = useMemo(
    () => [...new Set([GENERIC_CLASS, ...usedNames, ...boxes.map((box) => box.class_name)])].sort(),
    [boxes, usedNames],
  );

  // Стрелки — точная подгонка выбранной рамки: пиксель кадра, с Shift — десять.
  // Мышью при малом увеличении на пиксель не попасть.
  const nudge = useCallback((dx: number, dy: number) => {
    if (selected < 0 || !current) return;
    setBoxes((previous) => previous.map((box, i) => {
      if (i !== selected) return box;
      const [x, y, w, h] = box.bbox;
      const nx = Math.min(Math.max(0, x + dx), current.width - w);
      const ny = Math.min(Math.max(0, y + dy), current.height - h);
      return { ...box, bbox: [nx, ny, w, h] as Bbox };
    }));
    setDirty(true);
  }, [current, selected]);

  // Клавиши — как на прежней странице разметки: руки остаются на клавиатуре.
  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      const tag = (event.target as HTMLElement).tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      const arrows: Record<string, [number, number]> = {
        arrowleft: [-1, 0], arrowright: [1, 0], arrowup: [0, -1], arrowdown: [0, 1],
      };
      const arrow = arrows[event.key.toLowerCase()];
      if (arrow && selected >= 0) {
        event.preventDefault();
        const step = event.shiftKey ? 10 : 1;
        nudge(arrow[0] * step, arrow[1] * step);
        return;
      }
      switch (event.key.toLowerCase()) {
        case "s": event.preventDefault(); void save("annotated"); break;
        case "x": event.preventDefault(); void save("rejected"); break;
        case "a": event.preventDefault(); void suggest(false); break;
        case "j": event.preventDefault(); step(1); break;
        case "k": event.preventDefault(); step(-1); break;
        case "escape": setSelected(-1); break;
        case "delete":
        case "backspace":
          if (selected >= 0) { event.preventDefault(); removeBox(selected); }
          break;
        default: break;
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [nudge, removeBox, save, selected, step, suggest]);

  // Предупреждение при закрытии вкладки с несохранёнными правками.
  useEffect(() => {
    const handler = (event: BeforeUnloadEvent) => { if (dirty) event.preventDefault(); };
    window.addEventListener("beforeunload", handler);
    return () => window.removeEventListener("beforeunload", handler);
  }, [dirty]);

  const count = (group: Filter) => items.filter((item) => inFilter(item, group)).length;
  const currentItem = items.find((item) => item.key === current?.key);
  const licence = currentItem ? licences[currentItem.licence] : undefined;
  const counts = {
    annotated: items.filter((item) => item.status === "annotated").length,
    rejected: items.filter((item) => item.status === "rejected").length,
  };

  return (
    <div className={classes.layout}>
      <Card withBorder padding="sm" className={classes.side}>
        <Group justify="space-between" mb="xs">
          <Title order={4}>Кадры</Title>
          <Text size="xs" c="dimmed">{visible.length} шт.</Text>
        </Group>
        <Select
          size="xs"
          value={filter}
          onChange={(value) => value && setFilter(value as Filter)}
          allowDeselect={false}
          aria-label="Какие кадры показывать"
          data={[
            { group: "Не размечено — по итогу сортировки", items: [
              { value: "to_mark", label: `С логотипом — к разметке (${count("to_mark")})` },
              { value: "no_logo_check", label: `Без логотипа — проверить (${count("no_logo_check")})` },
              { value: "unsorted", label: `Ещё не рассортировано (${count("unsorted")})` },
            ] },
            { group: "Решено оператором", items: [
              { value: "annotated", label: `Размечено (${count("annotated")})` },
              { value: "rejected", label: `Логотипа нет (${count("rejected")})` },
              { value: "all", label: `Все (${items.length})` },
            ] },
          ]}
        />
        {filter === "no_logo_check" && (
          <Text size="xs" c="dimmed" mt={6}>
            Сортировка сочла, что логотипа здесь нет. Быстрее проверять сеткой — страница{" "}
            <Anchor component={Link} href="/dataset/review" size="xs">«Проверка без логотипа»</Anchor>;
            здесь — по одному: нет — <Kbd>X</Kbd>, есть — нарисуйте рамку и <Kbd>S</Kbd>.
          </Text>
        )}
        <ScrollArea.Autosize mah="62vh" mt="xs">
          <Stack gap={0}>
            {visible.map((item) => (
              <button
                key={item.key}
                type="button"
                className={classes.item}
                data-current={item.key === current?.key || undefined}
                onClick={() => void open(item)}
                title={item.name}
              >
                <span className={classes.dot} data-status={item.status} />
                <span className={classes.name}>{item.name}</span>
                {item.status === "pending" && item.auto_logo !== null && (
                  <Tooltip label={`Логотипность лучшей области: ${item.auto_score ?? "—"}`}>
                    <Badge size="xs" variant="light" color={item.auto_logo ? "brand" : "gray"}>
                      {item.auto_logo ? "лого?" : "нет?"}
                    </Badge>
                  </Tooltip>
                )}
                {item.box_count > 0 && <Text span size="xs" c="dimmed">{item.box_count}</Text>}
              </button>
            ))}
          </Stack>
        </ScrollArea.Autosize>
        <Text size="xs" c="dimmed" mt="xs">
          размечено {counts.annotated} · без логотипа {counts.rejected} · всего {items.length}
        </Text>
      </Card>

      <Card withBorder padding="sm">
        <Group justify="space-between" mb="xs" wrap="nowrap">
          <Group gap="xs" wrap="nowrap" miw={0}>
            <Title order={4} className={classes.title}>{current?.name ?? "Кадр не выбран"}</Title>
            {dirty && (
              <Tooltip label="Правки рамок и названий применены, но кадр ещё не сохранён — клавиша S или «Сохранить»">
                <Badge color="orange" variant="light" style={{ flex: "none" }}>не сохранено</Badge>
              </Tooltip>
            )}
          </Group>
          <Group gap="xs" wrap="nowrap">
            {busy && <Loader size="xs" />}
            <Text size="sm" c={message.kind === "err" ? "red" : message.kind === "ok" ? "teal" : "dimmed"}>
              {message.text}
            </Text>
          </Group>
        </Group>

        {!items.length && (
          <Text c="dimmed" py="xl" ta="center">
            Набор пуст — загрузите картинки на странице{" "}
            <Anchor component={Link} href="/dataset/upload">«Загрузка»</Anchor>.
          </Text>
        )}

        {current && (
          <>
            <Group gap="xs" mb="sm">
              <Button size="xs" onClick={() => void save("annotated")} disabled={busy}>Сохранить кадр <Kbd ml={6}>S</Kbd></Button>
              <Button size="xs" variant="default" onClick={() => void save("rejected")} disabled={busy}>
                Логотипа нет <Kbd ml={6}>X</Kbd>
              </Button>
              <Button size="xs" variant="subtle" onClick={() => void suggest(false)} disabled={busy}>
                Подсказать ещё раз
              </Button>
              <Button size="xs" variant="subtle" color="red" onClick={() => void removeCurrent()} disabled={busy}>
                Удалить кадр
              </Button>
              <Button
                size="xs"
                variant="subtle"
                color="gray"
                onClick={() => { setBoxes([]); setSelected(-1); setDirty(true); }}
                disabled={!boxes.length}
              >
                Убрать все рамки
              </Button>
              <TextInput
                size="xs"
                w={180}
                value={label}
                onChange={(event) => setLabel(event.currentTarget.value)}
                placeholder={GENERIC_CLASS}
                aria-label="Подпись новой рамки"
                leftSection={<Text size="xs" c="dimmed">подпись</Text>}
                leftSectionWidth={62}
              />
              <Group gap={6} wrap="nowrap" ml="auto">
                <Text size="xs" c="dimmed">подсказки:</Text>
                <SegmentedControl
                  size="xs"
                  value={mode}
                  onChange={(value) => changeMode(value as SuggestMode)}
                  disabled={busy}
                  data={SUGGEST_MODES.map((item) => ({
                    value: item.value,
                    label: (
                      <Tooltip label={item.hint} multiline w={280} openDelay={300}>
                        <span>{item.label}</span>
                      </Tooltip>
                    ),
                  }))}
                />
              </Group>
            </Group>

            <BoxCanvas
              src={datasetApi.fileUrl(current.key)}
              width={current.width}
              height={current.height}
              boxes={boxes}
              selected={selected}
              onSelect={setSelected}
              onChange={changeBox}
              onRename={renameBox}
              onDelete={removeBox}
              labelOptions={labelOptions}
              onAdd={(bbox) => {
                const name = label.trim() || GENERIC_CLASS;
                remember(name);
                setBoxes((previous) => [...previous, { bbox, class_name: name }]);
                setSelected(boxes.length);
                setDirty(true);
              }}
            />

            {boxes.length > 0 && (
              <Table mt="sm" highlightOnHover verticalSpacing={4} fz="sm">
                <Table.Tbody>
                  {boxes.map((box, index) => (
                    <Table.Tr
                      key={`${index}-${box.bbox.join(",")}`}
                      bg={index === selected ? "var(--mantine-color-brand-light)" : undefined}
                      onClick={() => setSelected(index)}
                      style={{ cursor: "pointer" }}
                    >
                      <Table.Td w={32}>{index + 1}</Table.Td>
                      <Table.Td>{box.class_name}</Table.Td>
                      <Table.Td c="dimmed" ff="monospace">{box.bbox.join(", ")}</Table.Td>
                      <Table.Td w={40}>
                        <Tooltip label="Удалить рамку (Delete)">
                          <ActionIcon
                            variant="subtle"
                            color="gray"
                            aria-label="Удалить рамку"
                            onClick={(event) => { event.stopPropagation(); removeBox(index); }}
                          >
                            ×
                          </ActionIcon>
                        </Tooltip>
                      </Table.Td>
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
            )}

            {currentItem && (
              <Group gap="xs" mt="sm">
                <Badge color={STATUS_COLOR[currentItem.status]} variant="light">
                  {currentItem.split === "отложенная" ? "отложено для замера" : "обучение"}
                </Badge>
                <Text size="xs" c="dimmed">
                  Право: {licence?.название ?? currentItem.licence}
                  {licence && !licence.поставка ? " — не для поставки" : ""}
                </Text>
              </Group>
            )}
          </>
        )}

        <MantineBox mt="md">
          <Text size="xs" c="dimmed">
            Клавиши: <Kbd>S</Kbd> сохранить и к следующему · <Kbd>X</Kbd> логотипа нет · <Kbd>A</Kbd> подсказать ещё раз ·{" "}
            <Kbd>J</Kbd>/<Kbd>K</Kbd> следующий и предыдущий · <Kbd>Delete</Kbd> удалить выбранную рамку ·{" "}
            <Kbd>Esc</Kbd> снять выделение · стрелки — сдвинуть рамку на пиксель, с <Kbd>Shift</Kbd> — на десять.
            Рамку рисуют мышью по пустому месту; выбранную тянут за середину или за ручки.
            Название логотипа — в панели под выбранной рамкой: двойной щелчок по рамке или <Kbd>Enter</Kbd>.
          </Text>
        </MantineBox>
      </Card>
    </div>
  );
}
