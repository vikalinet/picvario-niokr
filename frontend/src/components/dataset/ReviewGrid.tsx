"use client";

// Сетка миниатюр для действий над многими фото сразу. Две страницы на ней:
//
// «Проверка без логотипа» — сортировка (этап 1) кладёт сюда фото, где
// логотипа, по её мнению, нет; оператор подтверждает одним действием на всё
// выделенное, а не клавишей X на каждом кадре. Подтверждённые можно убрать в
// корзину.
//
// «Корзина» — вернуть или удалить навсегда. Удаление в два шага, потому что
// фото «логотипа нет» сами по себе полезны: в выгрузке они идут фоном и учат
// детектор не срабатывать на пустом месте.
//
// Выделение — щелчком, диапазон — щелчком с Shift.

import {
  Alert,
  Badge,
  Button,
  Card,
  Checkbox,
  Group,
  Modal,
  SegmentedControl,
  SimpleGrid,
  Stack,
  Text,
  Title,
  Tooltip,
  UnstyledButton,
} from "@mantine/core";
import { notifications } from "@mantine/notifications";
import { useRouter } from "next/navigation";
import { useMemo, useRef, useState } from "react";

import { formatNumber } from "@/lib/api";
import { type ListingItem, datasetApi } from "@/lib/dataset";

import { type Filter, inFilter, useDataset } from "./DatasetContext";
import classes from "./ReviewGrid.module.css";

// Сколько миниатюр показывать за раз: тысяча картинок на одной странице
// грузилась бы долго и мешала бы прокрутке.
const PAGE = 60;

type Variant = "review" | "trash";

const GROUPS: Record<Variant, { value: Filter; label: string }[]> = {
  review: [
    { value: "no_logo_check", label: "Сортировка: логотипа нет" },
    { value: "unsorted", label: "Не рассортировано" },
    { value: "to_mark", label: "Сортировка: логотип есть" },
    { value: "rejected", label: "Подтверждено: логотипа нет" },
  ],
  trash: [{ value: "trash", label: "В корзине" }],
};

const TEXT: Record<Variant, { title: string; intro: string; empty: string }> = {
  review: {
    title: "Проверка «без логотипа»",
    intro: "Выделите фото, где логотипа действительно нет, и отметьте их одним действием. "
      + "Где логотип есть — откройте фото в разметке. Подтверждённые «логотипа нет» можно убрать в корзину.",
    empty: "В этой группе фото нет.",
  },
  trash: {
    title: "Корзина",
    intro: "Фото здесь не участвуют ни в сводке, ни в выгрузке. Их можно вернуть или удалить навсегда — "
      + "вместе с файлами. Удалённую картинку повторная загрузка не вернёт.",
    empty: "Корзина пуста.",
  },
};

type Confirm = { keys: string[] | null; count: number } | null;

export function ReviewGrid({ variant = "review" }: { variant?: Variant }) {
  const { items, notifySaved, requestOpen } = useDataset();
  const router = useRouter();
  const [group, setGroup] = useState<Filter>(GROUPS[variant][0].value);
  const [shown, setShown] = useState(PAGE);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);
  const [confirm, setConfirm] = useState<Confirm>(null);
  // Последний щелчок — начало диапазона для Shift.
  const anchor = useRef<number | null>(null);

  const visible = useMemo(() => items.filter((item) => inFilter(item, group)), [items, group]);
  const page = visible.slice(0, shown);
  // Выделение действует только на видимое: кадр, ушедший из группы (его
  // разметили в другой вкладке), не должен попасть под массовое действие.
  const chosen = page.filter((item) => selected.has(item.key));

  const toggle = (index: number, withShift: boolean) => {
    const next = new Set(selected);
    if (withShift && anchor.current !== null) {
      const [from, to] = [Math.min(anchor.current, index), Math.max(anchor.current, index)];
      const turnOn = !selected.has(page[index].key);
      for (const item of page.slice(from, to + 1)) {
        if (turnOn) next.add(item.key); else next.delete(item.key);
      }
    } else if (next.has(page[index].key)) {
      next.delete(page[index].key);
    } else {
      next.add(page[index].key);
    }
    anchor.current = index;
    setSelected(next);
  };

  /** Выполнить действие над выделенным и сообщить итог. */
  const run = async (title: string, action: () => Promise<{ done: number; skipped?: number }>) => {
    setBusy(true);
    try {
      const { done, skipped = 0 } = await action();
      setSelected(new Set());
      anchor.current = null;
      notifications.show({
        title,
        message: `${formatNumber(done)} фото` + (skipped ? `, пропущено ${formatNumber(skipped)}` : ""),
        color: skipped ? "orange" : "brand",
      });
      notifySaved();
    } catch (error) {
      notifications.show({ title: "Не получилось", message: (error as Error).message, color: "red" });
    } finally {
      setBusy(false);
    }
  };

  const keys = () => chosen.map((item) => item.key);

  const rejectChosen = () => run("Отмечено: логотипа нет", async () => {
    const result = await datasetApi.bulkReject(keys());
    return { done: result.rejected.length, skipped: result.skipped.length };
  });
  const trashChosen = () => run("Убрано в корзину", async () => {
    const result = await datasetApi.trash(keys());
    return { done: result.trashed.length, skipped: result.skipped.length };
  });
  const restoreChosen = () => run("Возвращено из корзины", async () => {
    const result = await datasetApi.restore(keys());
    return { done: result.restored.length };
  });
  const purge = async () => {
    const target = confirm;
    setConfirm(null);
    if (!target) return;
    await run("Удалено навсегда", async () => {
      const result = await datasetApi.purge(target.keys);
      return { done: result.deleted.length };
    });
  };

  const openInEditor = (item: ListingItem) => {
    requestOpen(item.key);
    router.push("/dataset/annotate");
  };

  const text = TEXT[variant];
  const groups = GROUPS[variant];
  const count = (filter: Filter) => items.filter((item) => inFilter(item, filter)).length;

  return (
    <Stack gap="md">
      <Group justify="space-between" align="flex-end">
        <div>
          <Title order={3}>{text.title}</Title>
          <Text size="sm" c="dimmed" maw={760}>{text.intro} Щелчок выделяет, щелчок с Shift — диапазон.</Text>
        </div>
        {groups.length > 1 && (
          <SegmentedControl
            size="xs"
            value={group}
            onChange={(value) => { setGroup(value as Filter); setShown(PAGE); setSelected(new Set()); }}
            data={groups.map((item) => ({ value: item.value, label: `${item.label} (${formatNumber(count(item.value))})` }))}
          />
        )}
      </Group>

      {group === "to_mark" && (
        <Alert color="gray" variant="light">
          Здесь фото, где сортировка нашла логотип. Отмечать их «логотипа нет» стоит, только если она ошиблась.
        </Alert>
      )}
      {group === "rejected" && (
        <Alert color="gray" variant="light">
          Эти фото идут в выгрузку фоном — примерами, где логотипа нет, а это тоже учит детектор.
          В корзину стоит убирать то, что для обучения бесполезно: дубли, брак, посторонние снимки.
        </Alert>
      )}

      <Card withBorder padding="sm" className={classes.toolbar}>
        <Group justify="space-between">
          <Group gap="xs">
            <Button size="xs" variant="default" onClick={() => setSelected(new Set(page.map((item) => item.key)))}
              disabled={!page.length}>
              Выделить все на странице ({formatNumber(page.length)})
            </Button>
            <Button size="xs" variant="subtle" color="gray" onClick={() => setSelected(new Set())}
              disabled={!chosen.length}>
              Снять выделение
            </Button>
          </Group>
          <Group gap="xs">
            {variant === "review" && group !== "rejected" && (
              <Button size="xs" color="orange" loading={busy} disabled={!chosen.length} onClick={() => void rejectChosen()}>
                Логотипа нет — {formatNumber(chosen.length)} фото
              </Button>
            )}
            {variant === "review" && group === "rejected" && (
              <Button size="xs" color="red" variant="light" loading={busy} disabled={!chosen.length}
                onClick={() => void trashChosen()}>
                В корзину — {formatNumber(chosen.length)} фото
              </Button>
            )}
            {variant === "trash" && (
              <>
                <Button size="xs" variant="default" loading={busy} disabled={!chosen.length}
                  onClick={() => void restoreChosen()}>
                  Вернуть — {formatNumber(chosen.length)}
                </Button>
                <Button size="xs" color="red" variant="light" disabled={!chosen.length || busy}
                  onClick={() => setConfirm({ keys: keys(), count: chosen.length })}>
                  Удалить навсегда — {formatNumber(chosen.length)}
                </Button>
                <Button size="xs" color="red" disabled={!visible.length || busy}
                  onClick={() => setConfirm({ keys: null, count: visible.length })}>
                  Очистить корзину ({formatNumber(visible.length)})
                </Button>
              </>
            )}
          </Group>
        </Group>
      </Card>

      {!visible.length && <Text c="dimmed" ta="center" py="xl">{text.empty}</Text>}

      <SimpleGrid cols={{ base: 2, sm: 3, md: 4, lg: 6 }} spacing="sm">
        {page.map((item, index) => {
          const isChosen = selected.has(item.key);
          return (
            <Card key={item.key} withBorder padding={0} className={classes.card} data-chosen={isChosen || undefined}>
              <UnstyledButton
                className={classes.thumbButton}
                onClick={(event) => toggle(index, event.shiftKey)}
                aria-pressed={isChosen}
                aria-label={`Выделить ${item.name}`}
              >
                {/* eslint-disable-next-line @next/next/no-img-element -- миниатюра из API, не статика */}
                <img src={datasetApi.thumbUrl(item.key)} alt={item.name} loading="lazy" className={classes.thumb} />
                <Checkbox checked={isChosen} readOnly tabIndex={-1} className={classes.check} aria-hidden />
                {item.auto_score !== null && (
                  <Tooltip label="Логотипность лучшей области по оценке сортировки">
                    <Badge size="xs" variant="filled" color="dark" className={classes.score}>
                      {item.auto_score.toFixed(3)}
                    </Badge>
                  </Tooltip>
                )}
              </UnstyledButton>
              <Group justify="space-between" gap={4} px={6} py={4} wrap="nowrap">
                <Text size="xs" truncate title={item.name}>{item.name}</Text>
                {variant === "review" && (
                  <Button size="compact-xs" variant="subtle" onClick={() => openInEditor(item)}>
                    в разметку
                  </Button>
                )}
              </Group>
            </Card>
          );
        })}
      </SimpleGrid>

      {shown < visible.length && (
        <Group justify="center">
          <Button variant="default" onClick={() => setShown((value) => value + PAGE)}>
            Показать ещё ({formatNumber(Math.min(PAGE, visible.length - shown))} из {formatNumber(visible.length - shown)})
          </Button>
        </Group>
      )}

      <Modal opened={confirm !== null} onClose={() => setConfirm(null)} title="Удалить навсегда?" centered>
        <Stack gap="md">
          <Text size="sm">
            {confirm?.keys === null ? "Вся корзина" : "Выделенные фото"} — {formatNumber(confirm?.count ?? 0)} шт. —
            будут удалены вместе с файлами. Вернуть их будет нельзя, и повторная загрузка тех же файлов
            будет отклонена.
          </Text>
          <Group justify="flex-end">
            <Button variant="default" onClick={() => setConfirm(null)}>Отмена</Button>
            <Button color="red" onClick={() => void purge()}>Удалить навсегда</Button>
          </Group>
        </Stack>
      </Modal>
    </Stack>
  );
}
