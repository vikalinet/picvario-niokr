"use client";

// Каркас раздела «Сбор набора»: шапка, боковое меню, полоса сортировки внизу.
// Пять страниц вместо одной длинной: загрузка, обзор, разметка, проверка и
// выгрузка — разные работы, и рабочее место разметки не должно уезжать ниже
// первого экрана из-за панелей, которые в этот момент не нужны.

import {
  ActionIcon,
  AppShell,
  Badge,
  Burger,
  Divider,
  Group,
  NavLink,
  Text,
  useMantineColorScheme,
} from "@mantine/core";
import { useDisclosure } from "@mantine/hooks";
import Link from "next/link";
import { usePathname } from "next/navigation";

import { formatNumber } from "@/lib/api";

import { DatasetProvider, inFilter, useDataset } from "./DatasetContext";
import { SortProgressBar } from "./SortProgressBar";

interface Section {
  href: string;
  label: string;
  hint: string;
  /** Сколько кадров ждут работы на этой странице — бейдж в меню. */
  count?: (items: ReturnType<typeof useDataset>["items"]) => number;
}

const SECTIONS: Section[] = [
  { href: "/dataset", label: "Обзор", hint: "прогресс и что делать дальше" },
  { href: "/dataset/upload", label: "Загрузка", hint: "фото и архивы, история партий" },
  {
    href: "/dataset/annotate",
    label: "Разметка",
    hint: "рамки на фото с логотипами",
    count: (items) => items.filter((item) => inFilter(item, "to_mark") || inFilter(item, "unsorted")).length,
  },
  {
    href: "/dataset/review",
    label: "Проверка «без логотипа»",
    hint: "сеткой, по нескольку сразу",
    count: (items) => items.filter((item) => inFilter(item, "no_logo_check")).length,
  },
  { href: "/dataset/brands", label: "Названия", hint: "переименовать и объединить везде" },
  { href: "/dataset/export", label: "Выгрузка", hint: "COCO для поставки и исследования" },
  {
    href: "/dataset/trash",
    label: "Корзина",
    hint: "вернуть или удалить навсегда",
    count: (items) => items.filter((item) => inFilter(item, "trash")).length,
  },
];

// При статическом экспорте адреса заканчиваются косой чертой, при разработке — нет.
const normalize = (path: string) => (path.length > 1 ? path.replace(/\/+$/, "") : path);

function Shell({ children }: { children: React.ReactNode }) {
  const [opened, { toggle, close }] = useDisclosure();
  const { toggleColorScheme } = useMantineColorScheme();
  const pathname = normalize(usePathname());
  const { items, uploadVersion, notifySorted } = useDataset();

  return (
    <AppShell
      header={{ height: 52 }}
      navbar={{ width: 250, breakpoint: "sm", collapsed: { mobile: !opened } }}
      padding="md"
    >
      <AppShell.Header>
        <Group h="100%" px="md" justify="space-between">
          <Group gap="sm">
            <Burger opened={opened} onClick={toggle} hiddenFrom="sm" size="sm" aria-label="Меню" />
            <Text fw={700}>Сбор набора логотипов</Text>
            <Badge variant="light" visibleFrom="xs">полуавтоматическая разметка</Badge>
          </Group>
          <ActionIcon variant="default" onClick={toggleColorScheme} aria-label="Светлая или тёмная тема">
            ◐
          </ActionIcon>
        </Group>
      </AppShell.Header>

      <AppShell.Navbar p="xs">
        {SECTIONS.map((section) => {
          const count = section.count?.(items) ?? 0;
          return (
            <NavLink
              key={section.href}
              component={Link}
              href={section.href}
              label={section.label}
              description={section.hint}
              active={pathname === section.href}
              onClick={close}
              rightSection={count > 0 ? <Badge size="sm" variant="light">{formatNumber(count)}</Badge> : null}
            />
          );
        })}
        <Divider my="xs" />
        {/* Лица — второй домен того же приложения, отдельный раздел. */}
        <NavLink component={Link} href="/faces" label="Лица" description="модуль B: галерея, поиск, видео" onClick={close} />
        <NavLink component={Link} href="/" label="Все разделы" onClick={close} />
      </AppShell.Navbar>

      {/* Снизу запас под полосу хода сортировки, чтобы она не закрывала содержимое. */}
      <AppShell.Main pb={110}>{children}</AppShell.Main>
      <SortProgressBar version={uploadVersion} onProgress={notifySorted} />
    </AppShell>
  );
}

export function DatasetShell({ children }: { children: React.ReactNode }) {
  return (
    <DatasetProvider>
      <Shell>{children}</Shell>
    </DatasetProvider>
  );
}
