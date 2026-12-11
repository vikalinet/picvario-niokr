"use client";

// Каркас раздела «Распознавание»: шапка, боковое меню на два раздела —
// «Логотипы» (регистрация брендов) и «Проверка» (картинка/видео). По образцу
// DatasetShell — та же причина: разные занятия на одном экране только
// мешались друг другу.

import { ActionIcon, AppShell, Anchor, Badge, Burger, Divider, Group, NavLink, Text, useMantineColorScheme } from "@mantine/core";
import { useDisclosure } from "@mantine/hooks";
import Link from "next/link";
import { usePathname } from "next/navigation";

import { DetectProvider, useDetect } from "./DetectContext";

interface Section {
  href: string;
  label: string;
  hint: string;
  /** Бейдж в меню — только там, где число брендов на месте. */
  showCount?: boolean;
}

const SECTIONS: Section[] = [
  { href: "/detect/brands", label: "Логотипы", hint: "регистрация брендов, эталоны", showCount: true },
  { href: "/detect/check", label: "Проверка", hint: "картинка или видео" },
  { href: "/detect/compare", label: "Сравнение", hint: "поставка, дообученный, без синтетики" },
  { href: "/detect/history", label: "История", hint: "сохранённые результаты проверки" },
];

// При статическом экспорте адреса заканчиваются косой чертой, при разработке — нет.
const normalize = (path: string) => (path.length > 1 ? path.replace(/\/+$/, "") : path);

function Shell({ children }: { children: React.ReactNode }) {
  const [opened, { toggle, close }] = useDisclosure();
  const { toggleColorScheme } = useMantineColorScheme();
  const pathname = normalize(usePathname());
  const { classes } = useDetect();

  return (
    <AppShell
      header={{ height: 52 }}
      navbar={{ width: 220, breakpoint: "sm", collapsed: { mobile: !opened } }}
      padding="md"
    >
      <AppShell.Header>
        <Group h="100%" px="md" justify="space-between">
          <Group gap="sm">
            <Burger opened={opened} onClick={toggle} hiddenFrom="sm" size="sm" aria-label="Меню" />
            <Anchor component={Link} href="/" underline="never" c="inherit">
              <Text fw={700}>Распознавание логотипов</Text>
            </Anchor>
            <Badge variant="light" visibleFrom="xs">модуль А · прототип</Badge>
          </Group>
          <ActionIcon variant="default" onClick={toggleColorScheme} aria-label="Светлая или тёмная тема">
            ◐
          </ActionIcon>
        </Group>
      </AppShell.Header>

      <AppShell.Navbar p="xs">
        {SECTIONS.map((section) => (
          <NavLink
            key={section.href}
            component={Link}
            href={section.href}
            label={section.label}
            description={section.hint}
            active={pathname === section.href}
            onClick={close}
            rightSection={section.showCount ? <Badge size="sm" variant="light">{classes.length}</Badge> : null}
          />
        ))}
        <Divider my="xs" />
        {/* Лица — второй домен того же приложения, отдельный раздел. */}
        <NavLink component={Link} href="/faces" label="Лица" description="модуль B: галерея, поиск, видео" onClick={close} />
        <NavLink component={Link} href="/search" label="Объединённый поиск" description="лица и логотипы на одном кадре" onClick={close} />
        <NavLink component={Link} href="/" label="Все разделы" onClick={close} />
      </AppShell.Navbar>

      <AppShell.Main>{children}</AppShell.Main>
    </AppShell>
  );
}

export function DetectShell({ children }: { children: React.ReactNode }) {
  return (
    <DetectProvider>
      <Shell>{children}</Shell>
    </DetectProvider>
  );
}
