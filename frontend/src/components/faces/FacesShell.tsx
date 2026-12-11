"use client";

// Оболочка раздела «Лица» в том же приложении, что и логотипы: шапка и боковое
// меню по образцу detect/DetectShell — различаются только пункты меню.

import { ActionIcon, AppShell, Anchor, Badge, Burger, Divider, Group, NavLink, Stack, Text, useMantineColorScheme } from "@mantine/core";
import { useDisclosure } from "@mantine/hooks";
import Link from "next/link";
import { usePathname } from "next/navigation";

import { VersionFooter } from "./VersionFooter";

interface Section {
  href: string;
  label: string;
  hint: string;
}

// Пути относительны корня приложения: Next добавит к ним basePath /app.
const SECTIONS: Section[] = [
  { href: "/faces", label: "Сценарии", hint: "что можно показать за минуту" },
  { href: "/faces/gallery", label: "Галерея", hint: "регистрация людей, архив фото" },
  { href: "/faces/search", label: "Поиск", hint: "фото → люди из галереи" },
  { href: "/faces/group", label: "Группировка", hint: "архив → группы лиц без галереи" },
  { href: "/faces/video", label: "Видео", hint: "кто и когда появился в ролике" },
  { href: "/faces/gap", label: "Равномерность", hint: "зазор между своими и чужими" },
  { href: "/faces/history", label: "История", hint: "последние проверки" },
];

// При статическом экспорте адрес заканчивается косой чертой, при разработке — нет.
const normalize = (path: string) => (path.length > 1 ? path.replace(/\/+$/, "") : path);

export function FacesShell({ children }: { children: React.ReactNode }) {
  const [opened, { toggle, close }] = useDisclosure();
  const { toggleColorScheme } = useMantineColorScheme();
  const pathname = normalize(usePathname());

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
              <Text fw={700}>Распознавание лиц</Text>
            </Anchor>
            <Badge variant="light" visibleFrom="xs">модуль B · демо</Badge>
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
          />
        ))}
        <Divider my="xs" />
        {/* Логотипы — первый домен того же приложения. */}
        <NavLink component={Link} href="/detect" label="Логотипы" description="модуль А: распознавание" onClick={close} />
        <NavLink component={Link} href="/search" label="Объединённый поиск" description="лица и логотипы на одном кадре" onClick={close} />
        <NavLink component={Link} href="/dataset" label="Сбор набора" description="дообучение логотипов" onClick={close} />
        <NavLink component={Link} href="/" label="Все разделы" onClick={close} />
      </AppShell.Navbar>

      <AppShell.Main>
        <Stack gap="md">
          {children}
          <VersionFooter />
          <Text c="dimmed" size="xs">
            Модуль B заявки (распознавание лиц) ·{" "}
            <Anchor component={Link} href="/" c="dimmed">
              все разделы
            </Anchor>
          </Text>
        </Stack>
      </AppShell.Main>
    </AppShell>
  );
}
