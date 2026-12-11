import type { Metadata } from "next";

import { Container } from "@mantine/core";

import { AppHeader } from "@/components/AppHeader";

export const metadata: Metadata = {
  title: "Объединённый поиск",
  description: "Один кадр — люди из галереи лиц, логотипы на нём и бренды по описанию",
};

export default function SearchLayout({ children }: { children: React.ReactNode }) {
  return (
    <>
      <AppHeader title="Объединённый поиск" chip="лица и логотипы" />
      <Container size="md" py="md">
        {children}
      </Container>
    </>
  );
}
