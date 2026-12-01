import "@mantine/core/styles.css";
import "@mantine/dropzone/styles.css";
import "@mantine/notifications/styles.css";
import "./globals.css";

import { ColorSchemeScript, MantineProvider, mantineHtmlProps } from "@mantine/core";
import { Notifications } from "@mantine/notifications";
import type { Metadata } from "next";

import { theme } from "@/theme";

export const metadata: Metadata = {
  title: "Распознавание логотипов и лиц",
  description: "Единый сервис НИОКР: модуль А — логотипы, модуль B — лица.",
};

// Шрифты — системные, не next/font/google: те скачиваются при сборке, а
// сборка у заказчика может идти без выхода в интернет.
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="ru" {...mantineHtmlProps}>
      <head>
        <ColorSchemeScript defaultColorScheme="auto" />
      </head>
      <body>
        <MantineProvider theme={theme} defaultColorScheme="auto">
          <Notifications position="top-right" />
          {children}
        </MantineProvider>
      </body>
    </html>
  );
}
