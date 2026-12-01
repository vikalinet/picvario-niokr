import { createTheme, type MantineColorsTuple } from "@mantine/core";

// Основной цвет — тот же сине-зелёный, что у прежнего интерфейса (#0E6E6C),
// чтобы при переходе страницы не выглядели как два разных продукта.
const brand: MantineColorsTuple = [
  "#e6f7f6",
  "#d3ebea",
  "#a8d6d4",
  "#79c0bd",
  "#53aeaa",
  "#3aa29e",
  "#2a9b97",
  "#1b8783",
  "#0e6e6c",
  "#005f5c",
];

export const theme = createTheme({
  primaryColor: "brand",
  colors: { brand },
  fontFamily: '"Segoe UI", system-ui, -apple-system, sans-serif',
  fontFamilyMonospace: '"Cascadia Mono", Consolas, ui-monospace, monospace',
  defaultRadius: "sm",
});
