// Готовые демо-ассеты сервиса: фото-запросы и ролик (собирает
// scripts/make_demo_assets.py). Нужны, чтобы показать сервис без подготовки
// файлов: лицо на демо-фото ищется в галерее, в демо-ролике видно, кто и
// когда появился.

import { request, uploadUrl } from "@/lib/api-faces";

export interface DemoPhoto {
  id: string;
  label: string;
  url: string;
}

export interface DemoVideo {
  id: string;
  label: string;
  url: string;
}

export interface DemoSamples {
  photos: DemoPhoto[];
  video: DemoVideo | null;
}

export const getDemoSamples = () => request<DemoSamples>("/api/demo/samples");

// Файл забираем с того же сервиса, что и API (uploadUrl — на dev это адрес
// FastAPI), и отправляем дальше как обычную загрузку пользователя.
export async function fetchDemoFile(url: string, filename: string): Promise<File> {
  const response = await fetch(uploadUrl(url));
  if (!response.ok) {
    throw new Error(`не удалось забрать демо-файл: ${response.status}`);
  }
  const blob = await response.blob();
  return new File([blob], filename, { type: blob.type || "application/octet-stream" });
}
