// Обращение к API сервиса. При разработке /faces/api перенаправляет next dev
// (next.config.ts) на FastAPI; в поставке его отдаёт тот же сервер.
// Загрузки файлов идут в сервис напрямую (см. UPLOAD_ORIGIN) — Next держит
// тело перенаправляемого запроса в памяти и режет его на 10 МБ.
//
// Объединённое приложение (src/niokr/api/main.py) живёт под одним портом,
// поэтому все пути API дополнены префиксом /faces, чтобы попасть в нужный
// роутер (лицо vs логотипы).

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

const UPLOAD_ORIGIN = process.env.NEXT_PUBLIC_UPLOAD_ORIGIN ?? "";
const API_PREFIX = "/faces";

// Встроенный префикс для всех относительных путей.
function prefixed(path: string): string {
  if (/^https?:\/\//i.test(path)) return path; // абсолютные адреса не трогаем
  return API_PREFIX + (path.startsWith("/") ? path : "/" + path);
}

export const uploadUrl = (path: string) => {
  if (UPLOAD_ORIGIN) return `${UPLOAD_ORIGIN}${prefixed(path)}`;
  return prefixed(path);
};

export async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(prefixed(url), init);
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    // тело не JSON — оставляем null, ниже сообщим код
  }
  if (!response.ok) {
    const detail = (body as { detail?: unknown } | null)?.detail;
    throw new ApiError(typeof detail === "string" ? detail : `ошибка ${response.status}`, response.status);
  }
  return body as T;
}

export const formatPercent = (value: number, digits = 1) => `${(value * 100).toFixed(digits).replace(".", ",")} %`;
