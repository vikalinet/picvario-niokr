// Обращение к API сервиса. Адреса абсолютные от корня (/api/...): basePath
// интерфейса (/app) к ним не относится — API живёт там же, где и раньше. При
// разработке их перенаправляет next dev (next.config.ts), в поставке отдаёт тот
// же FastAPI.

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

export async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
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

export const jsonBody = (payload: unknown): RequestInit => ({
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(payload),
});

export const formatPercent = (value: number, digits = 1) =>
  `${(value * 100).toFixed(digits).replace(".", ",")} %`;

export const formatNumber = (value: number) => value.toLocaleString("ru-RU");
