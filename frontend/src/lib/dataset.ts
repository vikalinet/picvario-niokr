// Типы и вызовы API собственного набора — зеркало api/routes_dataset.py и
// annotation/dataset.py. Имена полей русские, потому что так их отдаёт сервер.

import { ApiError, jsonBody, request } from "./api";

const API = "/api/dataset";

export type Bbox = [number, number, number, number]; // x, y, ширина, высота — пиксели исходного кадра

export type AnnotationStatus = "pending" | "annotated" | "rejected";

export interface Licence {
  название: string;
  поставка: boolean;
  пояснение: string;
  /** Что обязательно указать в пометке; без этого сервис картинку не примет. */
  пометка?: string;
  /** Только для проверки и демо: в выгрузки для обучения не попадает. */
  проверка?: boolean;
}

export interface UploadResult {
  batch: string;
  accepted: number;
  duplicates: number;
  refused: number;
  /** Только отказы, с причинами (не более 200). */
  results: { name: string; status: "отклонён"; reason?: string }[];
  /** true — архив принят и уже на диске, но разбор идёт в фоне (см. uploadStatus). */
  processing?: boolean;
}

/** Ход фонового разбора одного архива (annotation/archive_ingest.py). */
export interface IngestJob {
  running: boolean;
  /** Файлов в архиве; null, пока архив не открыт. */
  total: number | null;
  done: number;
  accepted: number;
  duplicates: number;
  refused: number;
  current: string | null;
  started: number;
  eta_seconds: number | null;
  error: string | null;
  /** Последние отклонённые файлы с причиной (не более 20). */
  refused_examples: { name: string; status: "отклонён"; reason?: string }[];
}

export interface ListingItem {
  key: string;
  brand: string;
  name: string;
  status: AnnotationStatus;
  box_count: number;
  licence: string;
  split: "обучение" | "отложенная";
  /** Партия загрузки; пусто у картинок, загруженных до учёта партий. */
  batch: string;
  /** В корзине: ни в сводке, ни в выгрузке не участвует. */
  trashed: boolean;
  /** Итог автоматической сортировки; null — ещё не рассортировано или сбой. */
  auto_logo: boolean | null;
  auto_score: number | null;
}

export interface Box {
  bbox: Bbox;
  class_name: string;
}

export interface ImageRecord {
  key: string;
  width: number;
  height: number;
  status: AnnotationStatus;
  boxes: Box[];
  saved: boolean;
}

export interface Suggestion {
  bbox: Bbox;
  class_name: string;
  score?: number;
  objectness?: number;
  /** Откуда название: «галерея» — зарегистрированный бренд, «разметка» — похожая подписанная рамка. */
  name_source?: "галерея" | "разметка";
}

interface StatusCounts {
  pending: number;
  annotated: number;
  rejected: number;
}

export interface DatasetStats {
  картинок: number;
  в_корзине: number;
  по_статусу: StatusCounts;
  рамок: number;
  брендов: string[];
  цели: { изображений: number; рамок: number; _о_целях: string };
  для_поставки: { картинок: number; рамок: number };
  по_праву: Record<string, { название: string; поставка: boolean; картинок: number; размечено: number; рамок: number }>;
  по_выборке: Record<"обучение" | "отложенная", { картинок: number; рамок: number }>;
  размеры: {
    ступени: string[];
    доли: number[];
    медиана: number | null;
    эталон: { источник: string; медиана: number; доли: number[] };
  };
  сортировка: SortingStats;
  автоматика: {
    кадров: number;
    подсказано: number;
    в_итоговой_разметке: number;
    принято_без_правки: number;
    доля_без_правки: number | null;
    по_роду: { missed: number; spurious: number; imprecise: number; mislabelled: number };
  };
}

export interface SortingStats {
  с_логотипом: number;
  без_логотипа: number;
  не_рассортировано: number;
  сбой: number;
  сверка: { оба_да: number; оба_нет: number; лишнее_в_группе: number; пропущено: number };
  проверено_оператором: number;
  доля_верных: number | null;
  полнота: number | null;
}

export interface SortJob {
  running: boolean;
  total: number;
  done: number;
  with_logo: number;
  without_logo: number;
  failed: number;
  current: string | null;
  eta_seconds: number | null;
  error: string | null;
}

export interface Batch {
  id: string;
  создана: string;
  право: string;
  право_название: string;
  поставка: boolean;
  пометка: string;
  /** Имена загруженных архивов; отдельные картинки — счётчиком. */
  файлы: string[];
  картинок_отдельно?: number;
  принято: number;
  дубли: number;
  отклонено: number;
  картинок: number;
  размечено: number;
  без_логотипа: number;
  ожидает: number;
  в_корзине?: number;
  удалено?: number;
  /** Сведена из картинок, загруженных до учёта партий, — по праву и дню. */
  восстановлена: boolean;
}

/** Режим подсказок разметки — названия режимов сервиса (config/presets.json). */
export type SuggestMode = "recall" | "balanced" | "precision";

export const SUGGEST_MODES: { value: SuggestMode; label: string; hint: string }[] = [
  {
    value: "recall",
    label: "Полнота",
    hint: "Предлагает все найденные области. Лишнее удалить — щелчок, пропущенное пришлось бы рисовать. Для разметки — по умолчанию.",
  },
  {
    value: "balanced",
    label: "Баланс",
    hint: "Только области, похожие на логотип. Меньше лишних рамок, но иногда пропускает мелкие и необычные знаки.",
  },
  {
    value: "precision",
    label: "Точность",
    hint: "Как «Баланс», а зарегистрированные бренды — со строгими порогами: реже путает бренды между собой.",
  },
];

/** Новый идентификатор партии: общий для всех порций одной загрузки. */
export function newBatchId(): string {
  const random = Math.random().toString(36).slice(2, 10);
  return `${Date.now().toString(36)}-${random}`;
}

/** Актуальная проблема набора: что не так, что делать, пример кадра (annotation/issues.py). */
export interface Issue {
  код: string;
  проблема: string;
  что_делать: string;
  сколько: number;
  пример: { key: string; имя: string; bbox: number[]; подпись: string } | null;
}

export interface IssuesResponse {
  кадров_в_журнале: number;
  предварительно: boolean;
  проблемы: Issue[];
}

/** Очередь «что размечать следующим» (annotation/priority.py). */
export interface NextResponse {
  всего: number;
  редкие_размеры: string[];
  кадры: { key: string; имя: string; польза: number; причины: string[] }[];
}

/** Название в разметке и сколько у него рамок и кадров. */
export interface BrandName {
  название: string;
  рамок: number;
  кадров: number;
}

/** Отчёт для аналитика по журналу правок (src/logo_service/annotation/report.py). */
export interface CorrectionsReport {
  итог: { кадров: number; подсказано: number; в_итоговой_разметке: number; доля_без_правки: number | null };
  рекомендации: string[];
}

export const datasetApi = {
  licences: () => request<{ licences: Record<string, Licence> }>(`${API}/licences`),

  /**
   * onProgress — доля отправленных байт (0..1), если браузер её сообщает
   * (не все — тогда просто не вызывается). Через XMLHttpRequest, не fetch:
   * у fetch нет события хода отправки тела запроса, только ответа.
   */
  upload(files: File[], licence: string, note: string, batch: string, onProgress?: (fraction: number) => void) {
    const payload = new FormData();
    for (const file of files) payload.append("files", file);
    payload.append("licence", licence);
    payload.append("note", note);
    payload.append("batch", batch);
    // При разработке — прямо в сервис, минуя прокси next dev (next.config.ts);
    // в поставке адрес пуст, и запрос уходит тому же серверу.
    const origin = process.env.NEXT_PUBLIC_UPLOAD_ORIGIN ?? "";
    return new Promise<UploadResult>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${origin}${API}/upload`);
      if (onProgress) {
        xhr.upload.onprogress = (event) => {
          if (event.lengthComputable) onProgress(event.loaded / event.total);
        };
      }
      xhr.onload = () => {
        let body: unknown = null;
        try {
          body = JSON.parse(xhr.responseText);
        } catch {
          // тело не JSON — ниже сообщим код ответа
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(body as UploadResult);
        } else {
          const detail = (body as { detail?: unknown } | null)?.detail;
          reject(new ApiError(typeof detail === "string" ? detail : `ошибка ${xhr.status}`, xhr.status));
        }
      };
      xhr.onerror = () => reject(new Error("сеть прервалась во время загрузки"));
      xhr.send(payload);
    });
  },

  /** Ход фонового разбора архива — опрашивать, пока upload() вернул processing: true. */
  uploadStatus: (batch: string) => request<IngestJob>(`${API}/upload/status/${encodeURIComponent(batch)}`),

  images: () => request<{ images: ListingItem[] }>(`${API}/images`),
  record: (key: string) => request<ImageRecord>(`${API}/record/${encodeURIComponent(key)}`),
  suggest: (key: string, preset: SuggestMode) =>
    request<{ width: number; height: number; preset: SuggestMode; proposals: Suggestion[] }>(
      `${API}/suggest/${encodeURIComponent(key)}?preset=${preset}`,
      { method: "POST" },
    ),
  save: (key: string, status: AnnotationStatus, boxes: Box[]) =>
    request<ImageRecord>(`${API}/record/${encodeURIComponent(key)}`, {
      method: "PUT",
      ...jsonBody({ status, boxes }),
    }),
  stats: () => request<DatasetStats>(`${API}/stats`),
  sortStatus: () => request<{ job: SortJob; stats: SortingStats }>(`${API}/autosort`),
  sortStart: () => request<{ started: boolean; job: SortJob }>(`${API}/autosort`, { method: "POST" }),
  setGoals: (images: number, boxes: number) =>
    request(`${API}/goals`, { method: "PUT", ...jsonBody({ images, boxes }) }),

  batches: () => request<{ batches: Batch[] }>(`${API}/batches`),
  bulkReject: (keys: string[]) =>
    request<{ rejected: string[]; skipped: { key: string; reason: string }[] }>(
      `${API}/bulk-reject`,
      { method: "POST", ...jsonBody({ keys }) },
    ),

  remove: (keys: string[]) =>
    request<{ trashed: string[]; skipped: { key: string; reason: string }[] }>(
      `${API}/remove`, { method: "POST", ...jsonBody({ keys }) },
    ),
  trash: (keys: string[]) =>
    request<{ trashed: string[]; skipped: { key: string; reason: string }[] }>(
      `${API}/trash`, { method: "POST", ...jsonBody({ keys }) },
    ),
  restore: (keys: string[]) =>
    request<{ restored: string[] }>(`${API}/restore`, { method: "POST", ...jsonBody({ keys }) }),
  /** Удалить навсегда; keys = null — всю корзину. */
  purge: (keys: string[] | null) =>
    request<{ deleted: string[] }>(`${API}/purge`, { method: "POST", ...jsonBody({ keys, confirm: true }) }),

  fileUrl: (key: string) => `${API}/file/${encodeURIComponent(key)}`,
  thumbUrl: (key: string) => `${API}/thumb/${encodeURIComponent(key)}`,
  exportUrl: (deliverable: boolean) => `${API}/export?deliverable=${deliverable}`,
  report: () => request<CorrectionsReport>(`${API}/report`),
  brands: () => request<BrandName[]>(`${API}/brands`),
  issues: () => request<IssuesResponse>(`${API}/issues`),
  trashTestImages: () =>
    request<{ trashed: string[] }>(`${API}/test-images/trash`, { method: "POST" }),
  next: (limit = 5) => request<NextResponse>(`${API}/next?limit=${limit}`),
  exampleUrl: (key: string, bbox: number[]) =>
    `${API}/example/${encodeURIComponent(key)}?bbox=${bbox.map((v) => Math.round(v)).join(",")}`,
  renameBrand: (old: string, name: string) =>
    request<{ рамок: number; кадров: number; было: string; стало: string }>(`${API}/brands/rename`, {
      method: "POST",
      ...jsonBody({ old, new: name }),
    }),
  reportUrl: (format: "md" | "csv") => `${API}/report.${format}`,
};

// Подпись рамки, когда бренд не указан, — как GENERIC_CLASS на сервере.
export const GENERIC_CLASS = "логотип";
