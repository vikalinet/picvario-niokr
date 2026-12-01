// Обращение к API распознавания — зеркало schemas.py и routes_classes.py /
// routes_detect.py / routes_web.py. Перенесено из старого интерфейса
// (web/app.js) при переходе на Next.js.

import { request } from "./api";

export interface LogoClass {
  class_id: string;
  name: string;
  exemplar_count: number;
  synthetic_count: number;
  degraded_count: number;
  description: string;
  forbidden_combinations: string[];
}

export interface LogoClassCreated extends LogoClass {
  способ_генерации: string;
  пояснение: string;
  /** Каждый элемент: изображение как data URI и подпись ступени размера. */
  превью: { изображение: string; размер: string }[];
}

export interface ClassPreview {
  name: string;
  exemplar_count: number;
  synthetic_count: number;
  degraded_count: number;
  description: string;
  эталоны: string[];
  варианты: { изображение: string; размер: string }[];
  способ_генерации: string;
  пояснение: string;
}

export interface BBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Detection {
  class_id: string;
  class_name: string;
  bbox: BBox;
  confidence: number;
  timecode_ms: number | null;
  brand_id: string;
  brand_name: string;
}

export interface DetectionResult {
  media_id: string;
  detections: Detection[];
}

/** Состав галереи, которым получен один вариант сравнения. */
export interface GalleryComposition {
  exemplars: number;
  synthetic: number;
  degraded: number;
}

export interface CompareVariant {
  id: string;
  title: string;
  subtitle: string;
  detector: string;
  detector_title: string;
  encoder: string;
  preset: string;
  preset_title: string;
  gallery_mode: string;
  gallery: GalleryComposition;
  background_applied: number;
  detections: Detection[];
  seconds: number;
  available: boolean;
  unavailable_reason: string;
  text_prototypes: number;
  notes: string[];
}

export interface CompareEncoderOption {
  id: string;
  title: string;
  available: boolean;
  reason: string;
}

export interface CompareOptions {
  encoders: CompareEncoderOption[];
  descriptions: number;
  text_weight: number;
  text_mode: string;
}

export interface CompareResult {
  media_id: string;
  width: number;
  height: number;
  variants: CompareVariant[];
}

export type JobStatusEnum = "queued" | "processing" | "done" | "failed";

export interface FrameProgress {
  timestamp_ms: number;
  width: number;
  height: number;
  /** data URI, миниатюра. */
  image: string;
  detections: Detection[];
}

export interface JobStatus {
  job_id: string;
  status: JobStatusEnum;
  media_id: string;
  error: string | null;
  log: string[];
  frames: FrameProgress[];
}

export interface BrandExposure {
  class_id: string;
  class_name: string;
  brand_id: string;
  brand_name: string;
  source_classes: string[];
  duration_ms: number;
  avg_frame_area_share: number;
  max_frame_area_share: number;
  appearances: number;
  first_seen_ms: number;
  last_seen_ms: number;
  frames_present: number;
  best_confidence: number;
}

export interface BrandExposureReport {
  job_id: string;
  media_id: string;
  exposures: BrandExposure[];
  video_duration_ms: number;
  source_fps: number;
  sampled_fps: number;
  frames_processed: number;
  duration_granularity_ms: number;
  seconds_spent: number;
  forbidden_pairs: string[][];
}

export interface PresetInfo {
  id: string;
  название: string;
  применение: string;
  отрыв: number | null;
  негативов: number;
  измерено: Record<string, number | null>;
}

export interface PresetsResponse {
  current: string;
  детектор: string;
  кодировщик: string;
  негативов_доступно: number;
  presets: PresetInfo[];
}

export interface DetectorInfo {
  id: string;
  название: string;
  пояснение: string;
  исследование: boolean;
  доступен: boolean;
}

export interface DetectorsResponse {
  current: string;
  detectors: DetectorInfo[];
}

export interface EncoderInfo {
  id: string;
  название: string;
  пояснение: string;
  откалиброван: boolean;
}

export interface EncodersResponse {
  current: string;
  encoders: EncoderInfo[];
}

export interface MetricsConfiguration {
  tag: string;
  title: string;
  proposal_recall: number | null;
  classification_accuracy: number | null;
  mAP: number | null;
  recall: number | null;
  precision: number | null;
  sec_per_image: number | null;
  images: number | null;
  classes: number | null;
  objects: number | null;
}

export interface CheckSummary {
  id: string;
  created_at: string;
  source_name: string;
  width: number;
  height: number;
  detector: string;
  encoder: string;
  preset: string;
  detections: Detection[];
}

export interface ModelPassport {
  name: string;
  model: string;
  version: string;
  trained_on: string;
  file?: string;
  sha256?: string | null;
  file_date?: string | null;
}

/** Снимок того, чем считали загрузку. У записей до появления загрузок — legacy
 * и только имена детектора/кодировщика/режима, без версий весов. */
export interface BatchModels {
  legacy?: boolean;
  detector?: string;
  encoder?: string;
  stage1?: ModelPassport[];
  stage2?: ModelPassport;
  preset?: string | { key: string; name: string };
}

export interface CheckBatch {
  id: string;
  created_at: string;
  name: string;
  models: BatchModels;
  total: number;
  found: number;
}

/** Ход фонового разбора архива (check_archive.py::CheckArchiveIngestor.status). */
export interface ArchiveStatus {
  running: boolean;
  total: number | null;
  done: number;
  found: number;
  refused: number;
  current: string | null;
  error: string | null;
}

export interface VideoCheckSummary {
  id: string;
  created_at: string;
  source_name: string;
  detector: string;
  encoder: string;
  preset: string;
  exposure_report: BrandExposureReport | null;
  /** Есть ли компактное mp4-превью записи: у старых проверок его нет. */
  has_video: boolean;
}

export interface VideoCheckDetail extends VideoCheckSummary {
  frames: FrameProgress[];
}

// При разработке — прямо в сервис, минуя прокси next dev (next.config.ts),
// как и загрузка в сборе набора: крупную видеозапись Next держал бы в
// памяти и резал на 10 МБ.
const ORIGIN = process.env.NEXT_PUBLIC_UPLOAD_ORIGIN ?? "";

export const detectApi = {
  // ---- бренды ----
  listClasses: () => request<LogoClass[]>("/classes"),

  registerClass(name: string, files: File[], syntheticVariants = 8, seed = 7, description = "") {
    const payload = new FormData();
    for (const file of files) payload.append("exemplars", file);
    payload.append("description", description);
    const params = new URLSearchParams({
      name,
      synthetic_variants: String(syntheticVariants),
      seed: String(seed),
    });
    return request<LogoClassCreated>(`${ORIGIN}/classes?${params}`, { method: "POST", body: payload });
  },

  clearClasses: () => request<{ removed: number; names: string[] }>("/classes", { method: "DELETE" }),
  deleteClass: (classId: string) => request<void>(`/classes/${encodeURIComponent(classId)}`, { method: "DELETE" }),
  classPreview: (classId: string) => request<ClassPreview>(`/classes/${encodeURIComponent(classId)}/preview`),

  // ---- режим и детектор ----
  listPresets: () => request<PresetsResponse>("/api/presets"),
  setPreset: (name: string) =>
    request<{ current: string; применённые_пороги: Record<string, unknown> }>(
      `/api/presets/${encodeURIComponent(name)}`,
      { method: "POST" },
    ),
  listDetectors: () => request<DetectorsResponse>("/api/detectors"),
  setDetector: (name: string) =>
    request<{ current: string }>(`/api/detectors/${encodeURIComponent(name)}`, { method: "POST" }),
  listEncoders: () => request<EncodersResponse>("/api/encoders"),
  setEncoder: (name: string) =>
    request<{ current: string }>(`/api/encoders/${encodeURIComponent(name)}`, { method: "POST" }),

  // ---- метрики ----
  loadMetrics: () => request<{ configurations: MetricsConfiguration[] }>("/api/metrics"),

  // ---- проверка картинки ----
  detectImage(blob: Blob, signal?: AbortSignal) {
    const payload = new FormData();
    payload.append("media", blob, "frame.jpg");
    return request<DetectionResult>(`${ORIGIN}/detect/image`, { method: "POST", body: payload, signal });
  },

  /** Один кадр через шесть конфигураций — исследовательское сравнение. */
  compareImage(
    blob: Blob,
    options: { noSynthModel: string; encoder: string },
    signal?: AbortSignal,
  ) {
    const payload = new FormData();
    payload.append("media", blob, "frame.jpg");
    const params = new URLSearchParams({
      no_synth_model: options.noSynthModel,
      encoder: options.encoder,
    });
    return request<CompareResult>(`${ORIGIN}/detect/compare?${params}`, {
      method: "POST",
      body: payload,
      signal,
    });
  },
  compareOptions: () => request<CompareOptions>("/api/compare/options"),

  // ---- проверка видео ----
  submitVideo(file: File) {
    const payload = new FormData();
    payload.append("media", file, file.name || "clip.mp4");
    return request<JobStatus>(`${ORIGIN}/detect/video`, { method: "POST", body: payload });
  },
  jobStatus: (jobId: string, framesFrom = 0) =>
    request<JobStatus>(`${ORIGIN}/jobs/${encodeURIComponent(jobId)}?frames_from=${framesFrom}`),
  exposure: (jobId: string) =>
    request<BrandExposureReport>(`${ORIGIN}/brand-exposure/${encodeURIComponent(jobId)}`),

  // ---- история проверок ----
  saveCheck(image: Blob, sourceName: string, detections: Detection[], batch?: { id: string; name: string }) {
    const payload = new FormData();
    if (batch) {
      payload.append("batch_id", batch.id);
      payload.append("batch_name", batch.name);
    }
    payload.append("media", image, sourceName || "frame.png");
    payload.append("detections", JSON.stringify(detections));
    payload.append("source_name", sourceName);
    return request<{ id: string }>(`${ORIGIN}/api/checks`, { method: "POST", body: payload });
  },
  listChecks: (limit = 60) => request<{ checks: CheckSummary[] }>(`/api/checks?limit=${limit}`),
  // limit/offset — для подгрузки страницами (CheckHistory.tsx): список
  // загрузок растёт без ограничения, грузить его целиком незачем.
  listBatches: (limit = 20, offset = 0) =>
    request<{ batches: CheckBatch[] }>(`/api/checks/batches?limit=${limit}&offset=${offset}`),
  listBatchChecks: (batchId: string) =>
    request<{ checks: CheckSummary[] }>(`/api/checks?limit=1000&batch=${encodeURIComponent(batchId)}`),
  deleteBatch: (batchId: string) =>
    request<void>(`${ORIGIN}/api/checks/batches/${encodeURIComponent(batchId)}`, { method: "DELETE" }),
  // Архив картинок одним файлом — та же загрузка, что несколько картинок или
  // папка, без отдельного выбора папки: разбор идёт в фоне на сервере, ход
  // виден через archiveStatus (routes_checks.py::upload_archive — тот же
  // приём, что у /api/dataset/upload, см. его комментарий).
  uploadArchive(file: File) {
    const payload = new FormData();
    payload.append("media", file, file.name);
    return request<{ batch_id: string }>(`${ORIGIN}/api/checks/archive`, { method: "POST", body: payload });
  },
  archiveStatus: (batchId: string) =>
    request<ArchiveStatus>(`${ORIGIN}/api/checks/archive/status/${encodeURIComponent(batchId)}`),
  checkImageUrl: (id: string) => `${ORIGIN}/api/checks/${encodeURIComponent(id)}/image`,
  // Миниатюра для сеток (история, результаты папки): исходник из БД слишком
  // тяжёлый для плитки. Полный кадр — только в полноэкранном просмотре.
  checkThumbUrl: (id: string) => `${ORIGIN}/api/checks/${encodeURIComponent(id)}/thumb`,
  deleteCheck: (id: string) =>
    request<void>(`${ORIGIN}/api/checks/${encodeURIComponent(id)}`, { method: "DELETE" }),

  // ---- история проверок видео ----
  saveVideoCheck(
    frames: FrameProgress[],
    sourceName: string,
    exposureReport: BrandExposureReport | null,
    // media_id связывает результат с превью записи, которое сервер сделал при
    // разборе записи: без него история останется с покадровым просмотром.
    mediaId?: string,
  ) {
    const payload = new FormData();
    payload.append("frames", JSON.stringify(frames));
    if (exposureReport) payload.append("exposure_report", JSON.stringify(exposureReport));
    payload.append("source_name", sourceName);
    if (mediaId) payload.append("media_id", mediaId);
    return request<{ id: string }>(`${ORIGIN}/api/video-checks`, { method: "POST", body: payload });
  },
  listVideoChecks: (limit = 60) => request<{ checks: VideoCheckSummary[] }>(`/api/video-checks?limit=${limit}`),
  videoCheckDetail: (id: string) => request<VideoCheckDetail>(`/api/video-checks/${encodeURIComponent(id)}`),
  // Плавный просмотр сохранённой записи. Через ORIGIN, а не через прокси
  // next dev: запись крупная, и прокси незачем держать её в памяти.
  videoCheckVideoUrl: (id: string) => `${ORIGIN}/api/video-checks/${encodeURIComponent(id)}/video`,
  deleteVideoCheck: (id: string) =>
    request<void>(`${ORIGIN}/api/video-checks/${encodeURIComponent(id)}`, { method: "DELETE" }),
};

export const formatPercentOrDash = (value: number | null, digits = 1) =>
  value == null ? "—" : `${(value * 100).toFixed(digits).replace(".", ",")} %`;

export const formatNumberOrDash = (value: number | null, digits = 3) =>
  value == null ? "—" : value.toFixed(digits).replace(".", ",");

export const formatSeconds = (milliseconds: number) => (milliseconds / 1000).toFixed(1).replace(".", ",");

export function formatDuration(ms: number): string {
  const seconds = ms / 1000;
  if (seconds < 60) return `${seconds.toFixed(1)} с`;
  return `${Math.floor(seconds / 60)} мин ${(seconds % 60).toFixed(0)} с`;
}

export function describeFoundLabel(detections: Detection[]): string {
  return detections.length
    ? detections.map((d) => `${d.class_name} ${d.confidence.toFixed(2).replace(".", ",")}`).join(", ")
    : "ничего не найдено";
}
