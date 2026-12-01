// Распознавание на видео: загрузка -> фоновая задача -> опрос по job_id.
// Это НЕ непрерывный трек лица между кадрами — покадровая сверка с галереей
// плюс сводка по персоне (первое/последнее появление). См. docs/status_
// baseline.html, раздел 8.

import { request, uploadUrl } from "@/lib/api-faces";
import type { Bbox, RankMatch } from "@/lib/face";

export type JobState = "queued" | "processing" | "done" | "failed";

export interface VideoFace {
  bbox_frac: Bbox;
  score: number;
  match: RankMatch | null;
}

export interface VideoFrame {
  timestamp_ms: number;
  frame_b64: string;
  faces: VideoFace[];
}

export interface PresenceEntry {
  name: string;
  first_seen_ms: number;
  last_seen_ms: number;
  frames_present: number;
  best_sim: number;
}

export interface VideoJob {
  job_id: string;
  status: JobState;
  error: string | null;
  log: string[];
  frames: VideoFrame[];
  presence: PresenceEntry[] | null;
}

export function submitVideo(file: File, threshold: number, sampledFps: number) {
  const fd = new FormData();
  fd.append("media", file);
  fd.append("threshold", String(threshold));
  fd.append("sampled_fps", String(sampledFps));
  return request<VideoJob>(uploadUrl("/api/video"), { method: "POST", body: fd });
}

export function jobStatus(jobId: string, framesFrom: number) {
  return request<VideoJob>(uploadUrl(`/api/video/jobs/${jobId}?frames_from=${framesFrom}`));
}

export const exportJsonUrl = (jobId: string) => uploadUrl(`/api/video/jobs/${jobId}/export.json`);
export const exportCsvUrl = (jobId: string) => uploadUrl(`/api/video/jobs/${jobId}/export.csv`);

export const formatMs = (ms: number) => `${(ms / 1000).toFixed(1)} с`;
