// Объединённый поиск: один кадр — результаты по лицам и логотипам.
// В отличие от /faces/api — маршрут в корне (см. routes_combined.py), поэтому
// обращения идут через lib/api.ts, который знает про /api/... в корне.

import { request } from "./api";

export type Bbox = [number, number, number, number];

export interface FaceSearchResult {
  bbox_frac: Bbox;
  score: number;
  crop_b64: string | null;
  match: {
    name: string;
    n_photos: number;
    sims: Record<string, number>;
    crop_b64: string | null;
  } | null;
}

export interface LogoSearchResult {
  class_id: string;
  class_name: string;
  brand_id: string;
  brand_name: string;
  confidence: number;
  bbox: { x: number; y: number; width: number; height: number };
  bbox_frac: Bbox;
  preview_b64: string | null;
}

export interface TextMatchResult {
  class_id: string;
  class_name: string;
  brand_id: string;
  brand_name: string;
  similarity: number;
  preview_b64: string | null;
}

export interface CombinedSearchResponse {
  filename: string;
  frame_b64: string | null;
  faces: FaceSearchResult[];
  logos: LogoSearchResult[];
  text_matches: TextMatchResult[];
  search_faces: boolean;
  search_logos: boolean;
  face_model: string;
  face_threshold: number;
  logo_threshold: number;
  text_query: string;
  notes: string[];
}

const ORIGIN = process.env.NEXT_PUBLIC_UPLOAD_ORIGIN ?? "";

export function combinedSearch(
  file: File | null,
  text: string,
  searchFaces: boolean,
  searchLogos: boolean,
  faceThreshold: number,
  faceModel: string,
  logoThreshold: number,
  limit: number,
  signal?: AbortSignal,
) {
  const fd = new FormData();
  if (file) fd.append("query", file, file.name);
  fd.append("text", text);
  fd.append("search_faces", String(searchFaces));
  fd.append("search_logos", String(searchLogos));
  fd.append("face_threshold", String(faceThreshold));
  if (faceModel) fd.append("face_model", faceModel);
  fd.append("logo_threshold", String(logoThreshold));
  fd.append("limit", String(limit));
  return request<CombinedSearchResponse>(`${ORIGIN}/api/combined/search`, {
    method: "POST",
    body: fd,
    signal,
  });
}
