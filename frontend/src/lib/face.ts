// Типы и обращения к API face_service. Все bbox_frac — доля ширины/высоты
// ИСХОДНОГО фото (не кадра для показа), см. FrameBox.tsx.

import { request, uploadUrl } from "@/lib/api-faces";

export type Bbox = [number, number, number, number];

export interface VersionInfo {
  version: string;
  date: string;
  detector: string;
  models: Record<string, string>;
  changes: string;
}

export interface GapInfo {
  groups: string[];
  models: Record<string, number[]>;
  gap_pp: Record<string, number>;
  target_pp: number;
  source: string;
}

export interface HistoryEntry {
  timestamp: string;
  kind: string;
  summary: string;
  model_version: string;
  thumb_b64: string | null;
}

export interface GalleryFace {
  face_id: string;
  name: string;
  bbox_frac: Bbox;
  crop_b64: string | null;
}

export interface GalleryPhoto {
  photo_id: string;
  filename: string;
  frame_b64: string | null;
  faces: GalleryFace[];
}

export type Sims = Record<string, number>;

export interface RankMatch {
  name: string;
  n_photos: number;
  sims: Sims;
  crop_b64: string | null;
}

export interface SearchFaceResult {
  bbox_frac: Bbox;
  score: number;
  match: RankMatch | null;
}

export interface SearchResponse {
  filename: string;
  error?: string;
  frame_b64: string | null;
  threshold?: number;
  heavy_model?: string;
  faces: SearchFaceResult[];
}

export interface AddResponse {
  added: number;
  errors: { filename: string; error: string }[];
  names: Record<string, number>;
}

export interface RenameResponse {
  ok: boolean;
  merged: boolean;
  total: number;
}

export interface DeletePersonResponse {
  ok: boolean;
  removed_faces: number;
  removed_photos: number;
}

export interface GroupPhotoFace {
  bbox_frac: Bbox;
  group: number;
}

export interface GroupPhoto {
  filename: string;
  frame_b64: string | null;
  error?: string | null;
  faces: GroupPhotoFace[];
}

export interface GroupMember {
  filename: string;
  score: number;
  crop_b64: string;
}

export interface GroupResponse {
  model: string;
  threshold: number;
  photos: GroupPhoto[];
  groups: GroupMember[][];
}

export const getVersion = () => request<VersionInfo>("/api/version");
export const getGap = () => request<GapInfo>("/api/gap");
export const getResults = (limit = 30) => request<{ results: HistoryEntry[] }>(`/api/results?limit=${limit}`);
export const getGallery = () => request<{ photos: GalleryPhoto[] }>("/api/gallery");

export function addToGallery(name: string | null, threshold: number | null, files: FileList | File[]) {
  const fd = new FormData();
  if (name) fd.append("name", name);
  if (threshold != null) fd.append("threshold", String(threshold));
  for (const f of files) fd.append("files", f);
  return request<AddResponse>(uploadUrl("/api/gallery/add"), { method: "POST", body: fd });
}

export function renameGalleryEntry(oldName: string, newName: string) {
  const fd = new FormData();
  fd.append("old_name", oldName);
  fd.append("new_name", newName);
  return request<RenameResponse>("/api/gallery/rename", { method: "POST", body: fd });
}

export function deleteGalleryPerson(name: string) {
  const fd = new FormData();
  fd.append("name", name);
  return request<DeletePersonResponse>("/api/gallery/delete", { method: "POST", body: fd });
}

export const clearGallery = () => request<{ ok: boolean }>("/api/gallery/clear", { method: "POST" });

// Экспорт галереи: аннотации (JSON/CSV) и эмбеддинги (CSV/npz) — отдельно,
// см. комментарий в routes_gallery.py.
export const exportAnnotationsJsonUrl = () => uploadUrl("/api/gallery/export.json");
export const exportAnnotationsCsvUrl = () => uploadUrl("/api/gallery/export.csv");
export const exportEmbeddingsCsvUrl = (model: string) => uploadUrl(`/api/gallery/export_embeddings.csv?model=${encodeURIComponent(model)}`);
export const exportEmbeddingsNpzUrl = (model: string) => uploadUrl(`/api/gallery/export_embeddings.npz?model=${encodeURIComponent(model)}`);

export function searchPhoto(file: File, threshold: number, model?: string) {
  const fd = new FormData();
  fd.append("query", file);
  fd.append("threshold", String(threshold));
  if (model) fd.append("model", model);
  return request<SearchResponse>(uploadUrl("/api/search"), { method: "POST", body: fd });
}

export function groupPhotos(files: FileList | File[], threshold: number, model?: string) {
  const fd = new FormData();
  for (const f of files) fd.append("files", f);
  fd.append("threshold", String(threshold));
  if (model) fd.append("model", model);
  return request<GroupResponse>(uploadUrl("/api/group"), { method: "POST", body: fd });
}
