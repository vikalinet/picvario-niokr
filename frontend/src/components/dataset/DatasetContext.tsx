"use client";

// Общее состояние раздела «Сбор набора»: права использования, список кадров и
// сигналы «набор изменился». Страниц у раздела несколько, а меняется набор из
// любой: загрузка пополняет его, сортировка в фоне раскладывает по группам,
// разметка меняет статусы. Каждая страница подписывается на нужный сигнал и
// перечитывает своё, не зная, кто его подал.

import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

import { type Licence, type ListingItem, datasetApi } from "@/lib/dataset";

interface DatasetState {
  licences: Record<string, Licence>;
  /** Все кадры набора — для счётчиков в меню и сетки проверки. */
  items: ListingItem[];
  /** Меняются, когда пора перечитать список кадров или сводку. */
  listingVersion: number;
  statsVersion: number;
  /** Меняется после загрузки — полоса сортировки опрашивает сервер сразу. */
  uploadVersion: number;
  notifyUploaded: () => void;
  notifySorted: () => void;
  notifySaved: () => void;
  /** Кадр, который надо открыть при переходе в разметку (например, из сетки проверки). */
  pendingOpen: string | null;
  requestOpen: (key: string | null) => void;
}

const DatasetContext = createContext<DatasetState | null>(null);

export function DatasetProvider({ children }: { children: React.ReactNode }) {
  const [licences, setLicences] = useState<Record<string, Licence>>({});
  const [items, setItems] = useState<ListingItem[]>([]);
  const [listingVersion, setListingVersion] = useState(0);
  const [statsVersion, setStatsVersion] = useState(0);
  const [uploadVersion, setUploadVersion] = useState(0);
  const [pendingOpen, requestOpen] = useState<string | null>(null);

  useEffect(() => {
    datasetApi.licences().then(({ licences: data }) => setLicences(data)).catch(() => setLicences({}));
  }, []);

  useEffect(() => {
    let cancelled = false;
    datasetApi.images()
      .then(({ images }) => { if (!cancelled) setItems(images); })
      .catch(() => undefined);
    return () => { cancelled = true; };
  }, [listingVersion]);

  const notifyUploaded = useCallback(() => {
    setListingVersion((value) => value + 1);
    setStatsVersion((value) => value + 1);
    setUploadVersion((value) => value + 1);
  }, []);
  const notifySorted = useCallback(() => {
    setListingVersion((value) => value + 1);
    setStatsVersion((value) => value + 1);
  }, []);
  // Сохранение кадра меняет статус — счётчики в меню и сводку.
  const notifySaved = notifySorted;

  const value = useMemo(
    () => ({
      licences, items, listingVersion, statsVersion, uploadVersion,
      notifyUploaded, notifySorted, notifySaved, pendingOpen, requestOpen,
    }),
    [licences, items, listingVersion, statsVersion, uploadVersion, notifyUploaded, notifySorted, notifySaved, pendingOpen],
  );
  return <DatasetContext.Provider value={value}>{children}</DatasetContext.Provider>;
}

export function useDataset(): DatasetState {
  const state = useContext(DatasetContext);
  if (!state) throw new Error("useDataset вне DatasetProvider");
  return state;
}

/** Группы кадров по итогу сортировки и решению оператора. */
export type Filter = "to_mark" | "no_logo_check" | "unsorted" | "annotated" | "rejected" | "all" | "trash";

export function inFilter(item: ListingItem, filter: Filter): boolean {
  // Корзина — отдельно от всех групп: её кадры не размечают и не проверяют.
  if (filter === "trash") return item.trashed;
  if (item.trashed) return false;
  switch (filter) {
    case "to_mark": return item.status === "pending" && item.auto_logo === true;
    case "no_logo_check": return item.status === "pending" && item.auto_logo === false;
    case "unsorted": return item.status === "pending" && item.auto_logo === null;
    case "annotated": return item.status === "annotated";
    case "rejected": return item.status === "rejected";
    default: return true;
  }
}
