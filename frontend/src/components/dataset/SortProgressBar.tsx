"use client";

// Ход первого этапа — автоматической сортировки «с логотипом / без» — внизу
// экрана. Сортировка идёт на сервере в фоне; полоса опрашивает её и не мешает
// начинать разметку уже рассортированных фото, не дожидаясь конца.

import { Button, Group, Paper, Progress, Text } from "@mantine/core";
import { useEffect, useRef, useState } from "react";

import { formatNumber } from "@/lib/api";
import { type SortJob, type SortingStats, datasetApi } from "@/lib/dataset";

import classes from "./SortProgressBar.module.css";

// Пока сортировка идёт — часто, иначе редко: новая загрузка сама её запускает,
// и полоса должна это заметить без перезагрузки страницы.
const POLL_RUNNING_MS = 2000;
const POLL_IDLE_MS = 10000;
// Как часто перечитывать список кадров по ходу сортировки: он показывает, в
// какую группу попало фото.
const LISTING_REFRESH_EVERY = 10;

interface Props {
  /** Меняется после загрузки — опросить сразу, не дожидаясь очередного круга. */
  version: number;
  /** Вызывается, когда рассортированы новые фото: пора обновить список и сводку. */
  onProgress: () => void;
}

function formatEta(seconds: number | null): string {
  if (seconds === null) return "";
  if (seconds < 60) return "меньше минуты";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `~${minutes} мин`;
  return `~${Math.floor(minutes / 60)} ч ${minutes % 60} мин`;
}

export function SortProgressBar({ version, onProgress }: Props) {
  const [job, setJob] = useState<SortJob | null>(null);
  const [stats, setStats] = useState<SortingStats | null>(null);
  const reportedDone = useRef(0);
  const wasRunning = useRef(false);
  const onProgressRef = useRef(onProgress);
  useEffect(() => { onProgressRef.current = onProgress; }, [onProgress]);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const data = await datasetApi.sortStatus();
        if (cancelled) return;
        setJob(data.job);
        setStats(data.stats);
        const finished = wasRunning.current && !data.job.running;
        if (data.job.done - reportedDone.current >= LISTING_REFRESH_EVERY || finished) {
          reportedDone.current = data.job.done;
          onProgressRef.current();
        }
        if (!data.job.running) reportedDone.current = 0;
        wasRunning.current = data.job.running;
        timer = setTimeout(poll, data.job.running ? POLL_RUNNING_MS : POLL_IDLE_MS);
      } catch {
        if (!cancelled) timer = setTimeout(poll, POLL_IDLE_MS);
      }
    };
    void poll();
    return () => { cancelled = true; clearTimeout(timer); };
  }, [version]);

  if (!job || !stats) return null;
  const sorted = stats.с_логотипом + stats.без_логотипа;
  // Нечего показывать: набор пуст и сортировка не идёт.
  if (!job.running && !sorted && !stats.не_рассортировано) return null;

  const percent = job.total ? (job.done / job.total) * 100 : 100;

  return (
    <Paper className={classes.bar} shadow="md" withBorder>
      <Group justify="space-between" wrap="nowrap" gap="md">
        <div className={classes.text}>
          {job.running ? (
            <Text size="sm" fw={600}>
              Этап 1 — сортировка: {formatNumber(job.done)} из {formatNumber(job.total)}
              <Text span size="sm" c="dimmed" fw={400}>
                {" "}· осталось {formatEta(job.eta_seconds)}{job.current ? ` · ${job.current}` : ""}
              </Text>
            </Text>
          ) : (
            <Text size="sm" fw={600}>
              Этап 1 — сортировка {stats.не_рассортировано ? "приостановлена" : "завершена"}
            </Text>
          )}
          <Text size="xs" c="dimmed">
            с логотипом {formatNumber(stats.с_логотипом)} · без логотипа {formatNumber(stats.без_логотипа)}
            {stats.не_рассортировано ? ` · ещё не рассортировано ${formatNumber(stats.не_рассортировано)}` : ""}
            {stats.сбой ? ` · не прочитано ${formatNumber(stats.сбой)}` : ""}
            {stats.полнота !== null
              ? ` · по проверенным оператором: найдено ${Math.round(stats.полнота * 100)} % фото с логотипом`
              : ""}
          </Text>
          {job.error && <Text size="xs" c="red">Сортировка остановилась: {job.error}</Text>}
        </div>
        {!job.running && stats.не_рассортировано > 0 && (
          <Button size="xs" variant="light" onClick={() => void datasetApi.sortStart().then(() => setJob({ ...job, running: true }))}>
            Досортировать
          </Button>
        )}
      </Group>
      {job.running && <Progress value={percent} size="sm" mt={6} animated />}
    </Paper>
  );
}
