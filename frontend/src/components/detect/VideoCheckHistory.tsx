"use client";

// Раздел «История» → «Видео» — сохранённые результаты проверки записей:
// компактное mp4-превью самой записи (если сервер смог его сделать), кадры с
// находками и отчёт по экспозиции бренда. При разборе сервер перекодирует
// запись в mp4 (video/preview.py), поэтому история играет её плавно тем же
// проигрывателем, что и вкладка «Обработка видео». У старых проверок превью
// нет — для них остаётся покадровый FramePlayer.

import { ActionIcon, Card, Group, Modal, Stack, Text, Tooltip } from "@mantine/core";
import { useEffect, useState } from "react";

import { type VideoCheckDetail, type VideoCheckSummary, detectApi, formatDuration } from "@/lib/detect";

import { ExposureTable, SmoothVideoPlayer, toPlayerFrame } from "./VideoDetect";
import { FramePlayer } from "./FramePlayer";

export function VideoCheckHistory() {
  const [checks, setChecks] = useState<VideoCheckSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [openId, setOpenId] = useState<string | null>(null);
  const [detail, setDetail] = useState<VideoCheckDetail | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  // Браузер не открыл mp4 — показываем покадрово, как раньше: деградация
  // вместо ошибки. Сбрасывается при открытии другой проверки.
  const [smoothFailed, setSmoothFailed] = useState(false);

  // Новый openId — сброс деталей прямо в теле рендера (не в эффекте): тот же
  // приём, что у draftFor в BoxCanvas / framesFor в FramePlayer.
  const [detailForId, setDetailForId] = useState(openId);
  if (detailForId !== openId) {
    setDetailForId(openId);
    setDetail(null);
    setDetailError(null);
    setSmoothFailed(false);
  }

  const load = () =>
    detectApi.listVideoChecks()
      .then((response) => setChecks(response.checks))
      .catch((requestError) => setError((requestError as Error).message));

  useEffect(() => void load(), []);

  useEffect(() => {
    if (!openId) return;
    detectApi.videoCheckDetail(openId)
      .then(setDetail)
      .catch((requestError) => setDetailError((requestError as Error).message));
  }, [openId]);

  const deleteCheck = async (id: string) => {
    try {
      await detectApi.deleteVideoCheck(id);
      setChecks((previous) => previous?.filter((item) => item.id !== id) ?? previous);
    } catch (requestError) {
      setError((requestError as Error).message);
    }
  };

  if (error) return <Text c="red">{error}</Text>;
  if (checks === null) return <Text c="dimmed">Загрузка…</Text>;
  if (checks.length === 0) return <Text c="dimmed" py="lg">Пока ничего не сохранено — проверьте видео на вкладке «Обработка видео».</Text>;

  return (
    <Stack gap="sm">
      {checks.map((item) => (
        <Card key={item.id} withBorder padding="sm" onClick={() => setOpenId(item.id)} style={{ cursor: "pointer" }}>
          <Group justify="space-between" wrap="nowrap">
            <div>
              <Text size="sm" fw={500}>{item.source_name}</Text>
              <Text size="xs" c="dimmed">
                {describeExposure(item)} · {item.detector}/{item.encoder}/{item.preset} ·{" "}
                {new Date(item.created_at).toLocaleString("ru-RU")}
              </Text>
            </div>
            <Tooltip label="Убрать из истории">
              <ActionIcon
                variant="subtle" color="red" size="sm"
                onClick={(event) => { event.stopPropagation(); void deleteCheck(item.id); }}
                aria-label="Убрать из истории"
              >
                ✕
              </ActionIcon>
            </Tooltip>
          </Group>
        </Card>
      ))}

      <Modal opened={openId != null} onClose={() => setOpenId(null)} title="Сохранённая проверка видео" size="lg">
        {detailError && <Text c="red">{detailError}</Text>}
        {!detailError && !detail && <Text c="dimmed">Загрузка…</Text>}
        {detail && (
          <Stack gap="sm">
            {detail.has_video && !smoothFailed ? (
              <SmoothVideoPlayer
                src={detectApi.videoCheckVideoUrl(detail.id)}
                frames={detail.frames}
                height="55vh"
                onFailed={() => setSmoothFailed(true)}
              />
            ) : (
              <>
                <FramePlayer frames={detail.frames.map(toPlayerFrame)} maxHeight="55vh" autoplay={false} />
                {!detail.has_video && (
                  <Text size="xs" c="dimmed">
                    Видео для этой проверки не сохранено — покадровый просмотр.
                  </Text>
                )}
              </>
            )}
            {detail.exposure_report && <ExposureTable report={detail.exposure_report} />}
          </Stack>
        )}
      </Modal>
    </Stack>
  );
}

function describeExposure(item: VideoCheckSummary): string {
  if (!item.exposure_report || !item.exposure_report.exposures.length) return "ничего не найдено";
  return item.exposure_report.exposures
    .map((e) => `${e.class_name} ${formatDuration(e.duration_ms)}`)
    .join(", ");
}
