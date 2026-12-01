"use client";

// Переключатель детектора, кодировщика и режима порогов — порядок как в самом
// конвейере: детектор первой ступени → кодировщик второй → пороги, которые
// калиброваны под пару «детектор + кодировщик». Перенесено из web/app.js
// (loadPresets/handlePresetChange, loadDetectors/handleDetectorChange,
// describePreset, applyDetectorNote) и дополнено переключателем кодировщика,
// которого в старом интерфейсе не было вовсе.

import { Group, Loader, Select, Text } from "@mantine/core";
import { useEffect, useState } from "react";

import { type DetectorInfo, type EncoderInfo, type PresetInfo, detectApi } from "@/lib/detect";

interface Props {
  disabled: boolean;
  /** Детектор, кодировщик или режим сменились — перепроверить последний кадр/пакет. */
  onChanged: () => void;
  onError: (message: string) => void;
}

// Подписи к режимам показывают измеренные характеристики, а не обещания:
// оператор выбирает рабочую точку, зная, чем платит за неё.
function describePreset(preset: PresetInfo | undefined, negativesAvailable: number): string {
  if (!preset) return "";
  const measured = preset.измерено ?? {};
  const percent = (value: number) => `${Math.round(value * 100)} %`;
  const wanted = preset.негативов ?? 0;
  const negatives = Math.min(wanted, negativesAvailable);
  if (wanted > 0 && negatives === 0) {
    return "точность и полнота не измерены для этой установки · фоновых прототипов нет — выполните scripts/mine_negatives.py";
  }
  const frames = measured.кадров ?? 1200;
  const parts = [
    measured.precision != null ? `точность ${percent(measured.precision)}` : null,
    measured.recall != null ? `полнота ${percent(measured.recall)}` : null,
    negatives > 0 ? `${negatives} фоновых прототипов` : "без фоновых прототипов",
    `измерено на ${frames} реальных кадрах`,
  ].filter(Boolean);
  return parts.join(" · ");
}

export function PresetDetectorSelect({ disabled, onChanged, onError }: Props) {
  const [presets, setPresets] = useState<PresetInfo[]>([]);
  const [preset, setPreset] = useState<string | null>(null);
  const [negativesAvailable, setNegativesAvailable] = useState(0);
  const [detectors, setDetectors] = useState<DetectorInfo[]>([]);
  const [detector, setDetector] = useState<string | null>(null);
  const [encoders, setEncoders] = useState<EncoderInfo[]>([]);
  const [encoder, setEncoder] = useState<string | null>(null);
  const [hidden, setHidden] = useState({ preset: false, detector: false, encoder: false });
  // Какой переключатель сейчас ждёт ответ сервера: смена детектора грузит
  // модель (секунды при первом переключении), смена кодировщика вдобавок
  // перерегистрирует все бренды — без отметки занятости селект выглядел бы
  // зависшим, а не отвечающим на клик.
  const [switching, setSwitching] = useState<"detector" | "encoder" | "preset" | null>(null);

  const loadPresets = () =>
    detectApi.listPresets()
      .then((response) => {
        setPresets(response.presets);
        setPreset(response.current);
        setNegativesAvailable(response.негативов_доступно);
      })
      // Выбор режима — удобство, а не обязательная часть: без него страница работает.
      .catch(() => setHidden((value) => ({ ...value, preset: true })));

  useEffect(() => {
    void loadPresets();
    detectApi.listDetectors()
      .then((response) => {
        setDetectors(response.detectors);
        setDetector(response.current);
      })
      .catch(() => setHidden((value) => ({ ...value, detector: true })));
    detectApi.listEncoders()
      .then((response) => {
        setEncoders(response.encoders);
        setEncoder(response.current);
      })
      .catch(() => setHidden((value) => ({ ...value, encoder: true })));
  }, []);

  const changeDetector = async (name: string | null) => {
    if (!name) return;
    setDetector(name);
    setSwitching("detector");
    try {
      await detectApi.setDetector(name);
      // Исследовательские режимы рассчитаны на определённый детектор: список
      // и — если текущий режим стал недопустим — сам выбранный режим могут
      // измениться на стороне сервиса (pipeline.set_detector).
      await loadPresets();
      onChanged();
    } catch (error) {
      onError((error as Error).message);
      detectApi.listDetectors().then((response) => setDetector(response.current)).catch(() => undefined);
    } finally {
      setSwitching(null);
    }
  };

  const changeEncoder = async (name: string | null) => {
    if (!name) return;
    setEncoder(name);
    setSwitching("encoder");
    try {
      await detectApi.setEncoder(name);
      // Пороги — по паре «режим + кодировщик»: после смены кодировщика те же
      // числа означают другое, список и измеренные значения надо перечитать.
      await loadPresets();
      onChanged();
    } catch (error) {
      onError((error as Error).message);
      detectApi.listEncoders().then((response) => setEncoder(response.current)).catch(() => undefined);
    } finally {
      setSwitching(null);
    }
  };

  const changePreset = async (name: string | null) => {
    if (!name) return;
    setPreset(name);
    setSwitching("preset");
    try {
      await detectApi.setPreset(name);
      onChanged();
    } catch (error) {
      onError((error as Error).message);
    } finally {
      setSwitching(null);
    }
  };

  // Дообученные на QMUL (лицензия — некоммерческое исследование, не для
  // поставки) выделяются отдельно: при показе заказчику выбор детектора
  // должен быть виден сразу, а не только в тексте пояснения.
  const currentDetector = detectors.find((item) => item.id === detector);
  const currentEncoder = encoders.find((item) => item.id === encoder);
  const currentPreset = presets.find((item) => item.id === preset);

  return (
    <Group align="flex-start" gap="lg" wrap="wrap">
      {!hidden.detector && (
        <div>
          <Select
            label="Детектор (1 ступень)"
            data={detectors.map((item) => ({ value: item.id, label: item.доступен ? item.название : `${item.название} — нет весов`, disabled: !item.доступен }))}
            value={detector} onChange={changeDetector} disabled={disabled || switching !== null} w={260} allowDeselect={false}
            rightSection={switching === "detector" ? <Loader size="xs" /> : undefined}
          />
          <Text size="xs" c={currentDetector?.исследование ? "orange" : "dimmed"} maw={300}>
            {currentDetector?.пояснение}
          </Text>
        </div>
      )}
      {!hidden.encoder && (
        <div>
          <Select
            label="Кодировщик (2 ступень)"
            data={encoders.map((item) => ({ value: item.id, label: item.откалиброван ? item.название : `${item.название} — не откалиброван`, disabled: !item.откалиброван }))}
            value={encoder} onChange={changeEncoder} disabled={disabled || switching !== null} w={260} allowDeselect={false}
            rightSection={switching === "encoder" ? <Loader size="xs" /> : undefined}
          />
          <Text size="xs" c={currentEncoder?.откалиброван ? "dimmed" : "orange"} maw={300}>
            {currentEncoder?.пояснение}
          </Text>
        </div>
      )}
      {!hidden.preset && (
        <div>
          <Select
            label="Режим (пороги)" data={presets.map((item) => ({ value: item.id, label: item.название }))}
            value={preset} onChange={changePreset} disabled={disabled || switching !== null} w={220} allowDeselect={false}
            rightSection={switching === "preset" ? <Loader size="xs" /> : undefined}
          />
          <Text size="xs" c="dimmed" maw={300}>{describePreset(currentPreset, negativesAvailable)}</Text>
        </div>
      )}
    </Group>
  );
}
