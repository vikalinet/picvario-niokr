"use client";

// Список брендов — общий для разделов «Логотипы» (регистрация) и «Проверка»
// (нужен, чтобы понять, есть ли что искать): раздел «Проверка» не должен
// заново запрашивать список сам, если он уже есть в «Логотипах».

import { createContext, useContext, useEffect, useState } from "react";

import { type LogoClass, detectApi } from "@/lib/detect";

interface DetectContextValue {
  classes: LogoClass[];
  refreshClasses: () => void;
}

const DetectCtx = createContext<DetectContextValue | null>(null);

export function DetectProvider({ children }: { children: React.ReactNode }) {
  const [classes, setClasses] = useState<LogoClass[]>([]);
  const refreshClasses = () => {
    detectApi.listClasses().then(setClasses).catch(() => undefined);
  };
  useEffect(refreshClasses, []);

  return <DetectCtx.Provider value={{ classes, refreshClasses }}>{children}</DetectCtx.Provider>;
}

export function useDetect(): DetectContextValue {
  const ctx = useContext(DetectCtx);
  if (!ctx) throw new Error("useDetect используется только внутри DetectProvider (DetectShell)");
  return ctx;
}
