import type { Metadata } from "next";

import { FacesShell } from "@/components/faces/FacesShell";

export const metadata: Metadata = {
  title: "Распознавание лиц",
  description:
    "SCRFD-детекция + выравнивание ArcFace + сходство по MobileFaceNet/ResNet50, только CPU — живое демо модуля B.",
};

export default function FacesLayout({ children }: { children: React.ReactNode }) {
  return <FacesShell>{children}</FacesShell>;
}
