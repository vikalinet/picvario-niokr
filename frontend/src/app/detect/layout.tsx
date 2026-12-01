import { DetectShell } from "@/components/detect/DetectShell";

export default function DetectLayout({ children }: { children: React.ReactNode }) {
  return <DetectShell>{children}</DetectShell>;
}
