import { DatasetShell } from "@/components/dataset/DatasetShell";

export default function DatasetLayout({ children }: { children: React.ReactNode }) {
  return <DatasetShell>{children}</DatasetShell>;
}
