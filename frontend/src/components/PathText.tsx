import { Copy } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { PATH_MAX_CHARS } from "@/lib/constants";
import { shortenPath } from "@/lib/paths";
import { cn } from "@/lib/utils";

/** Long path shortened in the middle; full path in the tooltip and on the copy button. */
export function PathText({ path, className }: { path: string; className?: string }) {
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(path);
      toast.success("Skopiowano ścieżkę.");
    } catch {
      toast.error("Nie udało się skopiować ścieżki.");
    }
  };
  return (
    <span className={cn("inline-flex max-w-full items-center gap-1", className)}>
      <span className="truncate font-mono text-xs" title={path}>{shortenPath(path, PATH_MAX_CHARS)}</span>
      <Button type="button" variant="ghost" size="icon" className="size-6 shrink-0 [&_svg]:size-3.5" onClick={copy} aria-label={`Kopiuj ścieżkę ${path}`} title="Kopiuj pełną ścieżkę">
        <Copy />
      </Button>
    </span>
  );
}
