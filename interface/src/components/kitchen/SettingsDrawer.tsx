import { motion } from "framer-motion";
import { X, SlidersHorizontal, RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { DEFAULT_SETTINGS, type Settings } from "@/mock/mockEngine";

export function SettingsDrawer({
  settings,
  onChange,
  onClose,
  narratorEnabled = true,
  onNarrator,
  onAdaptiveToggle,
}: {
  settings: Settings;
  onChange: (s: Settings) => void;
  onClose: () => void;
  narratorEnabled?: boolean;
  onNarrator?: (enabled: boolean) => void;
  onAdaptiveToggle?: (enabled: boolean) => void;
}) {
  const controls: {
    key: keyof Omit<Settings, "rush" | "nChefs" | "adaptive">;
    label: string;
    min: number;
    max: number;
    unit: string;
  }[] = [
    { key: "arrivalRate", label: "Order arrival interval", min: 10, max: 60, unit: " steps" },
    { key: "customers", label: "Maximum customers", min: 1, max: 6, unit: "" },
    { key: "patienceMin", label: "Minimum patience", min: 30, max: 180, unit: " steps" },
    {
      key: "patienceMax",
      label: "Maximum patience",
      min: settings.patienceMin,
      max: 240,
      unit: " steps",
    },
    { key: "burnTime", label: "Burn time", min: 2, max: 30, unit: " steps" },
    { key: "intensity", label: "Rush intensity", min: 1, max: 4, unit: "×" },
    { key: "episodeLimit", label: "Episode time limit", min: 60, max: 600, unit: " steps" },
  ];
  return (
    <motion.aside
      className="drawer left glass"
      initial={{ x: -380, opacity: 0 }}
      animate={{ x: 0, opacity: 1 }}
      exit={{ x: -380, opacity: 0 }}
      transition={{ type: "spring", damping: 30, stiffness: 250 }}
      aria-label="Settings"
    >
      <div className="panel-header">
        <div>
          <div className="eyebrow flex gap-2 items-center">
            <SlidersHorizontal size={12} /> Kitchen conditions
          </div>
          <h2>Settings</h2>
        </div>
        <Button
          variant="ghost"
          size="icon"
          title="Close settings"
          aria-label="Close settings"
          onClick={onClose}
        >
          <X />
        </Button>
      </div>
      {controls.map((control) => (
        <div className="setting-row" key={control.key}>
          <label className="setting-label" htmlFor={control.key}>
            {control.label}
            <output>
              {settings[control.key]}
              {control.unit}
            </output>
          </label>
          <input
            id={control.key}
            aria-label={control.label}
            type="range"
            min={control.min}
            max={control.max}
            step="1"
            value={settings[control.key]}
            disabled={Boolean(settings.adaptive) && ["arrivalRate", "patienceMin", "patienceMax", "burnTime"].includes(control.key)}
            onChange={(e) => onChange({ ...settings, [control.key]: Number(e.target.value) })}
          />
        </div>
      ))}
      <div className="space-y-4 border-t border-border pt-5 mb-6">
        <div className="flex items-center justify-between">
          <div>
            <label htmlFor="adaptive" className="text-sm font-extrabold">
              Adaptive difficulty
            </label>
            <p className="text-[11px] text-muted-foreground">
              Auto-tunes arrival, patience &amp; burn time
            </p>
          </div>
          <Switch
            id="adaptive"
            checked={Boolean(settings.adaptive)}
            onCheckedChange={(adaptive) => {
              if (onAdaptiveToggle) onAdaptiveToggle(adaptive);
              else onChange({ ...settings, adaptive });
            }}
          />
        </div>
        <div className="flex items-center justify-between">
          <label htmlFor="rush" className="text-sm font-extrabold">
            Rush hour
          </label>
          <Switch
            id="rush"
            checked={settings.rush}
            onCheckedChange={(rush) => onChange({ ...settings, rush })}
          />
        </div>
        <div className="flex items-center justify-between">
          <label htmlFor="two-chefs" className="text-sm font-extrabold">
            Two chefs (MARL)
          </label>
          <Switch
            id="two-chefs"
            checked={(settings.nChefs ?? 1) === 2}
            onCheckedChange={(two) => onChange({ ...settings, nChefs: two ? 2 : 1 })}
          />
        </div>
        {onNarrator && (
          <div className="flex items-center justify-between">
            <label htmlFor="narrator" className="text-sm font-extrabold">
              Spoken narrator
            </label>
            <Switch id="narrator" checked={narratorEnabled} onCheckedChange={onNarrator} />
          </div>
        )}
      </div>
      <Button
        variant="outline"
        className="w-full"
        onClick={() => onChange({ ...DEFAULT_SETTINGS })}
      >
        <RotateCcw />
        Reset to defaults
      </Button>
    </motion.aside>
  );
}
