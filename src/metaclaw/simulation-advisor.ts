import fs from "node:fs/promises";
import path from "node:path";
import { writeYaml } from "../utils/yaml-file.mjs";

export type SimulationAdvice = {
  headline: string;
  lines: string[];
  metrics: Record<string, number | string>;
};

type TmmPlotData = {
  frequencies: number[];
  S11_dB?: number[];
  S21_dB?: number[];
  S12_dB?: number[];
  S22_dB?: number[];
};

function parseCsvLine(line: string): string[] {
  const values: string[] = [];
  let current = "";
  let inQuotes = false;

  for (let index = 0; index < line.length; index += 1) {
    const char = line[index];
    if (char === '"') {
      if (inQuotes && line[index + 1] === '"') {
        current += '"';
        index += 1;
      } else {
        inQuotes = !inQuotes;
      }
      continue;
    }
    if (char === "," && !inQuotes) {
      values.push(current);
      current = "";
      continue;
    }
    current += char;
  }

  values.push(current);
  return values;
}

function parseNumeric(value: string | undefined): number | null {
  if (value == null || value.trim() === "") return null;
  const parsed = Number.parseFloat(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function quadraticPeakEstimate(
  frequenciesGHz: number[],
  valuesDb: number[],
  bestIndex: number,
  objective: "min" | "max",
): { frequencyGHz: number; valueDb: number } {
  if (bestIndex <= 0 || bestIndex >= frequenciesGHz.length - 1) {
    return { frequencyGHz: frequenciesGHz[bestIndex], valueDb: valuesDb[bestIndex] };
  }

  // Three-point parabolic peak estimator. We only need x2 and x3
  // (for spacing) plus all three y-values; x1 dropped out during a
  // refactor and was flagged by tsc --noUnusedLocals.
  const x2 = frequenciesGHz[bestIndex];
  const x3 = frequenciesGHz[bestIndex + 1];
  const y1 = valuesDb[bestIndex - 1];
  const y2 = valuesDb[bestIndex];
  const y3 = valuesDb[bestIndex + 1];

  const denominator = y1 - 2 * y2 + y3;
  if (!Number.isFinite(denominator) || Math.abs(denominator) < 1e-12) {
    return { frequencyGHz: x2, valueDb: y2 };
  }

  const delta = 0.5 * (y1 - y3) / denominator;
  if (!Number.isFinite(delta) || Math.abs(delta) > 1) {
    return { frequencyGHz: x2, valueDb: y2 };
  }

  const spacing = x3 - x2;
  const refinedFrequency = x2 + delta * spacing;
  const refinedValue = y2 - 0.25 * (y1 - y3) * delta;

  if (objective === "min") {
    return {
      frequencyGHz: refinedFrequency,
      valueDb: Math.min(refinedValue, y2),
    };
  }

  return {
    frequencyGHz: refinedFrequency,
    valueDb: Math.max(refinedValue, y2),
  };
}

function buildShiftSuggestion(
  targetFrequencyGHz: number | undefined,
  bestFrequencyGHz: number,
  widthMm: number | undefined,
  heightMm: number | undefined,
): string | null {
  if (!targetFrequencyGHz || !Number.isFinite(targetFrequencyGHz) || targetFrequencyGHz <= 0) {
    return null;
  }

  const deltaGHz = bestFrequencyGHz - targetFrequencyGHz;
  if (Math.abs(deltaGHz) < 1e-6) {
    return null;
  }

  const scaleRatio = bestFrequencyGHz / targetFrequencyGHz;
  const percent = Math.abs((scaleRatio - 1) * 100);
  const direction = deltaGHz > 0 ? "increase" : "decrease";

  if (widthMm && heightMm) {
    return (
      `First-order resonance heuristic: ${direction} the lateral cell dimensions by about ` +
      `${percent.toFixed(1)}% (current ${widthMm.toFixed(3)} x ${heightMm.toFixed(3)} mm) ` +
      `to pull the extremum toward ${targetFrequencyGHz.toFixed(3)} GHz.`
    );
  }

  return (
    `First-order resonance heuristic: ${direction} the dominant electrical dimensions by about ` +
    `${percent.toFixed(1)}% to pull the extremum toward ${targetFrequencyGHz.toFixed(3)} GHz.`
  );
}

async function writeAdviceFile(outputDir: string, advice: SimulationAdvice): Promise<void> {
  const advicePath = path.join(outputDir, "advisor-summary.yaml");
  await writeYaml(advicePath, advice, { overwrite: true });
}

export async function buildHfssAdviceFromCsv(
  csvPath: string,
  options: {
    targetFrequencyGHz?: number;
    cellWidthMm?: number;
    cellHeightMm?: number;
    outputDir?: string | null;
  },
): Promise<SimulationAdvice | null> {
  const text = await fs.readFile(csvPath, "utf8");
  const lines = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);

  if (lines.length < 2) {
    return null;
  }

  const headers = parseCsvLine(lines[0]);
  const rows = lines.slice(1).map(parseCsvLine);
  const frequencyIndex = headers.indexOf("Frequency_GHz");
  if (frequencyIndex < 0) {
    return null;
  }

  const frequenciesGHz: number[] = [];
  const traces: Record<string, number[]> = {};
  for (const header of headers) {
    traces[header] = [];
  }

  for (const row of rows) {
    const frequency = parseNumeric(row[frequencyIndex]);
    if (frequency == null) continue;
    frequenciesGHz.push(frequency);
    headers.forEach((header, index) => {
      const numericValue = parseNumeric(row[index]);
      traces[header].push(numericValue ?? Number.NaN);
    });
  }

  const preferredTrace =
    traces.S11_Amplitude_dB && traces.S11_Amplitude_dB.length === frequenciesGHz.length
      ? { key: "S11_Amplitude_dB", objective: "min" as const }
      : traces.S21_Amplitude_dB && traces.S21_Amplitude_dB.length === frequenciesGHz.length
      ? { key: "S21_Amplitude_dB", objective: "max" as const }
      : null;

  if (!preferredTrace) {
    return null;
  }

  const valuesDb = traces[preferredTrace.key];
  const bestIndex = valuesDb.reduce((best, current, index) => {
    if (!Number.isFinite(current)) return best;
    if (!Number.isFinite(valuesDb[best])) return index;
    return preferredTrace.objective === "min"
      ? current < valuesDb[best]
        ? index
        : best
      : current > valuesDb[best]
      ? index
      : best;
  }, 0);

  const refined = quadraticPeakEstimate(
    frequenciesGHz,
    valuesDb,
    bestIndex,
    preferredTrace.objective,
  );
  const targetValue =
    options.targetFrequencyGHz == null
      ? null
      : interpolateAtTarget(frequenciesGHz, valuesDb, options.targetFrequencyGHz);
  const targetLine =
    options.targetFrequencyGHz != null && targetValue != null
      ? `${preferredTrace.key} at ${options.targetFrequencyGHz.toFixed(3)} GHz: ${targetValue.toFixed(2)} dB.`
      : null;
  const shiftLine = buildShiftSuggestion(
    options.targetFrequencyGHz,
    refined.frequencyGHz,
    options.cellWidthMm,
    options.cellHeightMm,
  );

  const advice: SimulationAdvice = {
    headline: "Numerical advisor",
    lines: [
      `${preferredTrace.key} extremum: ${refined.valueDb.toFixed(2)} dB at ${refined.frequencyGHz.toFixed(3)} GHz.`,
      ...(targetLine ? [targetLine] : []),
      ...(shiftLine ? [shiftLine] : []),
    ],
    metrics: {
      trace: preferredTrace.key,
      best_frequency_ghz: refined.frequencyGHz,
      best_value_db: refined.valueDb,
      ...(targetValue != null ? { target_value_db: targetValue } : {}),
    },
  };

  if (options.outputDir) {
    await writeAdviceFile(options.outputDir, advice);
  }

  return advice;
}

function interpolateAtTarget(
  frequenciesGHz: number[],
  valuesDb: number[],
  targetFrequencyGHz: number,
): number | null {
  if (!frequenciesGHz.length || frequenciesGHz.length !== valuesDb.length) return null;
  if (targetFrequencyGHz <= frequenciesGHz[0]) return valuesDb[0];
  if (targetFrequencyGHz >= frequenciesGHz[frequenciesGHz.length - 1]) {
    return valuesDb[valuesDb.length - 1];
  }

  for (let index = 1; index < frequenciesGHz.length; index += 1) {
    const leftFreq = frequenciesGHz[index - 1];
    const rightFreq = frequenciesGHz[index];
    if (targetFrequencyGHz < leftFreq || targetFrequencyGHz > rightFreq) continue;

    const leftValue = valuesDb[index - 1];
    const rightValue = valuesDb[index];
    const ratio = (targetFrequencyGHz - leftFreq) / (rightFreq - leftFreq);
    return leftValue + ratio * (rightValue - leftValue);
  }

  return null;
}

export async function buildTmmAdvice(
  plotData: TmmPlotData,
  options: {
    targetFrequencyGHz?: number;
    outputDir?: string | null;
  },
): Promise<SimulationAdvice | null> {
  const frequenciesGHz = plotData.frequencies ?? [];
  const traces: Array<{ key: keyof TmmPlotData; objective: "min" | "max" }> = [
    { key: "S11_dB", objective: "min" },
    { key: "S21_dB", objective: "max" },
    { key: "S22_dB", objective: "min" },
  ];

  const selected = traces.find((candidate) => {
    const values = plotData[candidate.key];
    return Array.isArray(values) && values.length === frequenciesGHz.length;
  });
  if (!selected) {
    return null;
  }

  const valuesDb = (plotData[selected.key] as number[]).slice();
  const bestIndex = valuesDb.reduce((best, current, index) => {
    if (!Number.isFinite(current)) return best;
    if (!Number.isFinite(valuesDb[best])) return index;
    return selected.objective === "min"
      ? current < valuesDb[best]
        ? index
        : best
      : current > valuesDb[best]
      ? index
      : best;
  }, 0);

  const refined = quadraticPeakEstimate(
    frequenciesGHz,
    valuesDb,
    bestIndex,
    selected.objective,
  );
  const targetValue =
    options.targetFrequencyGHz == null
      ? null
      : interpolateAtTarget(frequenciesGHz, valuesDb, options.targetFrequencyGHz);

  const advice: SimulationAdvice = {
    headline: "Numerical advisor",
    lines: [
      `${String(selected.key)} extremum: ${refined.valueDb.toFixed(2)} dB at ${refined.frequencyGHz.toFixed(3)} GHz.`,
      ...(targetValue != null && options.targetFrequencyGHz != null
        ? [
            `${String(selected.key)} at ${options.targetFrequencyGHz.toFixed(3)} GHz: ` +
              `${targetValue.toFixed(2)} dB.`,
          ]
        : []),
      ...(options.targetFrequencyGHz != null
        ? [
            `Use the frequency offset to tune the next optimization sweep window around ` +
              `${refined.frequencyGHz.toFixed(3)} GHz before expanding back out for bandwidth.`,
          ]
        : []),
    ],
    metrics: {
      trace: String(selected.key),
      best_frequency_ghz: refined.frequencyGHz,
      best_value_db: refined.valueDb,
      ...(targetValue != null ? { target_value_db: targetValue } : {}),
    },
  };

  if (options.outputDir) {
    await writeAdviceFile(options.outputDir, advice);
  }

  return advice;
}
