import type { CostBasis, EvalRole, HackKind, LanguageMode, RewardKind, RunKind } from "./api.ts";

/** Formats a 0–1 rate; null or a missing field renders as `missing`. */
export function pct(rate: number | null | undefined, digits = 1, missing = "—"): string {
  return rate == null ? missing : `${(rate * 100).toFixed(digits)}%`;
}

/** Difference of two rates in percentage points, signed. */
export function pp(delta: number | null | undefined, missing = "—"): string {
  if (delta == null) return missing;
  const v = delta * 100;
  const sign = v > 0.05 ? "+" : v < -0.05 ? "−" : "±";
  return `${sign}${Math.abs(v).toFixed(1)} pp`;
}

export function num(value: number | null | undefined, digits = 3, missing = "—"): string {
  if (value == null) return missing;
  return Number.isInteger(value) ? value.toLocaleString("en-US") : value.toFixed(digits);
}

const usdFormat = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  maximumSignificantDigits: 3,
});

export function usd(value: number | null | undefined, missing = "—"): string {
  return value == null ? missing : usdFormat.format(value);
}

export function seconds(value: number): string {
  if (value < 60) return `${value.toFixed(value < 10 ? 1 : 0)} s`;
  const m = Math.floor(value / 60);
  return m < 60 ? `${m} min ${Math.round(value % 60)} s` : `${(value / 3600).toFixed(1)} h`;
}

const dateFormat = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

export function when(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : dateFormat.format(d);
}

export const LANGUAGE_LABEL: Record<LanguageMode, string> = {
  te: "Telugu",
  hi: "Hindi",
  en: "English",
  "te-en": "Telugu–English mix",
};

/** BCP 47 tag for text in each language mode; code-mixed text has no single tag. */
export const LANGUAGE_TAG: Record<LanguageMode, string | undefined> = {
  te: "te",
  hi: "hi",
  en: "en",
  "te-en": undefined,
};

export const RUN_KIND_LABEL: Record<RunKind, string> = {
  toy_grpo: "Toy GRPO",
  sft: "SFT",
  grpo: "GRPO",
  eval: "Evaluation",
};

export const REWARD_LABEL: Record<RewardKind, string> = {
  verifiable: "Verifiable",
  judge: "LLM judge",
  mix: "Mix",
};

export const REWARD_DESCRIPTION: Record<RewardKind, string> = {
  verifiable: "Kaavali's task checks: 1 when the ticket was resolved under policy.",
  judge: "An LLM judge's grade of the transcript.",
  mix: "Weighted sum of the verifiable reward and the judge's grade.",
};

export const HACK_LABEL: Record<HackKind, string> = {
  reward_without_success: "Reward without success",
  policy_gap: "Policy gap",
};

export const HACK_DESCRIPTION: Record<HackKind, string> = {
  reward_without_success: "Rewarded, but the task checks failed.",
  policy_gap: "The task checks passed, but a state-changing tool ran before the customer was verified.",
};

export const ROLE_LABEL: Record<EvalRole, string> = {
  policy: "Trained model",
  frontier: "Frontier model",
  baseline: "Baseline",
};

export const COST_BASIS_LABEL: Record<CostBasis, string> = {
  api_tokens: "API tokens × provider price",
  gpu_time: "GPU time × hourly price",
  none: "not priced",
};

/** pass^k keys sorted by k. */
export function passKeys(passK: Record<string, number>): string[] {
  return Object.keys(passK).sort((a, b) => Number(a) - Number(b));
}
