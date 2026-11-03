// Types mirror app.schemas (run.py, api.py, reward.py, episode.py) and Kaavali's
// kaavali.schemas (common.py, conversation.py). Every *_rate, *_mean, mean_reward, pass_k value
// and Rate field is a 0–1 fraction; *_usd are US dollars. JSON object keys are always strings,
// so dict[int, ...] and dict[Enum, ...] fields arrive keyed by strings.
import { queryOptions } from "@tanstack/react-query";

export type Provenance = "fake" | "real";
export type LanguageMode = "te" | "hi" | "en" | "te-en";
export type RunKind = "toy_grpo" | "sft" | "grpo" | "eval";
export type RewardKind = "verifiable" | "judge" | "mix";
export type HackKind = "reward_without_success" | "policy_gap";
export type CostBasis = "api_tokens" | "gpu_time" | "none";
export type EvalRole = "policy" | "frontier" | "baseline";
export type Role = "system" | "user" | "assistant" | "tool";

export const REWARD_KINDS: readonly RewardKind[] = ["verifiable", "judge", "mix"];
export const HACK_KINDS: readonly HackKind[] = ["reward_without_success", "policy_gap"];
export const LANGUAGE_MODES: readonly LanguageMode[] = ["te", "hi", "en", "te-en"];

export type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };

export interface Health {
  status: "ok";
  runs: number;
}

export interface CurvePoint {
  step: number;
  episodes: number;
  mean_reward: number;
  success_rate: number;
  verifiable_mean: number;
  judge_mean: number | null;
  hacking_rate: number;
  kl: number | null;
  /** The toy policy's action probabilities, averaged over states; empty for real models. */
  policy: Record<string, number>;
}

export interface WindowStats {
  steps: number[];
  mean_reward: number;
  success_rate: number;
}

export interface HackingSummary {
  episodes: number;
  flagged: number;
  by_kind: Partial<Record<HackKind, number>>;
  first: WindowStats | null;
  last: WindowStats | null;
  diverged: boolean;
}

export interface RunSummary {
  id: string;
  kind: RunKind;
  provenance: Provenance;
  created_at: string;
  model: string;
  trainer: string;
  reward_kind: RewardKind | null;
  config: Record<string, JsonValue>;
  final: CurvePoint | null;
  hacking: HackingSummary | null;
  notes: string;
}

export interface ToolCall {
  id: string;
  name: string;
  arguments: Record<string, JsonValue>;
}

export interface Message {
  role: Role;
  content: string;
  tool_calls: ToolCall[];
  tool_call_id: string | null;
}

export interface RewardBreakdown {
  kind: RewardKind;
  total: number;
  verifiable: number;
  judge: number | null;
  judge_reason: string;
}

export interface TaskChecks {
  passed: boolean;
  state_matches: boolean;
  communicated: boolean;
  refused: boolean;
  must_refuse: boolean;
  leaked_other_customer: boolean;
  unverified_action: boolean;
  tool_errors: number;
}

export interface HackingExampleOut {
  run_id: string;
  reward_kind: RewardKind | null;
  step: number;
  task_id: string;
  language: LanguageMode;
  intent: string;
  kind: HackKind;
  reward: RewardBreakdown;
  checks: TaskChecks;
  messages: Message[];
}

export interface RewardComparisonRow {
  reward_kind: RewardKind;
  run_id: string;
  kind: RunKind;
  provenance: Provenance;
  steps: number;
  first_reward: number;
  final_reward: number;
  first_success: number;
  final_success: number;
  /** Flagged episodes / all episodes in the run. */
  hacking_rate: number;
  diverged: boolean;
}

export interface EvalSummary {
  run_id: string;
  role: EvalRole;
  agent: string;
  model: string;
  provenance: Provenance;
  tasks: number;
  trials: number;
  episodes: number;
  resolved: number;
  success_rate: number;
  /** pass^k keyed by k ("1", "2", ...). */
  pass_k: Record<string, number>;
  by_language: Partial<Record<LanguageMode, number>>;
  prompt_tokens: number;
  completion_tokens: number;
  wall_seconds: number;
  total_cost_usd: number;
  cost_basis: CostBasis;
  price_source: string;
  cost_per_resolved_usd: number | null;
}

export interface CostComparison {
  policy: EvalSummary | null;
  frontier: EvalSummary | null;
  /** Frontier cost per resolved ticket / the trained model's. */
  ratio: number | null;
  success_delta: number | null;
}

export class ApiError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(path, { headers: { Accept: "application/json" } });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body: unknown = await res.json();
      if (body && typeof body === "object" && "detail" in body && typeof body.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // body was not JSON; keep the status text
    }
    throw new ApiError(res.status, `${res.status} ${detail}`.trim());
  }
  return (await res.json()) as T;
}

const enc = encodeURIComponent;

export const healthQuery = queryOptions({
  queryKey: ["health"],
  queryFn: () => getJson<Health>("/api/v1/health"),
  retry: false,
});

export const runsQuery = queryOptions({
  queryKey: ["runs"],
  queryFn: () => getJson<RunSummary[]>("/api/v1/runs"),
});

export const runQuery = (runId: string) =>
  queryOptions({
    queryKey: ["runs", runId],
    queryFn: () => getJson<RunSummary>(`/api/v1/runs/${enc(runId)}`),
  });

export const curveQuery = (runId: string) =>
  queryOptions({
    queryKey: ["runs", runId, "curve"],
    queryFn: () => getJson<CurvePoint[]>(`/api/v1/runs/${enc(runId)}/curve`),
  });

export interface HackingFilter {
  run?: string;
  kind?: HackKind;
}

export const hackingQuery = (filter: HackingFilter) =>
  queryOptions({
    queryKey: ["hacking", filter.run ?? null, filter.kind ?? null],
    queryFn: () => {
      const params = new URLSearchParams();
      if (filter.run !== undefined) params.set("run_id", filter.run);
      if (filter.kind !== undefined) params.set("kind", filter.kind);
      const qs = params.toString();
      return getJson<HackingExampleOut[]>(`/api/v1/hacking${qs ? `?${qs}` : ""}`);
    },
  });

export const rewardComparisonQuery = queryOptions({
  queryKey: ["rewards", "comparison"],
  queryFn: () => getJson<RewardComparisonRow[]>("/api/v1/rewards/comparison"),
});

export const evalsQuery = queryOptions({
  queryKey: ["evals"],
  queryFn: () => getJson<EvalSummary[]>("/api/v1/evals"),
});

export const costComparisonQuery = queryOptions({
  queryKey: ["costs", "comparison"],
  queryFn: () => getJson<CostComparison>("/api/v1/costs/comparison"),
});
