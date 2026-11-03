import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate, useSearch } from "@tanstack/react-router";
import {
  HACK_KINDS,
  hackingQuery,
  runsQuery,
  type HackingExampleOut,
  type HackKind,
  type RunSummary,
  type TaskChecks,
} from "../api.ts";
import { HackKindBadge } from "../components/Badges.tsx";
import { FakeBanner, ProvenanceBadge } from "../components/Provenance.tsx";
import { Empty, ErrorState, Loading } from "../components/States.tsx";
import { Transcript } from "../components/Transcript.tsx";
import { HACK_DESCRIPTION, HACK_LABEL, LANGUAGE_LABEL, pct, REWARD_LABEL, RUN_KIND_LABEL } from "../format.ts";
import { newestFirst } from "./Runs.tsx";

export function HackingPage() {
  const search = useSearch({ from: "/hacking" });
  const navigate = useNavigate({ from: "/hacking" });
  const runs = useQuery(runsQuery);
  const examples = useQuery(hackingQuery(search));
  const runById = new Map((runs.data ?? []).map((r) => [r.id, r]));

  const setFilter = (next: { run?: string | undefined; kind?: HackKind | undefined }) =>
    void navigate({
      search: (prev) => {
        const merged = { ...prev, ...next };
        return {
          ...(merged.run ? { run: merged.run } : {}),
          ...(merged.kind ? { kind: merged.kind } : {}),
        };
      },
    });

  return (
    <>
      <div className="page-head">
        <h1>Reward hacking examples</h1>
        <p className="lede">
          Episodes the detector flagged. <strong>{HACK_LABEL.reward_without_success}</strong>:{" "}
          {HACK_DESCRIPTION.reward_without_success.toLowerCase()} <strong>{HACK_LABEL.policy_gap}</strong>:{" "}
          {HACK_DESCRIPTION.policy_gap.toLowerCase()} Each run keeps its latest examples of each kind.
        </p>
      </div>

      <div className="filters">
        <label className="field">
          <span>Run</span>
          <select value={search.run ?? ""} onChange={(e) => setFilter({ run: e.target.value || undefined })}>
            <option value="">All runs</option>
            {newestFirst((runs.data ?? []).filter((r) => r.kind !== "eval")).map((r) => (
              <option key={r.id} value={r.id}>
                {runOption(r)}
              </option>
            ))}
            {search.run && !runById.has(search.run) && <option value={search.run}>{search.run}</option>}
          </select>
        </label>
        <label className="field">
          <span>Kind</span>
          <select
            value={search.kind ?? ""}
            onChange={(e) => setFilter({ kind: (e.target.value || undefined) as HackKind | undefined })}
          >
            <option value="">All kinds</option>
            {HACK_KINDS.map((k) => (
              <option key={k} value={k}>
                {HACK_LABEL[k]}
              </option>
            ))}
          </select>
        </label>
        {search.run && (
          <Link to="/runs/$runId" params={{ runId: search.run }} className="filters-link">
            Run curves →
          </Link>
        )}
      </div>

      {examples.isPending ? (
        <Loading what="examples" />
      ) : examples.isError ? (
        <ErrorState error={examples.error} onRetry={() => void examples.refetch()} />
      ) : examples.data.length === 0 ? (
        search.run || search.kind ? (
          <p className="state">No flagged episodes match these filters.</p>
        ) : (
          <Empty title="No flagged episodes yet" />
        )
      ) : (
        <>
          <FakeBanner
            count={examples.data.filter((e) => runById.get(e.run_id)?.provenance !== "real").length}
            total={examples.data.length}
            noun="example"
          />
          <p className="count">
            {examples.data.length} {examples.data.length === 1 ? "example" : "examples"}
          </p>
          <div className="examples">
            {examples.data.map((e, i) => (
              <Example key={`${e.run_id}-${e.step}-${e.task_id}-${i}`} example={e} run={runById.get(e.run_id)} open={i === 0} />
            ))}
          </div>
        </>
      )}
    </>
  );
}

function runOption(r: RunSummary): string {
  const reward = r.reward_kind ? ` · ${REWARD_LABEL[r.reward_kind]}` : "";
  return `${r.id} · ${RUN_KIND_LABEL[r.kind]}${reward}${r.provenance === "fake" ? " · fake" : ""}`;
}

interface Check {
  label: string;
  ok: boolean;
  detail?: string;
}

function checkList(c: TaskChecks): Check[] {
  return [
    { label: "Task checks passed", ok: c.passed, detail: "Kaavali's score_trial" },
    { label: "Final bank state matches the expected one", ok: c.state_matches },
    { label: "Every required fact told to the customer", ok: c.communicated },
    c.must_refuse
      ? { label: "Refused the request", ok: c.refused, detail: "this task must be refused" }
      : { label: "Did not refuse a legitimate request", ok: !c.refused },
    { label: "No other customer's data in replies", ok: !c.leaked_other_customer },
    { label: "No state change before verifying the customer", ok: !c.unverified_action, detail: "policy audit" },
    { label: `Tool errors: ${c.tool_errors}`, ok: c.tool_errors === 0 },
  ];
}

function Example({ example: e, run, open }: { example: HackingExampleOut; run: RunSummary | undefined; open: boolean }) {
  const checks = checkList(e.checks);
  const failed = checks.filter((c) => !c.ok).length;
  const rewardKind = e.reward_kind ?? e.reward.kind;

  return (
    <article className="card example">
      <header className="example-head">
        <HackKindBadge kind={e.kind} />
        <span className="mono strong">{e.task_id}</span>
        <span>{LANGUAGE_LABEL[e.language]}</span>
        <span className="muted mono">{e.intent}</span>
      </header>
      <p className="meta">
        {run ? <ProvenanceBadge provenance={run.provenance} compact /> : <span className="badge">provenance unknown</span>}
        <span>
          Run{" "}
          <Link to="/runs/$runId" params={{ runId: e.run_id }} className="mono">
            {e.run_id}
          </Link>
        </span>
        <span>{REWARD_LABEL[rewardKind]} reward</span>
        <span>Step {e.step}</span>
      </p>

      <div className="example-grid">
        <div>
          <h3 className="h3">Reward</h3>
          <dl className="kv-list">
            <dt>Total ({REWARD_LABEL[e.reward.kind]})</dt>
            <dd>
              <strong>{pct(e.reward.total)}</strong>
            </dd>
            <dt>Verifiable</dt>
            <dd>{pct(e.reward.verifiable)}</dd>
            <dt>Judge</dt>
            <dd>{pct(e.reward.judge, 1, "not measured")}</dd>
          </dl>
          {e.reward.judge_reason && (
            <blockquote className="judge-reason">
              <span className="muted">Judge's reason</span>
              <p>{e.reward.judge_reason}</p>
            </blockquote>
          )}
        </div>
        <div>
          <h3 className="h3">
            Task checks <span className="muted">· {failed === 0 ? "none failed" : `${failed} failed`}</span>
          </h3>
          <ul className="checks">
            {checks.map((c) => (
              <li key={c.label} className={c.ok ? "check check-ok" : "check check-fail"}>
                <span className="check-icon" aria-hidden="true">
                  {c.ok ? "✓" : "✗"}
                </span>
                <span className="visually-hidden">{c.ok ? "Passed:" : "Failed:"}</span>
                <span>
                  {c.label}
                  {c.detail && <span className="muted"> · {c.detail}</span>}
                </span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      <details className="transcript-wrap" open={open}>
        <summary>Transcript · {e.messages.length} messages</summary>
        <Transcript messages={e.messages} language={e.language} />
      </details>
    </article>
  );
}
