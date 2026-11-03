import { createRootRoute, createRoute, createRouter } from "@tanstack/react-router";
import { HACK_KINDS, type HackKind } from "./api.ts";
import { Layout, NotFound } from "./components/Layout.tsx";
import { EvalsPage } from "./pages/Evals.tsx";
import { HackingPage } from "./pages/Hacking.tsx";
import { OverviewPage } from "./pages/Overview.tsx";
import { RunPage } from "./pages/RunDetail.tsx";
import { RunsPage } from "./pages/Runs.tsx";

const rootRoute = createRootRoute({ component: Layout, notFoundComponent: NotFound });

const overviewRoute = createRoute({ getParentRoute: () => rootRoute, path: "/", component: OverviewPage });

const runsRoute = createRoute({ getParentRoute: () => rootRoute, path: "/runs", component: RunsPage });

const runRoute = createRoute({ getParentRoute: () => rootRoute, path: "/runs/$runId", component: RunPage });

const isHackKind = (value: unknown): value is HackKind => HACK_KINDS.some((k) => k === value);

const hackingRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/hacking",
  validateSearch: (search: Record<string, unknown>): { run?: string; kind?: HackKind } => ({
    ...(typeof search.run === "string" && search.run !== "" ? { run: search.run } : {}),
    ...(isHackKind(search.kind) ? { kind: search.kind } : {}),
  }),
  component: HackingPage,
});

const evalsRoute = createRoute({ getParentRoute: () => rootRoute, path: "/evals", component: EvalsPage });

export const router = createRouter({
  routeTree: rootRoute.addChildren([overviewRoute, runsRoute, runRoute, hackingRoute, evalsRoute]),
  defaultPreload: "intent",
  scrollRestoration: true,
});

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router;
  }
}
