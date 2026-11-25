import { useEffect, useState } from "react";

export type ModelKey = "mpnn" | "graphsage" | "gatv2" | "gcn";
export const MODEL_ORDER: ModelKey[] = ["mpnn", "graphsage", "gatv2", "gcn"];
export const MODEL_LABEL: Record<string, string> = { mpnn: "MPNN", graphsage: "GraphSAGE", gatv2: "GATv2", gcn: "GCN" };
export const MODEL_COLOR: Record<string, string> = {
  mpnn: "var(--s-mpnn)", graphsage: "var(--s-graphsage)", gatv2: "var(--s-gatv2)", gcn: "var(--s-gcn)",
};

export interface SummaryRow { model: ModelKey; label: string; [k: string]: number | string | boolean }
export interface SeedRow {
  model: ModelKey; label: string; seed: number; domain: "epl_test" | "laliga"; n_graphs: number; n_matches: number;
  auc_pr: number; auc_roc: number; brier_score: number; prevalence: number; auc_pr_lift: number; threshold: number;
  accuracy: number; precision: number; recall: number; f1: number;
}
export interface Overview {
  protocol: Record<string, unknown>;
  source: { competition: string; season: string; test_matches: number; test_graphs: number; test_prevalence: number };
  target: { competition: string; season: string; matches: number; graphs: number; positives: number; prevalence: number; graphs_sha256: string };
  bootstrap: { type: string; n: number; seed: number; statistic: string };
  git: { commit_sha?: string; branch?: string };
  created_at: string;
  summary: SummaryRow[];
  per_seed: SeedRow[];
  verification: { passed: number; total: number; max_abs_prob_diff: number; max_abs_metric_diff: number };
  default: { model: ModelKey; seed: number; label: string; threshold: number };
  seeds: number[];
}
export interface CurveSet { pr: [number, number][]; roc: [number, number][]; calibration: { bin_lo: number; bin_hi: number; n: number; mean_pred: number; observed: number }[] }
export interface ModelsPayload {
  curves: Record<ModelKey, { epl_test: CurveSet; laliga: CurveSet }>;
  per_team: { team_id: number; team: string; model: ModelKey; label: string; n_graphs: number; prevalence: number; auc_pr: number; auc_roc: number }[];
  checkpoints: { model: ModelKey; seed: number; path: string; sha256: string; epoch: number; threshold_from_epl_validation: number; n_parameters: number }[];
  verification: { model: ModelKey; seed: number; max_abs_prob_diff: number; max_abs_metric_diff: number; auc_pr_recomputed: number; auc_pr_manifest: number; status: string }[];
  parameters: Record<ModelKey, number>;
}
export interface Team { id: number; name: string }
export interface Match {
  match_id: number; date: string; week: number; stadium: string | null; home_id: number; home: string; away_id: number; away: string;
  home_score: number; away_score: number; n_possessions: number; n_shot_possessions: number;
}
export interface PossRow {
  graph_idx: number; possession_id: number; team_id: number; period: number; minute: number; second: number; play_pattern: string;
  n_nodes: number; n_edges: number; y_true: number; has_goal: boolean; max_xg: number | null; prob: number; predicted: number;
  mpnn_mean: number; graphsage_mean: number; gatv2_mean: number; gcn_mean: number;
}
export interface MatchDetail {
  match: Match; threshold: number;
  team_stats: { team_id: number; team: string; n_possessions: number; actual_shot_possessions: number; expected_shot_possessions: number; flagged: number; hits: number }[];
  possessions: PossRow[];
}
export interface PNode { id: number; name: string; full_name: string; jersey: number | null; idx: number; role: string; x: number; y: number; passes_made: number; passes_received: number }
export interface PEdge { k: number; src: number; dst: number; x1: number; y1: number; x2: number; y2: number; height: string; order: number }
export interface Possession {
  match: Match; possession_id: number; graph_idx: number; team_id: number; team: string; opponent: string; period: number; minute: number; second: number;
  play_pattern: string; label: number; has_goal: boolean; nodes: PNode[]; edges: PEdge[];
  shots: { player: string; x: number; y: number; minute: number; second: number; outcome: string; xg: number | null }[];
  probs: { model: ModelKey; label: string; mean: number; min: number; max: number; votes: number; seeds: { seed: number; prob: number; threshold: number; predicted: number }[] }[];
  base_rate: number;
}
export interface Explanation {
  model: ModelKey; label: string; seed: number; method: string; prob: number; threshold: number; predicted: number;
  edges: { k: number; score: number; prob_without: number; delta: number; rank: number; top: boolean }[];
  players: { id: number; name: string; idx: number; impact_as_passer: number; impact_as_receiver: number; impact_total: number; involvements: number }[];
  fidelity: { k: number; prob_without_top: number; prob_only_top: number; fidelity_plus: number; fidelity_minus: number } | null;
  score_meaning: string;
}
export interface PlayerRow {
  id: number; name: string; full_name: string; team_id: number; team: string; possessions: number; passes_made: number; passes_received: number;
  impact_made_mean: number; impact_recv_mean: number; impact_per_possession: number; impact_total: number;
}
export interface Centrality { available: boolean; metrics: Record<string, string | number>[]; top_players: Record<string, string | number>[]; xai_transfer: Record<string, string | number>[] }
export interface Network {
  match: Match; team_id: number; team: string; n_passes: number;
  nodes: { id: number; name: string; jersey: number | null; x: number; y: number; made: number; received: number }[];
  links: { src: number; dst: number; n: number }[];
}

const cache = new Map<string, Promise<unknown>>();

export function getJSON<T>(url: string): Promise<T> {
  if (!cache.has(url)) {
    cache.set(url, fetch(url).then(async (r) => {
      if (!r.ok) {
        cache.delete(url);
        const body = await r.json().catch(() => ({}));
        throw new Error(body.detail ?? `Lỗi ${r.status}`);
      }
      return r.json();
    }).catch((e) => { cache.delete(url); throw e; }));
  }
  return cache.get(url) as Promise<T>;
}

export function useApi<T>(url: string | null): { data: T | null; error: string | null; loading: boolean } {
  const [state, setState] = useState<{ url: string | null; data: T | null; error: string | null }>({ url: null, data: null, error: null });
  useEffect(() => {
    if (!url) return;
    let alive = true;
    getJSON<T>(url).then((data) => alive && setState({ url, data, error: null }))
      .catch((e: Error) => alive && setState({ url, data: null, error: e.message || "Không tải được dữ liệu" }));
    return () => { alive = false; };
  }, [url]);
  const fresh = state.url === url;
  return { data: fresh ? state.data : null, error: fresh ? state.error : null, loading: !!url && !fresh };
}

export const f3 = (v: number) => v.toFixed(3);
export const f4 = (v: number) => v.toFixed(4);
export const pct = (v: number, d = 1) => `${(100 * v).toFixed(d)}%`;
export const signed = (v: number, d = 4) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(d)}`;
export const nf = (v: number) => v.toLocaleString("en-US").replace(/,/g, " ");
export const clock = (m: number, s: number) => `${m}:${String(s).padStart(2, "0")}`;
export function vnDate(iso: string) { const [y, m, d] = iso.split("-"); return `${d}/${m}/${y}`; }

const PATTERN: Record<string, string> = {
  "Regular Play": "bóng sống", "From Throw In": "sau ném biên", "From Free Kick": "sau đá phạt", "From Goal Kick": "sau phát bóng lên",
  "From Corner": "sau phạt góc", "From Kick Off": "sau giao bóng", "From Keeper": "từ thủ môn", "From Counter": "phản công", "Other": "khác",
};
export const pattern = (p: string) => PATTERN[p] ?? p;
const OUTCOME: Record<string, string> = {
  Goal: "ghi bàn", Saved: "bị cản phá", "Off T": "ra ngoài", Blocked: "bị chặn", Wayward: "chệch hướng", Post: "trúng khung gỗ",
  "Saved Off Target": "bị cản phá", "Saved to Post": "cản phá trúng khung gỗ",
};
export const outcome = (o: string) => OUTCOME[o] ?? o;
