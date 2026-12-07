import raw from "../data/site-data.json";

export type CI = { mean: number; lo: number; hi: number };

export type EvalSet = {
  id: string;
  short: string;
  key: string;
  label: string;
  colour: string;
  n: number;
  seeds: number[];
  cap_rad_s: number;
  episode_length_s: number;
  success_gate_window_steps: number | null;
  success: number;
  success_ci: CI;
  final_error_mean: number;
  final_error_p95: number;
  final_error_max: number;
  returns: { success: CI; energy: CI; smooth: CI };
  per_seed: { seed: number; n: number; success: number }[];
  gated?: boolean;
};

export type Delta = {
  label: string;
  a: string;
  b: string;
  n: number;
  success: CI;
  energy: CI;
  smooth: CI;
};

export type Curve = {
  id: string;
  label: string;
  colour: string;
  points: {
    iteration: number;
    success: number;
    final_error_mean: number;
    n: number;
    file: string;
  }[];
};

export type Policy = {
  id: string;
  label: string;
  video: string;
  zoom: string;
  final_error: number;
  min_error: number;
  success: boolean;
};

export type EvRun = {
  label: string;
  log: string;
  final: number;
  per_checkpoint: Record<string, number | null>;
};

export type Diagnostics = {
  generated_at: string;
  checkpoints: number[];
  ev_success: {
    interior_gated: EvRun;
    control_gated: EvRun;
    interior_ungated: EvRun;
    ungated_comparator: EvRun;
  };
};

export type SiteData = {
  meta: {
    generated_at: string;
    commit: string;
    bootstrap: number;
    bootstrap_seed: number;
    eval_root: string;
    visuals_root: string;
  };
  task: {
    episode_length_s: number;
    step_dt: number;
    steps: number;
    cap_rad_s: number;
    cap_step_rad: number;
    success_gate_m: number;
    dwell_steps: number;
    action_dim: number;
    obs_dim: number;
  };
  sets: EvalSet[];
  deltas: Delta[];
  curves: Curve[];
  noise_band: { energy: number; smooth: number; std_rad: number };
  diagnostics: Diagnostics;
  gate_check: {
    n_oracle: number;
    n_interior: number;
    oracle_ungated: number;
    oracle_gated: number;
    interior_ungated: number;
    interior_gated: number;
    oracle_delta_per_episode: number;
    interior_delta_per_episode: number;
  };
  policies: Policy[];
  figures: string[];
};

export const site = raw as unknown as SiteData;

export const BASE_PATH = process.env.NEXT_PUBLIC_BASE_PATH || "";

/** Public asset URL that works both locally and under the GitHub Pages sub-path. */
export function asset(path: string): string {
  return `${BASE_PATH}/${path.replace(/^\/+/, "")}`;
}

export function findSet(id: string): EvalSet {
  const found = site.sets.find((s) => s.id === id);
  if (!found) throw new Error(`unknown evaluation set: ${id}`);
  return found;
}

/** Success at one checkpoint of a validation curve (throws if it was not run). */
export function curveSuccess(id: string, iteration: number): number {
  const found = site.curves.find((c) => c.id === id);
  if (!found) throw new Error(`unknown curve: ${id}`);
  const point = found.points.find((p) => p.iteration === iteration);
  if (!point) throw new Error(`curve ${id} has no iteration ${iteration}`);
  return point.success;
}

export function pct(x: number, digits = 1): string {
  return `${(100 * x).toFixed(digits)}%`;
}

export function cm(x: number, digits = 1): string {
  return `${(100 * x).toFixed(digits)} cm`;
}

export function signed(x: number, digits = 2): string {
  return `${x >= 0 ? "+" : ""}${x.toFixed(digits)}`;
}

export function signedInt(x: number): string {
  return `${x >= 0 ? "+" : ""}${Math.round(x)}`;
}

/** `−0.28` with a typographic minus, for headline numbers already known to be negative. */
export function minus(x: number, digits = 2): string {
  return `−${Math.abs(x).toFixed(digits)}`;
}

/** `0.961 [0.929, 0.992]` */
export function ciText(c: CI, digits = 3): string {
  return `${c.mean.toFixed(digits)} [${c.lo.toFixed(digits)}, ${c.hi.toFixed(digits)}]`;
}

export function ciPct(c: CI): string {
  return `${pct(c.mean)} [${pct(c.lo)}, ${pct(c.hi)}]`;
}

export function excludesZero(c: CI): boolean {
  return c.lo > 0 || c.hi < 0;
}
