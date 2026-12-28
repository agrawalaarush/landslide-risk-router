export type Level = "low" | "moderate" | "high" | "very_high";

export interface Waypoint { name: string; lat: number; lon: number }

export interface Meta {
  corridor: { name: string; description: string; waypoints: Waypoint[]; bounds: number[] };
  levels: Record<Exclude<Level, "low">, number>;
  level_order: Level[];
  metrics: {
    susceptibility: { roc_auc: number; baseline_slope_only_roc_auc: number; landslide_cells: number; cells: number; cv: string };
    trigger: { roc_auc: number; baseline_rain_3d_only_roc_auc: number; baseline_susceptibility_only_roc_auc: number;
               validation: string; test_events: number; events_flagged: Record<string, number> };
  };
  importance: { susceptibility: Record<string, number>; trigger: Record<string, number> };
  trained_on: string;
  data: { dated_events: number; rain_period: string[] };
  modes: { id: string; title: string; blurb: string }[];
  disclaimer: string;
}

export interface OutlookDay {
  date: string; max_level: Level; max_prob: number; high_km: number; very_high_km: number;
  mean_rain_3d: number; mean_rain_mm: number; worst_segment: string;
}
export interface Outlook { mode: string; source: string; updated: string | null; today: string | null; days: OutlookDay[]; best_day: string }

export interface SegmentFeature {
  type: "Feature";
  geometry: { type: "LineString"; coordinates: [number, number][] };
  properties: {
    segment_id: string; road_name: string | null; on_main_route: boolean; length_m: number;
    susceptibility: number; terrain_factors: Factor[];
  };
}
export interface Segments { type: "FeatureCollection"; features: SegmentFeature[] }

export interface Factor { feature: string; label: string; value: number; effect: number }

export interface Risk { mode: string; day: string; segments: { id: string; p: number; level: Level }[] }

export interface SegmentDetail {
  segment_id: string; road_name: string | null; day: string; probability: number; level: Level;
  susceptibility: number; terrain_factors: Factor[]; rain: Record<string, number>;
  drivers: Factor[]; timeline: { date: string; p: number; level: Level }[];
}

export interface Stretch { from_km: number; to_km: number; level: Level; road_name: string | null; first_segment: string; last_segment: string }
export interface RouteSummary {
  kind: "shortest" | "safest"; segment_ids: string[]; km: number; max_level: Level; high_km: number;
  very_high_km: number; risky_stretches: Stretch[];
}
export interface Routes { day: string; from: string; to: string; routes: RouteSummary[] }

export interface SuscCells { cell_m: number; cells: [number, number, number][] }

const BASE = (import.meta.env.VITE_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

async function get<T>(path: string, params: Record<string, string | undefined> = {}): Promise<T> {
  const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v) as [string, string][]);
  const res = await fetch(`${BASE}${path}${q.size ? `?${q}` : ""}`);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* not JSON */ }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  meta: () => get<Meta>("/api/meta"),
  segments: () => get<Segments>("/api/segments"),
  susceptibility: () => get<SuscCells>("/api/susceptibility"),
  outlook: (mode: string) => get<Outlook>("/api/outlook", { mode }),
  risk: (mode: string, day: string) => get<Risk>("/api/risk", { mode, day }),
  segment: (id: string, mode: string, day: string) => get<SegmentDetail>(`/api/segment/${id}`, { mode, day }),
  route: (mode: string, day: string, from: string, to: string) => get<Routes>("/api/route", { mode, day, from, to }),
};

export const LEVEL: Record<Level, { label: string; color: string; ink: string }> = {
  low: { label: "Low", color: "#6E8B74", ink: "#FFFFFF" },
  moderate: { label: "Moderate", color: "#D9A21B", ink: "#1F2A30" },
  high: { label: "High", color: "#D2582A", ink: "#FFFFFF" },
  very_high: { label: "Very high", color: "#8E1B2C", ink: "#FFFFFF" },
};

export const fmtDay = (iso: string, opts: Intl.DateTimeFormatOptions = { weekday: "short", day: "numeric", month: "short" }) =>
  new Date(`${iso}T00:00:00`).toLocaleDateString("en-IN", opts);
