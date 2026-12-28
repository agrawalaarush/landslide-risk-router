import { useEffect, useMemo, useRef, useState } from "react";
import MapView from "./MapView";
import {
  api, fmtDay, LEVEL, type Factor, type Level, type Meta, type Outlook, type OutlookDay, type Routes,
  type SegmentDetail, type Segments, type SuscCells,
} from "./api";

const UNITS: Record<string, (v: number) => string> = {
  rain_mm: (v) => `${v.toFixed(0)} mm`, rain_3d: (v) => `${v.toFixed(0)} mm`, rain_7d: (v) => `${v.toFixed(0)} mm`,
  rain_15d: (v) => `${v.toFixed(0)} mm`, rain_30d: (v) => `${v.toFixed(0)} mm`, api_k09: (v) => `${v.toFixed(0)} mm-days`,
  susceptibility: (v) => `${Math.round(v * 100)} / 100`, slope_p90: (v) => `${v.toFixed(0)}°`, slope_mean: (v) => `${v.toFixed(0)}°`,
  relief: (v) => `${v.toFixed(0)} m`, elev_mean: (v) => `${v.toFixed(0)} m`, dist_river_m: (v) => `${v.toFixed(0)} m`,
  dist_road_m: (v) => `${v.toFixed(0)} m`, steep_frac_30: (v) => `${Math.round(v * 100)}%`, concave_frac: (v) => `${Math.round(v * 100)}%`,
};
const unit = (f: Factor) => (UNITS[f.feature] ?? ((v: number) => v.toFixed(2)))(f.value);

function verdict(d: OutlookDay): { title: string; detail: string } {
  const rain = `${d.mean_rain_3d.toFixed(0)} mm of rain over the last 3 days on average along the road.`;
  switch (d.max_level) {
    case "very_high":
      return { title: `Very high risk on ${Math.max(d.very_high_km, 0.5).toFixed(1)} km of road`,
               detail: `Riskier than 99.5% of normal monsoon days. Avoid travel if you can. ${rain}` };
    case "high":
      return { title: `High risk on ${d.high_km.toFixed(1)} km of road`,
               detail: `Riskier than 98% of normal monsoon days. Check road status with the district before leaving. ${rain}` };
    case "moderate":
      return { title: "Some stretches riskier than usual",
               detail: `A few segments are riskier than 90% of normal monsoon days. ${rain}` };
    default:
      return { title: "Low risk along the whole road",
               detail: `No stretch stands out from a normal monsoon day. ${rain}` };
  }
}

function Badge({ level }: { level: Level }) {
  return <span className="badge" style={{ background: LEVEL[level].color, color: LEVEL[level].ink }}>{LEVEL[level].label}</span>;
}

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [segments, setSegments] = useState<Segments | null>(null);
  const [susc, setSusc] = useState<SuscCells | null>(null);
  const [mode, setMode] = useState("live");
  const [outlook, setOutlook] = useState<Outlook | null>(null);
  const [day, setDay] = useState<string | null>(null);
  const [levels, setLevels] = useState<Record<string, Level>>({});
  const [from, setFrom] = useState("Rishikesh");
  const [to, setTo] = useState("Gaurikund");
  const [routes, setRoutes] = useState<Routes | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<SegmentDetail | null>(null);
  const [focus, setFocus] = useState<{ id: string; n: number } | null>(null);
  const [showSusc, setShowSusc] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [slow, setSlow] = useState(false);
  const focusN = useRef(0);

  // static data; the free API host may need a minute to wake up
  useEffect(() => {
    const t = setTimeout(() => setSlow(true), 4000);
    Promise.all([api.meta(), api.segments(), api.susceptibility()])
      .then(([m, s, c]) => { setMeta(m); setSegments(s); setSusc(c); })
      .catch((e: Error) => setError(`Could not reach the risk server: ${e.message}`))
      .finally(() => { clearTimeout(t); setSlow(false); });
  }, []);

  useEffect(() => {
    if (!meta) return;
    setOutlook(null); setError(null);
    api.outlook(mode).then((o) => {
      setOutlook(o);
      const worst = [...o.days].sort((a, b) => b.max_prob - a.max_prob)[0];
      setDay(mode === "live" ? (o.today ?? o.days[0].date) : worst.date);  // replays open on their worst day
    }).catch((e: Error) => setError(e.message));
  }, [meta, mode]);

  useEffect(() => {
    if (!day || !outlook) return;
    api.risk(mode, day).then((r) => setLevels(Object.fromEntries(r.segments.map((s) => [s.id, s.level]))))
      .catch((e: Error) => setError(e.message));
  }, [day, outlook, mode]);

  useEffect(() => {
    if (!day || !outlook || from === to) { setRoutes(null); return; }
    api.route(mode, day, from, to).then(setRoutes).catch(() => setRoutes(null));
  }, [day, outlook, mode, from, to]);

  useEffect(() => {
    if (!selected || !day) { setDetail(null); return; }
    api.segment(selected, mode, day).then(setDetail).catch(() => setDetail(null));
  }, [selected, day, mode]);

  const routeIds = useMemo(() => new Set(routes?.routes[0]?.segment_ids ?? []), [routes]);
  const kmOf = useMemo(() => {
    const m: Record<string, number> = {};
    const lengths = Object.fromEntries((segments?.features ?? []).map((f) => [f.properties.segment_id, f.properties.length_m]));
    let km = 0;
    for (const id of routes?.routes[0]?.segment_ids ?? []) { m[id] = km; km += (lengths[id] ?? 0) / 1000; }
    return m;
  }, [routes, segments]);

  const today = outlook?.days.find((d) => d.date === day);
  const v = today && verdict(today);
  const fly = (id: string) => { focusN.current += 1; setFocus({ id, n: focusN.current }); setSelected(id); };
  const waypoints = meta?.corridor.waypoints ?? [];
  const isReplay = mode !== "live";

  return (
    <div className="app">
      <MapView segments={segments} levels={levels} routeIds={routeIds} selected={selected} focus={focus}
               susc={susc} showSusc={showSusc} onSelect={setSelected} />

      <aside className="panel" aria-label="Forecast and route">
        <header className="brand">
          <h1>Landslide Risk Router</h1>
          <p>Rishikesh to Kedarnath road head (NH-7 and NH-107), 212 km through the Garhwal Himalaya.</p>
        </header>

        <nav className="modes" aria-label="Forecast or historical replay">
          {(meta?.modes ?? [{ id: "live", title: "Live forecast", blurb: "" }]).map((m) => (
            <button key={m.id} className={m.id === mode ? "on" : ""} aria-pressed={m.id === mode}
                    onClick={() => { setSelected(null); setMode(m.id); }} title={m.blurb}>
              {m.id === "live" ? "Next 7 days" : m.title.split(":")[0]}
            </button>
          ))}
        </nav>

        {slow && !meta && <p className="note">Waking up the free server. The first load can take up to a minute.</p>}
        {error && (
          <div className="error" role="alert">
            <p>{error}</p>
            {mode === "live" && meta && meta.modes.length > 1 &&
              <button onClick={() => setMode(meta.modes[1].id)}>Replay {meta.modes[1].title.split(":")[0]} instead</button>}
          </div>
        )}

        {isReplay && meta && <p className="replay">Replay: {meta.modes.find((m) => m.id === mode)?.blurb}</p>}

        {today && v && (
          <section className="verdict" aria-live="polite">
            <p className="when">{fmtDay(today.date, { weekday: "long", day: "numeric", month: "long", year: isReplay ? "numeric" : undefined })}</p>
            <h2 style={{ borderColor: LEVEL[today.max_level].color }}>{v.title}</h2>
            <p>{v.detail}</p>
          </section>
        )}

        {outlook && (
          <section className="days" aria-label="Risk by day">
            <div className="strip">
              {outlook.days.map((d) => {
                const max = Math.max(...outlook.days.map((x) => x.mean_rain_mm), 20);
                return (
                  <button key={d.date} className={`day ${d.date === day ? "on" : ""}`} onClick={() => setDay(d.date)}
                          aria-pressed={d.date === day} aria-label={`${fmtDay(d.date)}: ${LEVEL[d.max_level].label} risk`}>
                    <span className="rain" style={{ height: `${Math.max(2, (d.mean_rain_mm / max) * 34)}px` }} />
                    <span className="block" style={{ background: LEVEL[d.max_level].color }} />
                    <span className="dname">{fmtDay(d.date, { weekday: outlook.days.length > 8 ? "narrow" : "short" })}</span>
                    <span className="dnum">{fmtDay(d.date, { day: "numeric" })}</span>
                  </button>
                );
              })}
            </div>
            <p className="best">
              {mode === "live" ? "Best day to travel" : "Calmest day in this replay"}: <strong>{fmtDay(outlook.best_day)}</strong>.
              Blue bars show the day's rain.
            </p>
          </section>
        )}

        <section className="route" aria-label="Your trip">
          <h3>Your trip</h3>
          <div className="pick">
            <label>From
              <select value={from} onChange={(e) => setFrom(e.target.value)}>
                {waypoints.map((w) => <option key={w.name}>{w.name}</option>)}
              </select>
            </label>
            <label>To
              <select value={to} onChange={(e) => setTo(e.target.value)}>
                {waypoints.map((w) => <option key={w.name}>{w.name}</option>)}
              </select>
            </label>
          </div>
          {from === to && <p className="note">Pick two different places.</p>}
          {routes?.routes.map((r) => (
            <div key={r.kind} className="trip">
              <p className="trip-head">
                <strong>{r.kind === "shortest" ? "Main road" : "Lower-risk alternative"}</strong> {r.km.toFixed(0)} km, worst stretch <Badge level={r.max_level} />
              </p>
              {r.risky_stretches.length === 0
                ? <p className="calm">No high-risk stretches on this trip for the selected day.</p>
                : (
                  <ol className="stones" aria-label="High-risk stretches by distance from start">
                    {r.risky_stretches.map((s) => (
                      <li key={s.first_segment}>
                        <button className="stone" onClick={() => fly(s.first_segment)}
                                aria-label={`${LEVEL[s.level].label} risk from km ${s.from_km} to ${s.to_km}`}>
                          <span className="cap" style={{ background: LEVEL[s.level].color, color: LEVEL[s.level].ink }}>
                            {LEVEL[s.level].label}
                          </span>
                          <span className="kml">km</span>
                          <span className="km">{s.from_km.toFixed(0)}</span>
                          <span className="to">to {s.to_km.toFixed(0)}</span>
                        </button>
                      </li>
                    ))}
                  </ol>
                )}
            </div>
          ))}
        </section>

        <label className="toggle">
          <input type="checkbox" checked={showSusc} onChange={(e) => setShowSusc(e.target.checked)} />
          Shade landslide-prone ground (terrain only, ignores rain)
        </label>

        <ul className="legend" aria-label="Risk levels">
          {(["low", "moderate", "high", "very_high"] as Level[]).map((l) => (
            <li key={l}><span style={{ background: LEVEL[l].color }} />{LEVEL[l].label}</li>
          ))}
        </ul>

        {meta && (
          <details className="how">
            <summary>How this works</summary>
            <p>Two models, trained on {meta.metrics.susceptibility.cells.toLocaleString("en-IN")} one-kilometre cells across Garhwal.
              The terrain model learns which ground fails from {meta.metrics.susceptibility.landslide_cells.toLocaleString("en-IN")} mapped
              landslide cells (GSI and NASA). The rain model learns when it fails from {meta.data.dated_events} dated landslides and the rain before them.</p>
            <table>
              <tbody>
                <tr><th scope="row">Terrain model</th><td>AUC {meta.metrics.susceptibility.roc_auc.toFixed(2)}</td><td>slope alone {meta.metrics.susceptibility.baseline_slope_only_roc_auc.toFixed(2)}</td></tr>
                <tr><th scope="row">Rain model</th><td>AUC {meta.metrics.trigger.roc_auc.toFixed(2)}</td><td>rain alone {meta.metrics.trigger.baseline_rain_3d_only_roc_auc.toFixed(2)}</td></tr>
              </tbody>
            </table>
            <p className="fine">Terrain scores use 20 km spatial blocks the model never saw; rain scores use {meta.metrics.trigger.validation}.
              Live rain comes from the Open-Meteo forecast, training rain from ERA5. Model trained {meta.trained_on}.</p>
            <p className="fine">{meta.disclaimer}</p>
            <p className="fine"><a href="https://github.com/agrawalaarush/landslide-risk-router">Code and method on GitHub</a></p>
          </details>
        )}
      </aside>

      {detail && (
        <section className="card" aria-label="Segment details">
          <button className="close" onClick={() => setSelected(null)} aria-label="Close segment details">×</button>
          <p className="where">{detail.road_name ?? "Unnamed road"}{kmOf[detail.segment_id] !== undefined && `, km ${kmOf[detail.segment_id].toFixed(1)} from ${from}`}</p>
          <h3><Badge level={detail.level} /> on {fmtDay(detail.day)}</h3>
          <h4>What drives it</h4>
          <ul className="drivers">
            {detail.drivers.filter((d) => Math.abs(d.effect) > 0.02).slice(0, 5).map((d) => {
              const max = Math.max(...detail.drivers.map((x) => Math.abs(x.effect)), 0.1);
              return (
                <li key={d.feature}>
                  <span className="dl">{d.label[0].toUpperCase() + d.label.slice(1)}: {unit(d)}</span>
                  <span className={`bar ${d.effect > 0 ? "up" : "down"}`} style={{ width: `${(Math.abs(d.effect) / max) * 100}%` }} />
                </li>
              );
            })}
          </ul>
          <p className="fine">Bars to the right raise risk, pale bars lower it.</p>
          {detail.terrain_factors.length > 0 && (
            <>
              <h4>Why this ground is prone</h4>
              <ul className="terrain">
                {detail.terrain_factors.map((f) => <li key={f.feature}>{f.label[0].toUpperCase() + f.label.slice(1)}: {unit(f)}</li>)}
              </ul>
            </>
          )}
          <h4>Same spot, other days</h4>
          <div className="spark">
            {detail.timeline.map((t) => (
              <button key={t.date} title={`${fmtDay(t.date)}: ${LEVEL[t.level].label}`} onClick={() => setDay(t.date)}
                      className={t.date === detail.day ? "on" : ""} style={{ background: LEVEL[t.level].color }}
                      aria-label={`${fmtDay(t.date)}: ${LEVEL[t.level].label}`} />
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
