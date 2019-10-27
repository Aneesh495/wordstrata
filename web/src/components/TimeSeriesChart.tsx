import React, { useMemo, useState } from "react";
import { decimateGapAware } from "../decimate";
import type { MetricMode, SeriesQueryResponse } from "../types";

const PALETTE = ["#1b4d7e", "#c2410c", "#15803d", "#7e22ce", "#b45309", "#0f766e"];

const EVENTS = [
  { year: 1861, label: "US Civil War" },
  { year: 1918, label: "1918 Pandemic / WWI" },
  { year: 1929, label: "1929 Crash" },
  { year: 1945, label: "WWII End" },
  { year: 1969, label: "Apollo / ARPANET" },
  { year: 1991, label: "Web Era" },
  { year: 2008, label: "2008 Crisis" },
];

interface Props {
  results: SeriesQueryResponse[];
  mode: MetricMode;
  smoothingWindow: number;
  startYear: number;
  endYear: number;
  showEvents: boolean;
  showChangePoints: boolean;
}

export const TimeSeriesChart: React.FC<Props> = ({
  results,
  mode,
  smoothingWindow,
  startYear,
  endYear,
  showEvents,
  showChangePoints,
}) => {
  const [hoverYear, setHoverYear] = useState<number | null>(null);

  const width = 920;
  const height = 380;
  const pad = { top: 24, right: 24, bottom: 38, left: 74 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const decimated = useMemo(
    () =>
      results.map((r) => ({
        meta: r,
        data: decimateGapAware(r.series, mode, smoothingWindow, 260),
      })),
    [results, mode, smoothingWindow],
  );

  const yMax = useMemo(() => {
    let mx = 0;
    for (const d of decimated) {
      for (const seg of d.data.segments) {
        for (const p of seg) {
          if (p.value > mx) mx = p.value;
        }
      }
    }
    return mx > 0 ? mx * 1.1 : 1.0;
  }, [decimated]);

  const xScale = (year: number) => {
    const span = Math.max(1, endYear - startYear);
    return pad.left + ((year - startYear) / span) * plotW;
  };
  const yScale = (val: number) => pad.top + plotH - (val / yMax) * plotH;

  const yTicks = [0, 0.25, 0.5, 0.75, 1.0].map((t) => t * yMax);
  const xStep = endYear - startYear > 120 ? 25 : endYear - startYear > 40 ? 10 : 5;
  const xTicks: number[] = [];
  for (let y = Math.ceil(startYear / xStep) * xStep; y <= endYear; y += xStep) {
    xTicks.push(y);
  }

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const clamped = Math.max(pad.left, Math.min(width - pad.right, relX));
    const yr = Math.round(
      startYear + ((clamped - pad.left) / plotW) * Math.max(1, endYear - startYear),
    );
    setHoverYear(yr);
  };

  const handleKeyDown = (e: React.KeyboardEvent<SVGSVGElement>) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setHoverYear((prev) => Math.max(startYear, (prev ?? endYear) - 1));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setHoverYear((prev) => Math.min(endYear, (prev ?? startYear) + 1));
    }
  };

  const hoverDetails = useMemo(() => {
    if (hoverYear === null) return [];
    return results.map((r, idx) => {
      const obs = r.series.find((o) => o.year === hoverYear);
      return {
        corpus: r.corpus,
        color: PALETTE[idx % PALETTE.length],
        obs,
      };
    });
  }, [hoverYear, results]);

  const formatVal = (v: number) => {
    if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
    if (v >= 1_000) return `${(v / 1_000).toFixed(1)}k`;
    if (v >= 10) return v.toFixed(1);
    return v.toFixed(3);
  };

  return (
    <div className="chart-frame">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="main-svg"
        role="img"
        tabIndex={0}
        aria-label="Annual lexical trajectory chart with censored and unavailable gap bands"
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverYear(null)}
        onKeyDown={handleKeyDown}
      >
        <defs>
          <pattern id="unavail-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="6" stroke="#cbd5e1" strokeWidth="1.5" />
          </pattern>
        </defs>

        {/* Grid & Y axis */}
        {yTicks.map((t, idx) => {
          const y = yScale(t);
          return (
            <g key={idx}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#e2e8f0" strokeDasharray="3 3" />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" className="axis-label">
                {formatVal(t)}
              </text>
            </g>
          );
        })}

        {/* X ticks */}
        {xTicks.map((yr) => {
          const x = xScale(yr);
          return (
            <g key={yr}>
              <line x1={x} y1={pad.top} x2={x} y2={pad.top + plotH} stroke="#f1f5f9" />
              <text x={x} y={height - 12} textAnchor="middle" className="axis-label">
                {yr}
              </text>
            </g>
          );
        })}

        {/* Censored & Unavailable gap bands from first series (or union) */}
        {decimated[0]?.data.bands.map((b, i) => {
          const x1 = xScale(b.startYear);
          const x2 = Math.max(x1 + 2, xScale(b.endYear + 0.9));
          return (
            <rect
              key={`band-${i}`}
              x={x1}
              y={pad.top}
              width={x2 - x1}
              height={plotH}
              fill={b.kind === "censored" ? "rgba(251, 191, 36, 0.14)" : "url(#unavail-hatch)"}
            />
          );
        })}

        {/* Historical Event annotations */}
        {showEvents &&
          EVENTS.filter((ev) => ev.year >= startYear && ev.year <= endYear).map((ev, eIdx) => {
            const x = xScale(ev.year);
            const labelY = eIdx % 2 === 0 ? pad.top + 12 : pad.top + 26;
            return (
              <g key={ev.year}>
                <line
                  x1={x}
                  y1={pad.top}
                  x2={x}
                  y2={pad.top + plotH}
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                />
                <text x={x + 4} y={labelY} className="event-label">
                  {ev.label}
                </text>
              </g>
            );
          })}

        {/* Contiguous observed line segments (never bridge gaps) */}
        {decimated.map((d, idx) => {
          const color = PALETTE[idx % PALETTE.length];
          return (
            <g key={d.meta.corpus}>
              {d.data.segments.map((seg, sIdx) => {
                if (seg.length === 1) {
                  return (
                    <circle
                      key={`pt-${sIdx}`}
                      cx={xScale(seg[0].year)}
                      cy={yScale(seg[0].value)}
                      r={3.2}
                      fill={color}
                    />
                  );
                }
                const pathD = seg
                  .map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.year).toFixed(2)},${yScale(p.value).toFixed(2)}`)
                  .join(" ");
                return (
                  <path
                    key={`seg-${sIdx}`}
                    d={pathD}
                    fill="none"
                    stroke={color}
                    strokeWidth={2.2}
                    strokeLinejoin="round"
                  />
                );
              })}

              {showChangePoints &&
                d.data.changePoints.map((cp) => (
                  <g key={`cp-${cp}`}>
                    <line
                      x1={xScale(cp)}
                      y1={pad.top}
                      x2={xScale(cp)}
                      y2={pad.top + plotH}
                      stroke={color}
                      strokeWidth={1.6}
                      strokeDasharray="2 2"
                    />
                    <circle cx={xScale(cp)} cy={pad.top + 8} r={4} fill={color} />
                  </g>
                ))}
            </g>
          );
        })}

        {/* Hover vertical marker */}
        {hoverYear !== null && (
          <line
            x1={xScale(hoverYear)}
            y1={pad.top}
            x2={xScale(hoverYear)}
            y2={pad.top + plotH}
            stroke="#0f172a"
            strokeWidth={1}
          />
        )}

        <line x1={pad.left} y1={pad.top + plotH} x2={width - pad.right} y2={pad.top + plotH} stroke="#64748b" />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={pad.top + plotH} stroke="#64748b" />
      </svg>

      <div className="legend-row">
        {results.map((r, i) => (
          <span key={r.corpus} className="legend-chip">
            <span className="swatch" style={{ backgroundColor: PALETTE[i % PALETTE.length] }} />
            <strong>{r.corpus}</strong> ({r.summary.observed_years} obs, {r.summary.censored_years} censored,{" "}
            {r.summary.unavailable_years} unavail)
          </span>
        ))}
        <span className="legend-chip">
          <span className="swatch swatch-censored" /> Censored (&le;40 corpus floor)
        </span>
        <span className="legend-chip">
          <span className="swatch swatch-unavail" /> Unavailable / Gap (not bridged)
        </span>
      </div>

      {hoverYear !== null && (
        <div className="hover-readout" aria-live="polite">
          <strong>Year {hoverYear}:</strong>{" "}
          {hoverDetails.map((d) => {
            const st = d.obs?.status;
            if (!st) return `${d.corpus}: no record`;
            if (st.status === "observed") {
              return `${d.corpus}: ${st.ppm.toFixed(3)} ppm (${st.match_count.toLocaleString()} matches, ${st.volume_count.toLocaleString()} vols)`;
            }
            if (st.status === "censored_below_threshold") {
              return `${d.corpus}: censored (<= ${st.upper_bound_corpus_total} corpus total)`;
            }
            if (st.status === "measurable_zero") {
              return `${d.corpus}: 0 (measurable across ${st.total_tokens.toLocaleString()} tokens)`;
            }
            return `${d.corpus}: unavailable (${st.reason})`;
          }).join(" | ")}
        </div>
      )}
    </div>
  );
};
