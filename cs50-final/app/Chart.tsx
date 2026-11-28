"use client";

import { useState } from "react";

// A tiny line chart, drawn as plain SVG so there's no charting library to
// install or learn. One series per chart, which is why there's no legend -
// the title says what the line is.

export type Point = { x: number; y: number };

type Props = {
  title: string;
  data: Point[];
  /** Fixed top of the y axis. Left out, the chart scales to the data. */
  max?: number;
  /** How to write a y value, e.g. 0.87 -> "87%" */
  format: (v: number) => string;
  /** An optional dashed line to compare against, like the best possible score */
  reference?: { value: number; label: string };
};

const W = 330;
const H = 120;
const PAD = { top: 12, right: 52, bottom: 20, left: 36 };

// Colours checked with the palette validator against a white surface:
// blue passes the lightness, chroma and 3:1 contrast gates.
const SERIES = "#257de0";
const TEXT = "#191919";
const MUTED = "#666666";
const GRID = "#e5e5e5";

export function Chart({ title, data, max, format, reference }: Props) {
  const [hover, setHover] = useState<number | null>(null);

  if (data.length < 2) {
    return (
      <figure className="border" style={{ width: W, margin: 0 }}>
        <figcaption className="px-2 pt-2 text-xs" style={{ color: TEXT }}>
          {title}
        </figcaption>
        <div
          className="px-2 text-xs"
          style={{ height: H - 18, color: MUTED, display: "flex", alignItems: "center" }}
        >
          waiting for the first episodes
        </div>
      </figure>
    );
  }

  const minX = data[0].x;
  const maxX = data[data.length - 1].x;
  const hi =
    max ?? Math.max(...data.map((d) => d.y), reference?.value ?? 0, 1) * 1.1;

  const px = (x: number) =>
    PAD.left + ((x - minX) / Math.max(1, maxX - minX)) * (W - PAD.left - PAD.right);
  const py = (y: number) =>
    H - PAD.bottom - (Math.min(y, hi) / hi) * (H - PAD.top - PAD.bottom);

  const line = data.map((d) => `${px(d.x).toFixed(1)},${py(d.y).toFixed(1)}`).join(" ");
  const last = data[data.length - 1];
  const picked = hover === null ? null : data[hover];

  // Find the point nearest the cursor, in the SVG's own coordinates so it
  // keeps working whatever size the chart is drawn at.
  function onMove(e: React.MouseEvent<SVGSVGElement>) {
    const box = e.currentTarget.getBoundingClientRect();
    const atX = ((e.clientX - box.left) / box.width) * W;
    const want = minX + ((atX - PAD.left) / (W - PAD.left - PAD.right)) * (maxX - minX);

    let best = 0;
    let bestGap = Infinity;
    for (let i = 0; i < data.length; i++) {
      const gap = Math.abs(data[i].x - want);
      if (gap < bestGap) {
        bestGap = gap;
        best = i;
      }
    }
    setHover(best);
  }

  return (
    <figure className="border" style={{ width: W, margin: 0 }}>
      <figcaption className="px-2 pt-2 text-xs" style={{ color: TEXT }}>
        {title}
      </figcaption>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        width={W}
        height={H}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
        role="img"
        aria-label={`${title}. Currently ${format(last.y)} at episode ${last.x}.`}
      >
        {/* Axes, kept faint so the data is what you see */}
        <line x1={PAD.left} y1={py(0)} x2={W - PAD.right} y2={py(0)} stroke={GRID} />
        <line x1={PAD.left} y1={PAD.top} x2={PAD.left} y2={py(0)} stroke={GRID} />
        <text x={PAD.left - 4} y={PAD.top + 4} textAnchor="end" fontSize="9" fill={MUTED}>
          {format(hi)}
        </text>
        <text x={PAD.left - 4} y={py(0) + 3} textAnchor="end" fontSize="9" fill={MUTED}>
          {format(0)}
        </text>

        {/* "Best possible" marker, where there is one */}
        {reference && reference.value <= hi && (
          <>
            <line
              x1={PAD.left}
              y1={py(reference.value)}
              x2={W - PAD.right}
              y2={py(reference.value)}
              stroke={MUTED}
              strokeDasharray="3 3"
            />
            <text
              x={W - PAD.right + 4}
              y={py(reference.value) + 3}
              fontSize="9"
              fill={MUTED}
            >
              {reference.label}
            </text>
          </>
        )}

        <polyline points={line} fill="none" stroke={SERIES} strokeWidth={2} />

        {/* Label the newest value rather than every point */}
        <circle cx={px(last.x)} cy={py(last.y)} r={3} fill={SERIES} />
        <text x={px(last.x) + 6} y={py(last.y) + 3} fontSize="10" fill={TEXT}>
          {format(last.y)}
        </text>

        {/* Crosshair on hover */}
        {picked && (
          <>
            <line
              x1={px(picked.x)}
              y1={PAD.top}
              x2={px(picked.x)}
              y2={py(0)}
              stroke={MUTED}
            />
            <circle
              cx={px(picked.x)}
              cy={py(picked.y)}
              r={4}
              fill={SERIES}
              stroke="#ffffff"
              strokeWidth={2}
            />
            <text x={PAD.left} y={PAD.top - 2} fontSize="10" fill={TEXT}>
              episode {picked.x}: {format(picked.y)}
            </text>
          </>
        )}

        <text x={PAD.left} y={H - 6} fontSize="9" fill={MUTED}>
          episode {minX}
        </text>
        <text x={W - PAD.right} y={H - 6} fontSize="9" fill={MUTED} textAnchor="end">
          {maxX}
        </text>
      </svg>
    </figure>
  );
}
