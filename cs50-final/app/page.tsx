"use client";

import { useEffect, useRef, useState } from "react";

// cells per each side of the grid.
const SIZE = 16;

// these are the 4 things we're allowing to be in a cell.
type Cell = "empty" | "wall" | "start" | "goal";

const COLORS: Record<Cell, string> = {
  empty: "#ffffff",
  wall: "#333333",
  start: "#e03131",
  goal: "#1971c2",
};

// this is a basic layout with a start in the top left and the goal in the bottom right
function makeGrid(): Cell[] {
  const cells: Cell[] = new Array(SIZE * SIZE).fill("empty");
  cells[0] = "start";
  cells[SIZE * SIZE - 1] = "goal";
  return cells;
}

export default function Home() {
  // The grid itself is an array of length SIZE * SIZE
  // For indexing: Cell (x, y) lives at index y * SIZE + x, since this is a 1d representation of a matrix
  const [cells, setCells] = useState<Cell[]>(makeGrid);

  // Tool that the user is "painting" with
  const [tool, setTool] = useState<Cell>("wall");

  // Is the mouse currently held down on the grid?
  const painting = useRef(false);

  // What this one drag is doing. Decided once on mouse-down and then kept for
  // the whole stroke, so dragging over a mix of cells doesn't flip each one.
  const strokeMode = useRef<Cell>("wall");

  // If the user lets go of the mouse anywhere (even off the grid), stop painting
  useEffect(() => {
    const stop = () => {
      painting.current = false;
    };
    window.addEventListener("mouseup", stop);
    return () => window.removeEventListener("mouseup", stop);
  }, []);

  // Mouse pressed down on cell `index`: work out what this drag should do
  function beginStroke(index: number) {
    painting.current = true;

    // With the wall tool, starting on a wall means this drag erases walls,
    // starting anywhere else means it draws them
    strokeMode.current =
      tool === "wall" && cells[index] === "wall" ? "empty" : tool;

    applyStroke(index);
  }

  // Apply the current stroke to cell `index`
  function applyStroke(index: number) {
    const mode = strokeMode.current;

    setCells((old) => {
      // Nothing to do, so return the old array and skip the re-render
      if (old[index] === mode) return old;

      const next = [...old];

      if (mode === "start" || mode === "goal") {
        // Erase the old start/goal cell when adding a new one
        const existing = next.indexOf(mode);
        if (existing !== -1) next[existing] = "empty";
        next[index] = mode;
      } else {
        // Walls and the eraser: never paint over the start or the goal
        if (next[index] === "start" || next[index] === "goal") return old;
        next[index] = mode;
      }

      return next;
    });
  }

  return (
    <main className="p-8">
      <h1 className="text-xl font-bold">Reinforcement Learning Playground</h1>

      {/* Tool picker */}
      <div className="my-4 flex gap-2">
        {(["wall", "start", "goal", "empty"] as Cell[]).map((t) => (
          <button
            key={t}
            onClick={() => setTool(t)}
            className="border px-3 py-1"
            style={{
              fontWeight: tool === t ? "bold" : "normal",
              background: tool === t ? "#eeeeee" : "transparent",
            }}
          >
            {t === "empty" ? "erase" : t}
          </button>
        ))}

        <button onClick={() => setCells(makeGrid())} className="border px-3 py-1">
          reset
        </button>
      </div>

      {/* The grid. Click a cell to paint it, or hold the mouse down and drag */}
      <div
        className="inline-grid gap-px select-none"
        style={{
          gridTemplateColumns: `repeat(${SIZE}, 28px)`,
          background: "#cccccc",
          border: "1px solid #cccccc",
        }}
      >
        {cells.map((cell, index) => (
          <button
            key={index}
            onMouseDown={() => beginStroke(index)}
            // e.buttons === 1 means the left button is still held down. Without
            // it the grid keeps painting if the mouse came back up off-screen
            onMouseEnter={(e) => {
              if (painting.current && e.buttons === 1) applyStroke(index);
            }}
            onDragStart={(e) => e.preventDefault()}
            style={{ width: 28, height: 28, background: COLORS[cell] }}
          />
        ))}
      </div>

      {/* this is what we'll send to the backend (Python) later! */}
      <p className="mt-4 text-sm">
        walls: {cells.filter((c) => c === "wall").length}
        {" · "}
        painting with: {tool}
      </p>
    </main>
  );
}
