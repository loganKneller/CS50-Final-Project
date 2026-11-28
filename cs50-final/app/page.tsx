"use client";

import { useEffect, useRef, useState } from "react";
import { useRlSocket } from "./useRlSocket";

// cells per each side of the grid.
const SIZE = 16;

// these are the 4 things we're allowing to be in a cell.
type Cell = "empty" | "wall" | "start" | "goal";

const COLORS: Record<Cell, string> = {
  empty: "#ffffff",
  wall: "#333333",
  start: "#2f9e44",
  goal: "#1971c2",
};

const AGENT_COLOR = "#e03131";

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

  // Training controls
  const [steps, setSteps] = useState(20000);
  const [speed, setSpeed] = useState(10);

  // Everything that comes back from Python
  const { state, agent, stats, progress, evaluation, info, error, send } = useRlSocket();

  // The last grid we told Python about. If the user paints after that, the
  // agent it trained no longer matches what's on screen.
  const [configuredSig, setConfiguredSig] = useState("");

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

  // ---------------------------------------------------------------- backend

  // Turn the painted grid into the JSON the Python server expects
  function gridConfig() {
    const walls: number[][] = [];
    let start: number[] = [0, 0];
    let goal: number[] = [SIZE - 1, SIZE - 1];

    for (let i = 0; i < cells.length; i++) {
      const point = [i % SIZE, Math.floor(i / SIZE)];
      if (cells[i] === "wall") walls.push(point);
      else if (cells[i] === "start") start = point;
      else if (cells[i] === "goal") goal = point;
    }

    return { width: SIZE, height: SIZE, start, goal, walls };
  }

  const config = gridConfig();
  const signature = JSON.stringify(config);

  // The grid on screen no longer matches the one the agent learned
  const stale = signature !== configuredSig;

  const busy = state === "training" || state === "evaluating";
  const offline = state === "disconnected";

  // Send the maze over if it changed. Because everything shares one socket the
  // server handles messages in order, so a "train" sent straight afterwards is
  // guaranteed to run on the new maze.
  function ensureConfigured(force = false) {
    if (force || stale) {
      send({ cmd: "configure", ...config, epsilonDecaySteps: Math.round(steps / 2) });
      setConfiguredSig(signature);
    }
  }

  function trainFast() {
    ensureConfigured();
    send({ cmd: "train", steps });
  }

  function watchTraining() {
    ensureConfigured();
    send({ cmd: "train", stepsPerSec: speed });
  }

  function runAgent() {
    ensureConfigured();
    send({ cmd: "evaluate", stepsPerSec: speed });
  }

  // "speed" is the one command that doesn't interrupt the run - the loop
  // re-reads the rate every step, so the change shows up immediately. Dragging
  // the slider fires this many times a second, which is fine because each one
  // just sets a number. The server ignores it during a fast background run,
  // where there's no animation speed to change.
  function changeSpeed(next: number) {
    setSpeed(next);
    if (busy) send({ cmd: "speed", stepsPerSec: next });
  }

  const agentIndex = agent ? agent[1] * SIZE + agent[0] : -1;
  const percent = progress && progress.total ? (progress.done / progress.total) * 100 : 0;

  return (
    <main className="p-8">
      <h1 className="text-xl font-bold">Reinforcement Learning Playground</h1>

      {/* Connection state */}
      <p className="mt-1 text-sm">
        python server: <b>{offline ? "not connected" : state}</b>
        {info?.shortestPath ? ` · shortest possible path: ${info.shortestPath} steps` : ""}
      </p>

      {error && (
        <p className="mt-2 text-sm" style={{ color: "#c92a2a" }}>
          {error}
        </p>
      )}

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
          clear grid
        </button>
      </div>

      {/* Training controls */}
      <div className="my-4 flex flex-wrap items-center gap-2">
        <button
          onClick={trainFast}
          disabled={offline || busy}
          className="border px-3 py-1 disabled:opacity-40"
        >
          train
        </button>
        <input
          type="number"
          value={steps}
          min={100}
          step={1000}
          onChange={(e) => setSteps(Number(e.target.value))}
          className="border px-2 py-1"
          style={{ width: 100 }}
        />
        <span className="text-sm">steps in the background</span>

        <span className="mx-2">|</span>

        <button
          onClick={watchTraining}
          disabled={offline || busy}
          className="border px-3 py-1 disabled:opacity-40"
        >
          watch it learn
        </button>
        <button
          onClick={runAgent}
          disabled={offline || busy}
          className="border px-3 py-1 disabled:opacity-40"
        >
          run trained agent
        </button>
        <button
          onClick={() => send({ cmd: "stop" })}
          disabled={!busy}
          className="border px-3 py-1 disabled:opacity-40"
        >
          stop
        </button>

        <span className="mx-2">|</span>

        <label className="flex items-center gap-2 text-sm">
          speed
          <input
            type="range"
            min={1}
            max={60}
            value={speed}
            onChange={(e) => changeSpeed(Number(e.target.value))}
          />
          {speed}/sec
        </label>

        <button
          onClick={() => ensureConfigured(true)}
          disabled={offline || busy}
          className="border px-3 py-1 disabled:opacity-40"
        >
          forget training
        </button>
      </div>

      {/* Progress bar, only while fast-forwarding */}
      {progress && progress.total > 1 && (
        <div className="mb-3" style={{ width: 465, height: 6, background: "#e9ecef" }}>
          <div style={{ width: `${percent}%`, height: "100%", background: "#1971c2" }} />
        </div>
      )}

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
            style={{
              width: 28,
              height: 28,
              padding: 0,
              background: COLORS[cell],
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
            }}
          >
            {/* The agent is drawn on top of whatever cell it's standing on,
                so it never has to be stored in the grid array itself */}
            {index === agentIndex && (
              <span
                style={{
                  width: 18,
                  height: 18,
                  borderRadius: "50%",
                  background: AGENT_COLOR,
                }}
              />
            )}
          </button>
        ))}
      </div>

      {/* Numbers from the last finished episode */}
      <div className="mt-4 text-sm">
        {stale && !offline && (
          <p style={{ color: "#e8590c" }}>
            the grid has changed - training will start a new agent
          </p>
        )}

        {stats ? (
          <p>
            episode {stats.episode} · {stats.totalSteps} steps · reaching the goal{" "}
            <b>{Math.round(stats.successRate * 100)}%</b> of the time · average{" "}
            {stats.avgLength} steps per episode · randomness{" "}
            {Math.round(stats.epsilon * 100)}%
          </p>
        ) : (
          <p>no training yet</p>
        )}

        {evaluation && (
          <p className="mt-1">
            trained run:{" "}
            {evaluation.success ? (
              <b>
                reached the goal in {evaluation.steps} steps
                {evaluation.optimal ? ` (best possible: ${evaluation.optimal})` : ""}
              </b>
            ) : (
              <b>did not reach the goal</b>
            )}
          </p>
        )}

        <p className="mt-1" style={{ color: "#868e96" }}>
          walls: {config.walls.length} · painting with: {tool}
        </p>
      </div>
    </main>
  );
}
