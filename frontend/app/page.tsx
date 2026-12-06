"use client";

import { useEffect, useRef, useState } from "react";
import { Chart } from "./Chart";
import { fileToBase64, useRlSocket, type Imported } from "./useRlSocket";

// Describe how the maze on screen differs from the one a loaded agent learned
// This function was written by Claude Code.
function describeTransfer(d: {
  wallsAdded: number;
  wallsRemoved: number;
  startMoved: boolean;
  goalMoved: boolean;
  huntersMoved: boolean;
}): string {
  const bits: string[] = [];
  if (d.wallsAdded) bits.push(`${d.wallsAdded} wall${d.wallsAdded > 1 ? "s" : ""} added`);
  if (d.wallsRemoved)
    bits.push(`${d.wallsRemoved} wall${d.wallsRemoved > 1 ? "s" : ""} removed`);
  if (d.startMoved) bits.push("the start moved");
  if (d.goalMoved) bits.push("the goal moved");
  if (d.huntersMoved) bits.push("the hunters moved");
  return bits.length ? bits.join(", ") : "the same maze it trained on";
}

// the grid can be resized; this is just where it starts
const DEFAULT_SIZE = 16;
const MIN_SIZE = 4;
const MAX_SIZE = 32; // the Python server refuses anything bigger

// these are the 4 things we're allowing to be in a cell.
type Cell = "empty" | "wall" | "start" | "goal" | "hunter";

const COLORS: Record<Cell, string> = {
  empty: "#ffffff",
  wall: "#333333",
  start: "#2f9e44",
  goal: "#1971c2",
  hunter: "#f3d9fa", // where a hunter starts, so you can see it before it moves
};

const AGENT_COLOR = "#e03131";
const HUNTER_COLOR = "#862e9c";

// Turn a painted grid into the JSON the Python server expects. Kept outside
// the component so the import handler below can call it on a grid that isn't
// in state yet.
function gridConfig(cells: Cell[], size: number) {
  const walls: number[][] = [];
  const hunters: number[][] = [];
  let start: number[] = [0, 0];
  let goal: number[] = [size - 1, size - 1];

  for (let i = 0; i < cells.length; i++) {
    const point = [i % size, Math.floor(i / size)];
    if (cells[i] === "wall") walls.push(point);
    else if (cells[i] === "hunter") hunters.push(point);
    else if (cells[i] === "start") start = point;
    else if (cells[i] === "goal") goal = point;
  }

  return { width: size, height: size, start, goal, walls, hunters };
}

// this is a basic layout with a start in the top left and the goal in the bottom right
function makeGrid(n: number): Cell[] {
  const cells: Cell[] = new Array(n * n).fill("empty");
  cells[0] = "start";
  cells[n * n - 1] = "goal";
  return cells;
}

// How many training steps a grid this size is likely to need. Bigger mazes
// take far longer to learn, so the default scales with the area.
function suggestedSteps(n: number, hunters = 0): number {
  // Hunters make the job dramatically harder: the agent has to learn a
  // different route for every position a hunter might be in.
  return Math.max(8000, n * n * 150 * (1 + 4 * hunters));
}

export default function Home() {
  // How many cells on each side
  const [size, setSize] = useState(DEFAULT_SIZE);

  // The grid itself is an array of length size * size
  // For indexing: Cell (x, y) lives at index y * size + x, since this is a 1d representation of a matrix

  //Lines 89-147 were primarily written by Claude Code as it was redesigning my UI implementation.
  const [cells, setCells] = useState<Cell[]>(() => makeGrid(DEFAULT_SIZE));

  // Tool that the user is "painting" with
  const [tool, setTool] = useState<Cell>("wall");

  // Training controls
  const [steps, setSteps] = useState(suggestedSteps(DEFAULT_SIZE));
  const [speed, setSpeed] = useState(10);

  // Everything that comes back from Python
  const { state, agent, hunters, stats, history, progress, evaluation, info, notice, transfer, error, send } =
    useRlSocket(applyImported);

  // Which of the two load buttons opened the file picker
  const loadMode = useRef<"replace" | "keep">("replace");

  // The hidden file picker behind the "load agent" button
  const fileInput = useRef<HTMLInputElement>(null);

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

  // A loaded file carries its maze as well as its weights, so redraw the board
  // to match. Without this you would be looking at one maze while the agent
  // solved a different one.
  function applyImported(loaded: Imported) {
    const n = loaded.width;
    const next: Cell[] = new Array(n * n).fill("empty");
    for (const [x, y] of loaded.walls) next[y * n + x] = "wall";
    next[loaded.start[1] * n + loaded.start[0]] = "start";
    next[loaded.goal[1] * n + loaded.goal[0]] = "goal";

    for (const [x, y] of loaded.hunters ?? []) next[y * n + x] = "hunter";

    setSize(n);
    setCells(next);
    setSteps(suggestedSteps(n, (loaded.hunters ?? []).length));

    // The server is already set up for exactly this grid, so don't flag it as
    // changed - that would offer to throw away the agent we just loaded.
    setConfiguredSig(JSON.stringify(gridConfig(next, n)));
  }

  // Mouse pressed down on cell `index`: work out what this drag should do
  function beginStroke(index: number) {
    painting.current = true;

    // With the wall tool, starting on a wall means this drag erases walls,
    // starting anywhere else means it draws them
    strokeMode.current =
      (tool === "wall" || tool === "hunter") && cells[index] === tool ? "empty" : tool;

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
        // Walls, hunters and the eraser: never paint over the start or goal
        if (next[index] === "start" || next[index] === "goal") return old;
        // Don't let a dragged wall wipe out hunters by accident - use the
        // hunter tool or the eraser to remove one
        if (mode === "wall" && next[index] === "hunter") return old;
        next[index] = mode;
      }

      return next;
    });
  }

  // Change the grid size, keeping whatever drawing still fits
  function resize(n: number) {
    setCells((old) => {
      const next: Cell[] = new Array(n * n).fill("empty");
      const keep = Math.min(n, size);

      for (let y = 0; y < keep; y++) {
        for (let x = 0; x < keep; x++) {
          next[y * n + x] = old[y * size + x];
        }
      }

      // Shrinking can cut the start or the goal off the board, so put back
      // whichever went missing - without landing it on top of the other one.
      if (!next.includes("start")) {
        next[next.findIndex((c) => c !== "goal")] = "start";
      }
      if (!next.includes("goal")) {
        for (let i = n * n - 1; i >= 0; i--) {
          if (next[i] !== "start") {
            next[i] = "goal";
            break;
          }
        }
      }

      return next;
    });

    setSize(n);
    setSteps(suggestedSteps(n, cells.filter((c) => c === "hunter").length));
  }

  // ---------------------------------------------------------------- backend

  const config = gridConfig(cells, size);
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

  // Shrink the cells as the grid grows so the board stays about the same size
  const cellPx = Math.max(12, Math.min(28, Math.round(450 / size)));
  const agentIndex = agent ? agent[1] * size + agent[0] : -1;
  // Where the hunters are right now, as grid indices, for O(1) lookup
  const hunterNow = new Set(hunters.map(([x, y]) => y * size + x));
  const hunterCount = config.hunters.length;
  const percent = progress && progress.total ? (progress.done / progress.total) * 100 : 0;

  const successData = history.map((s) => ({ x: s.episode, y: s.successRate * 100 }));
  const lengthData = history.map((s) => ({ x: s.episode, y: s.avgLength }));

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

      {notice && !error && (
        <p className="mt-2 text-sm" style={{ color: "#2f9e44" }}>
          {notice}
        </p>
      )}

      {/* Tool picker and grid size */}
      <div className="my-4 flex flex-wrap items-center gap-2">
        {(["wall", "start", "goal", "hunter", "empty"] as Cell[]).map((t) => (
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

        <button onClick={() => setCells(makeGrid(size))} className="border px-3 py-1">
          clear grid
        </button>

        <span className="mx-2">|</span>

        <label className="flex items-center gap-2 text-sm">
          grid size
          <input
            type="range"
            min={MIN_SIZE}
            max={MAX_SIZE}
            value={size}
            disabled={busy}
            onChange={(e) => resize(Number(e.target.value))}
          />
          {size}x{size}
        </label>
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

      {/* Saving and loading agents */}
      <div className="my-4 flex flex-wrap items-center gap-2">
        <button
          onClick={() => send({ cmd: "export" })}
          disabled={offline || !configuredSig}
          className="border px-3 py-1 disabled:opacity-40"
        >
          save agent
        </button>
        <button
          onClick={() => {
            loadMode.current = "replace";
            fileInput.current?.click();
          }}
          disabled={offline || busy}
          className="border px-3 py-1 disabled:opacity-40"
        >
          load agent
        </button>
        <button
          onClick={() => {
            loadMode.current = "keep";
            // Make sure the server is holding the maze that's on screen
            // before we drop someone else's agent into it.
            ensureConfigured();
            fileInput.current?.click();
          }}
          disabled={offline || busy}
          className="border px-3 py-1 disabled:opacity-40"
        >
          load onto this maze
        </button>
        <input
          ref={fileInput}
          type="file"
          accept=".pt"
          style={{ display: "none" }}
          onChange={async (e) => {
            const file = e.target.files?.[0];
            // Clear it so picking the same file twice still fires onChange
            e.target.value = "";
            if (!file) return;
            send({
              cmd: "import",
              data: await fileToBase64(file),
              keepMaze: loadMode.current === "keep",
            });
          }}
        />
        <span className="text-sm" style={{ color: "#868e96" }}>
          &quot;load agent&quot; brings its maze along; &quot;onto this maze&quot; keeps yours
        </span>
      </div>

      {/* A borrowed agent is worth flagging - what you're watching is a
          memorised route being replayed somewhere it was never learned */}
      {transfer && !stale && (
        <div
          className="my-3 border px-3 py-2 text-sm"
          style={{ borderColor: "#862e9c", background: "#f8f0fc" }}
        >
          running a <b>borrowed agent</b>: {transfer.steps.toLocaleString()} steps
          of training on a different maze ({describeTransfer(transfer.difference)}).
          It has memorised a route rather than learned to see walls, so expect it
          to either walk the old route perfectly or get stuck against something new.
        </div>
      )}

      {/* Progress bar, only while fast-forwarding */}
      {progress && progress.total > 1 && (
        <div className="mb-3" style={{ width: 465, height: 6, background: "#e9ecef" }}>
          <div style={{ width: `${percent}%`, height: "100%", background: "#1971c2" }} />
        </div>
      )}

      <div className="flex flex-wrap items-start gap-6">
        {/* The grid. Click a cell to paint it, or hold the mouse down and drag */}
        <div
          className="inline-grid gap-px select-none"
          style={{
            gridTemplateColumns: `repeat(${size}, ${cellPx}px)`,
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
                width: cellPx,
                height: cellPx,
                padding: 0,
                background: COLORS[cell],
                position: "relative",
              }}
            >
              {/* The agent and the hunters are drawn on top of whatever cell
                  they're standing on, so they never have to be stored in the
                  grid array itself. They're positioned rather than laid out
                  so that a capture shows them on the same square. */}
              {hunterNow.has(index) && (
                <span
                  style={{
                    position: "absolute",
                    inset: Math.round(cellPx * 0.16),
                    borderRadius: 2,
                    background: HUNTER_COLOR,
                  }}
                />
              )}
              {index === agentIndex && (
                <span
                  style={{
                    position: "absolute",
                    inset: Math.round(cellPx * 0.18),
                    borderRadius: "50%",
                    background: AGENT_COLOR,
                  }}
                />
              )}
            </button>
          ))}
        </div>

        {/* How learning is going */}
        <div className="flex flex-col gap-3">
          <Chart
            title="How often it reaches the goal"
            data={successData}
            max={100}
            format={(v) => `${Math.round(v)}%`}
          />
          {hunterCount > 0 && (
            <Chart
              title="How often a hunter catches it"
              data={history.map((h) => ({ x: h.episode, y: h.captureRate * 100 }))}
              max={100}
              format={(v) => `${Math.round(v)}%`}
            />
          )}
          <Chart
            title="Steps taken per episode"
            data={lengthData}
            format={(v) => `${Math.round(v)}`}
            reference={
              info?.shortestPath
                ? { value: info.shortestPath, label: "best" }
                : undefined
            }
          />
        </div>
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
            <b>{Math.round(stats.successRate * 100)}%</b> of the time ·{" "}
            {hunterCount > 0 && (
              <>
                caught <b>{Math.round(stats.captureRate * 100)}%</b> ·{" "}
              </>
            )}
            average {stats.avgLength} steps per episode · randomness{" "}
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
              <b>
                {evaluation.outcome === "caught"
                  ? "caught by a hunter"
                  : "did not reach the goal"}
              </b>
            )}
          </p>
        )}

        <p className="mt-1" style={{ color: "#868e96" }}>
          walls: {config.walls.length} · hunters: {hunterCount} · painting with:{" "}
          {tool}
        </p>
      </div>
    </main>
  );
}
