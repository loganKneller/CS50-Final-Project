"use client";

// Much of the export types and functions (excluding the use states) were written by Claude Code. 
import { useCallback, useEffect, useRef, useState } from "react";

const SERVER = process.env.NEXT_PUBLIC_RL_SERVER ?? "ws://localhost:8000/ws";

// How many episodes of history to keep for the charts. A long watch session
// would otherwise grow this array without limit.
const HISTORY_CAP = 2000;

export type Point = [number, number];

/** Sent once per finished episode. This is what the charts will plot later. */
export type Stats = {
  type: "stats";
  episode: number;
  totalSteps: number;
  epsilon: number;
  success: boolean;
  length: number;
  reward: number;
  successRate: number;
  captureRate: number;
  avgLength: number;
  avgReward: number;
  /** "goal", "caught" or "timeout" - `success` alone can't tell a win from a loss */
  outcome: string;
};

/** The server's reply to "configure": confirms the maze it built. */
export type Configured = {
  type: "configured";
  width: number;
  height: number;
  start: Point;
  goal: Point;
  hunters: number[][];
  shortestPath: number | null;
  maxStepsPerEpisode: number;
};

/** The result of one greedy run with learning switched off. */
export type Evaluation = {
  type: "evaluation";
  success: boolean;
  outcome: string;
  hunterPath: number[][][];
  steps: number;
  optimal: number | null;
  reward: number;
  path: Point[];
  actions: string[];
};

/** The result of dropping a saved agent into a maze it never trained on. */
export type Transfer = {
  steps: number;
  trainedOn: { width: number; height: number; walls: number[][]; hunters: number[][] };
  difference: {
    wallsAdded: number;
    wallsRemoved: number;
    startMoved: boolean;
    goalMoved: boolean;
    huntersMoved: boolean;
  };
};

export type ServerState = "disconnected" | "idle" | "training" | "evaluating";

/** A loaded save file: the maze AND the agent that learned it. */
export type Imported = Configured & {
  walls: number[][];
  steps: number;
};

/** Hand the browser a file to save, from base64 the server sent us. */
function downloadBase64(filename: string, encoded: string) {
  const binary = atob(encoded);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);

  const url = URL.createObjectURL(new Blob([bytes], { type: "application/octet-stream" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

/** Read a file the user picked, as base64 we can put inside a JSON message. */
export async function fileToBase64(file: File): Promise<string> {
  const bytes = new Uint8Array(await file.arrayBuffer());

  // Build the string in chunks. Spreading 600,000 bytes into one
  // String.fromCharCode call overflows the argument stack and throws.
  let binary = "";
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    binary += String.fromCharCode(...bytes.subarray(i, i + CHUNK));
  }
  return btoa(binary);
}

/**
 * @param onImported called when a save file is loaded, so the page can redraw
 *   the board to the maze that came with it. It's a callback rather than a
 *   piece of state because reacting to it in an effect would mean setting
 *   state from an effect, which React 19 rightly complains about.
 */
export function useRlSocket(onImported?: (loaded: Imported) => void) {
  const [state, setState] = useState<ServerState>("disconnected");
  // True while training in watch mode, false while fast-forwarding. The speed
  // slider needs to know the difference so it doesn't interrupt a fast run.
  const [watching, setWatching] = useState(false);
  const [agent, setAgent] = useState<Point | null>(null);
  const [hunters, setHunters] = useState<number[][]>([]);
  const [stats, setStats] = useState<Stats | null>(null);
  const [history, setHistory] = useState<Stats[]>([]);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null);
  const [info, setInfo] = useState<Configured | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [transfer, setTransfer] = useState<Transfer | null>(null);

  const ws = useRef<WebSocket | null>(null);

  // Keep the newest callback in a ref: the socket is wired up once, so it
  // would otherwise capture whichever version existed on the first render.
  const importHandler = useRef(onImported);
  useEffect(() => {
    importHandler.current = onImported;
  }, [onImported]);

  useEffect(() => {
    const sock = new WebSocket(SERVER);
    ws.current = sock;

    sock.onopen = () => {
      setState("idle");
      setError(null);
    };
    sock.onclose = () => setState("disconnected");
    sock.onerror = () =>
      setError("can't reach the Python server - is uvicorn running on port 8000?");

    sock.onmessage = (e) => {
      const msg = JSON.parse(e.data);
      switch (msg.type) {
        case "frame":
          setAgent(msg.agent);
          if (msg.hunters) setHunters(msg.hunters);
          break;
        case "stats":
          setStats(msg);
          setHistory((h) => {
            if (h.length < HISTORY_CAP) return [...h, msg];
            // Rather than forgetting the start of the run, halve the
            // resolution of what we already have. The chart still covers the
            // whole run, just with fewer points.
            return [...h.filter((_, i) => i % 2 === 0), msg];
          });
          break;
        case "progress":
          setProgress({ done: msg.done, total: msg.total });
          break;
        case "status":
          setState(msg.state);
          setWatching(Boolean(msg.watching));
          break;
        case "model":
          downloadBase64(msg.filename, msg.data);
          setNotice(
            `saved ${msg.filename} (${Math.round(msg.bytes / 1024)} KB)`
          );
          break;
        case "transferred":
          // The maze on screen is deliberately left alone here - only the
          // weights moved - so this does NOT call the import handler.
          setInfo(msg);
          setStats(null);
          setHistory([]);
          setEvaluation(null);
          setProgress(null);
          setAgent(msg.start);
          setHunters(msg.hunters ?? []);
          setError(null);
          setTransfer({
            steps: msg.steps,
            trainedOn: msg.trainedOn,
            difference: msg.difference,
          });
          setNotice(
            `loaded an agent with ${msg.steps.toLocaleString()} steps of training on another maze`
          );
          break;
        case "imported":
          setTransfer(null);
          setInfo(msg);
          setStats(null);
          setHistory([]);
          setEvaluation(null);
          setProgress(null);
          setAgent(msg.start);
          setHunters(msg.hunters ?? []);
          setError(null);
          setNotice(`loaded an agent with ${msg.steps.toLocaleString()} steps of training`);
          importHandler.current?.(msg);
          break;
        case "configured":
          // A new maze means a new, untrained agent: clear the old numbers.
          setTransfer(null);
          setInfo(msg);
          setStats(null);
          setHistory([]);
          setEvaluation(null);
          setProgress(null);
          setAgent(msg.start);
          setHunters(msg.hunters ?? []);
          setError(null);
          setNotice(null);
          break;
        case "evaluation":
          setEvaluation(msg);
          break;
        case "error":
          setError(msg.message);
          break;
      }
    };

    // React runs effects twice in development, so this cleanup is what stops
    // us ending up with two live sockets fighting over the same agent.
    return () => sock.close();
  }, []);

  const send = useCallback((msg: Record<string, unknown>) => {
    const sock = ws.current;
    if (sock && sock.readyState === WebSocket.OPEN) sock.send(JSON.stringify(msg));
  }, []);

  return {
    state,
    watching,
    agent,
    hunters,
    stats,
    history,
    progress,
    evaluation,
    info,
    notice,
    transfer,
    error,
    send,
  };
}
