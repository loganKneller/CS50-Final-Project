"use client";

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
  avgLength: number;
  avgReward: number;
};

/** The server's reply to "configure": confirms the maze it built. */
export type Configured = {
  type: "configured";
  width: number;
  height: number;
  start: Point;
  goal: Point;
  shortestPath: number | null;
  maxStepsPerEpisode: number;
};

/** The result of one greedy run with learning switched off. */
export type Evaluation = {
  type: "evaluation";
  success: boolean;
  steps: number;
  optimal: number | null;
  reward: number;
  path: Point[];
  actions: string[];
};

export type ServerState = "disconnected" | "idle" | "training" | "evaluating";

export function useRlSocket() {
  const [state, setState] = useState<ServerState>("disconnected");
  // True while training in watch mode, false while fast-forwarding. The speed
  // slider needs to know the difference so it doesn't interrupt a fast run.
  const [watching, setWatching] = useState(false);
  const [agent, setAgent] = useState<Point | null>(null);
  const [stats, setStats] = useState<Stats | null>(null);
  const [history, setHistory] = useState<Stats[]>([]);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null);
  const [info, setInfo] = useState<Configured | null>(null);
  const [error, setError] = useState<string | null>(null);

  const ws = useRef<WebSocket | null>(null);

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
        case "configured":
          // A new maze means a new, untrained agent: clear the old numbers.
          setInfo(msg);
          setStats(null);
          setHistory([]);
          setEvaluation(null);
          setProgress(null);
          setAgent(msg.start);
          setError(null);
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

  return { state, watching, agent, stats, history, progress, evaluation, info, error, send };
}
