"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Edge,
  Handle,
  MarkerType,
  Node,
  NodeProps,
  Position,
  ReactFlow,
  ReactFlowInstance,
  ReactFlowProvider,
  useNodesInitialized,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";

import type { AgentId, AgentNodeState } from "@/types/run";

interface AgentMeta {
  id: AgentId;
  label: string;
}

const AGENTS: AgentMeta[] = [
  { id: "research_lead", label: "Research Lead" },
  { id: "literature", label: "Literature" },
  { id: "data", label: "Data" },
  { id: "hypothesis", label: "Hypothesis" },
  { id: "experiment", label: "Experiment" },
  { id: "critic", label: "Critic" },
  { id: "report", label: "Report" },
];

const NODE_WIDTH = 128;
const NODE_HEIGHT = 124;

const STATE_DOT_COLOR: Record<AgentNodeState, string> = {
  waiting: "#8a8f98",
  running: "#a9bde8",
  done: "#8fd3e0",
  failed: "#f87171",
};

const HIDDEN_HANDLE_STYLE: React.CSSProperties = {
  opacity: 0,
  width: 1,
  height: 1,
  minWidth: 1,
  minHeight: 1,
  border: "none",
  background: "transparent",
  pointerEvents: "none",
};

function AgentIcon({ id, state }: { id: AgentId; state: AgentNodeState }) {
  if (state === "done") {
    return (
      <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#8fd3e0" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
        <polyline points="20 6 9 17 4 12" />
      </svg>
    );
  }
  const stroke = state === "failed" ? "#f87171" : state === "running" ? "#a9bde8" : "#cbd5e1";
  switch (id) {
    case "research_lead":
      return (
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke={stroke} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="12" cy="12" r="9" />
          <polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76" />
        </svg>
      );
    case "literature":
      return (
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke={stroke} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" />
          <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" />
        </svg>
      );
    case "data":
      return (
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke={stroke} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <ellipse cx="12" cy="5" rx="9" ry="3" />
          <path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3" />
          <path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5" />
        </svg>
      );
    case "hypothesis":
      return (
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke={stroke} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <path d="M9 18h6" />
          <path d="M10 22h4" />
          <path d="M12 2a7 7 0 0 0-4 12.7c.7.6 1 1.3 1 2.3h6c0-1 .3-1.7 1-2.3A7 7 0 0 0 12 2z" />
        </svg>
      );
    case "experiment":
      return (
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke={stroke} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <path d="M9 3h6" />
          <path d="M10 3v6l-5 9a2 2 0 0 0 1.7 3h10.6A2 2 0 0 0 19 18l-5-9V3" />
        </svg>
      );
    case "critic":
      return (
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke={stroke} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
        </svg>
      );
    case "report":
      return (
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke={stroke} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
          <polyline points="14 2 14 8 20 8" />
          <line x1="16" y1="13" x2="8" y2="13" />
          <line x1="16" y1="17" x2="8" y2="17" />
        </svg>
      );
  }
}

interface AgentNodeData {
  agentId: AgentId;
  label: string;
  state: AgentNodeState;
  isVertical: boolean;
  [key: string]: unknown;
}

function AgentOrbNode({ data }: NodeProps<Node<AgentNodeData>>) {
  const dotColor = STATE_DOT_COLOR[data.state];

  return (
    <div
      style={{
        width: NODE_WIDTH,
        height: NODE_HEIGHT,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "flex-start",
        position: "relative",
      }}
    >
      <Handle
        type="target"
        position={data.isVertical ? Position.Top : Position.Left}
        style={{
          ...HIDDEN_HANDLE_STYLE,
          top: data.isVertical ? 0 : 36,
          left: data.isVertical ? "50%" : 28,
        }}
      />
      {data.agentId === "hypothesis" && (
        <Handle
          id="retry-target"
          type="target"
          position={Position.Top}
          style={{ ...HIDDEN_HANDLE_STYLE, top: 0, left: "50%" }}
        />
      )}

      <div className={`agent-orb-shell orb-${data.state}`}>
        {data.state === "running" && <span className="orb-ring" aria-hidden="true" />}
        <div className="agent-orb-inner">
          <AgentIcon id={data.agentId} state={data.state} />
        </div>
      </div>

      <div className="agent-orb-label">{data.label}</div>
      <div className="agent-orb-status">
        <span className="status-dot" style={{ backgroundColor: dotColor }} />
        <span>{data.state}</span>
      </div>

      <Handle
        type="source"
        position={data.isVertical ? Position.Bottom : Position.Right}
        style={{
          ...HIDDEN_HANDLE_STYLE,
          top: data.isVertical ? 72 : 36,
          right: data.isVertical ? undefined : 28,
          left: data.isVertical ? "50%" : undefined,
        }}
      />
      {data.agentId === "critic" && (
        <Handle
          id="retry-source"
          type="source"
          position={Position.Top}
          style={{ ...HIDDEN_HANDLE_STYLE, top: 0, left: "50%" }}
        />
      )}
    </div>
  );
}

const NODE_TYPES = { agentOrb: AgentOrbNode };

interface AgentGraphProps {
  agentStates: Record<AgentId, AgentNodeState>;
  isReplaying: boolean;
  replayStep: number;
  replayTotal: number;
  retryActive: boolean;
  canReplay: boolean;
  onSkipReplay: () => void;
  onStartReplay: () => void;
}

function AgentGraphInner({
  agentStates,
  isReplaying,
  replayStep,
  replayTotal,
  retryActive,
  canReplay,
  onSkipReplay,
  onStartReplay,
}: AgentGraphProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const flowInstanceRef = useRef<ReactFlowInstance<Node<AgentNodeData>, Edge> | null>(
    null
  );
  const nodesInitialized = useNodesInitialized();
  const [isVertical, setIsVertical] = useState(false);

  useEffect(() => {
    const mq = window.matchMedia("(max-width: 900px)");
    const update = () => setIsVertical(mq.matches);
    update();
    mq.addEventListener("change", update);
    return () => mq.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    if (nodesInitialized) {
      flowInstanceRef.current?.fitView({ padding: 0.14 });
    }
  }, [nodesInitialized, isVertical]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver(() => {
      flowInstanceRef.current?.fitView({ padding: 0.14 });
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const nodes: Node<AgentNodeData>[] = useMemo(
    () =>
      AGENTS.map((agent, idx) => ({
        id: agent.id,
        type: "agentOrb",
        position: isVertical
          ? { x: 40, y: idx * 140 }
          : { x: idx * 168, y: 74 },
        width: NODE_WIDTH,
        height: NODE_HEIGHT,
        draggable: false,
        selectable: false,
        data: {
          agentId: agent.id,
          label: agent.label,
          state: agentStates[agent.id] || "waiting",
          isVertical,
        },
      })),
    [agentStates, isVertical]
  );

  const edges: Edge[] = useMemo(() => {
    const linearEdges: Edge[] = [];
    for (let i = 0; i < AGENTS.length - 1; i++) {
      const src = AGENTS[i].id;
      const tgt = AGENTS[i + 1].id;
      const isRunning = agentStates[tgt] === "running";
      const isDone = agentStates[src] === "done" && agentStates[tgt] === "done";
      const stroke = isRunning
        ? "#a9bde8"
        : isDone
          ? "#8fd3e0"
          : "rgba(255, 255, 255, 0.18)";
      linearEdges.push({
        id: `e-${src}-${tgt}`,
        source: src,
        target: tgt,
        animated: isRunning,
        markerEnd: { type: MarkerType.ArrowClosed, color: stroke },
        style: { stroke, strokeWidth: isRunning || isDone ? 2 : 1.5 },
      });
    }

    linearEdges.push({
      id: "e-crit-hyp-retry",
      source: "critic",
      sourceHandle: "retry-source",
      target: "hypothesis",
      targetHandle: "retry-target",
      type: "smoothstep",
      label: "Retry (max 2)",
      animated: retryActive,
      markerEnd: {
        type: MarkerType.ArrowClosed,
        color: retryActive ? "#a9bde8" : "rgba(255, 255, 255, 0.25)",
      },
      style: {
        stroke: retryActive ? "#a9bde8" : "rgba(255, 255, 255, 0.25)",
        strokeWidth: retryActive ? 2 : 1.5,
        strokeDasharray: "5 4",
      },
      labelBgStyle: {
        fill: "#0b0a10",
        fillOpacity: 0.85,
      },
      labelBgPadding: [6, 3],
      labelBgBorderRadius: 6,
      labelStyle: {
        fill: retryActive ? "#a9bde8" : "#9aa4b8",
        fontWeight: 500,
        fontSize: 12,
      },
    });

    return linearEdges;
  }, [agentStates, retryActive]);

  return (
    <section id="pipeline" className="pipeline-section">
      <div className="pipeline-header">
        <h2>Pipeline</h2>
        <div className="graph-controls">
          {isReplaying ? (
            <>
              <span className="status-inline">
                <span className="status-dot dot-running" />
                Replay ({replayStep}/{replayTotal})
              </span>
              <button
                type="button"
                className="btn-secondary"
                onClick={onSkipReplay}
              >
                Skip replay
              </button>
            </>
          ) : canReplay ? (
            <button
              type="button"
              className="btn-secondary"
              onClick={onStartReplay}
            >
              Replay
            </button>
          ) : null}
        </div>
      </div>

      <div
        ref={containerRef}
        className="agent-graph-wrapper"
        style={{
          width: "100%",
          height: isVertical ? 760 : 250,
          backgroundColor: "transparent",
        }}
      >
        <ReactFlow
          nodes={nodes}
          edges={edges}
          nodeTypes={NODE_TYPES}
          onInit={(instance) => {
            flowInstanceRef.current = instance;
            instance.fitView({ padding: 0.14 });
          }}
          fitView
          fitViewOptions={{ padding: 0.14 }}
          nodesDraggable={false}
          nodesConnectable={false}
          elementsSelectable={false}
          panOnDrag={false}
          zoomOnScroll={false}
          zoomOnPinch={false}
          zoomOnDoubleClick={false}
          preventScrolling={false}
          style={{ backgroundColor: "transparent" }}
          proOptions={{ hideAttribution: true }}
        />
      </div>
    </section>
  );
}

export default function AgentGraph(props: AgentGraphProps) {
  return (
    <ReactFlowProvider>
      <AgentGraphInner {...props} />
    </ReactFlowProvider>
  );
}
