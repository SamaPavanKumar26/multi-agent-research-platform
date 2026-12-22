"use client";

import React, { useEffect, useMemo, useRef } from "react";
import {
  Background,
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
  x: number;
  y: number;
  sourcePosition: Position;
  targetPosition: Position;
}

const NODE_WIDTH = 170;
const NODE_HEIGHT = 74;

const AGENTS: AgentMeta[] = [
  {
    id: "research_lead",
    label: "Research Lead",
    x: 20,
    y: 30,
    sourcePosition: Position.Right,
    targetPosition: Position.Left,
  },
  {
    id: "literature",
    label: "Literature",
    x: 230,
    y: 30,
    sourcePosition: Position.Right,
    targetPosition: Position.Left,
  },
  {
    id: "data",
    label: "Data",
    x: 440,
    y: 30,
    sourcePosition: Position.Right,
    targetPosition: Position.Left,
  },
  {
    id: "hypothesis",
    label: "Hypothesis",
    x: 650,
    y: 30,
    sourcePosition: Position.Bottom,
    targetPosition: Position.Left,
  },
  {
    id: "experiment",
    label: "Experiment",
    x: 650,
    y: 195,
    sourcePosition: Position.Left,
    targetPosition: Position.Top,
  },
  {
    id: "critic",
    label: "Critic",
    x: 440,
    y: 195,
    sourcePosition: Position.Left,
    targetPosition: Position.Right,
  },
  {
    id: "report",
    label: "Report",
    x: 230,
    y: 195,
    sourcePosition: Position.Left,
    targetPosition: Position.Right,
  },
];

const STATE_STYLES: Record<
  AgentNodeState,
  { bg: string; border: string; text: string; badgeBg: string; badgeText: string }
> = {
  waiting: {
    bg: "#f8fafc",
    border: "#94a3b8",
    text: "#334155",
    badgeBg: "#e2e8f0",
    badgeText: "#475569",
  },
  running: {
    bg: "#dbeafe",
    border: "#2563eb",
    text: "#1e3a8a",
    badgeBg: "#2563eb",
    badgeText: "#ffffff",
  },
  done: {
    bg: "#dcfce7",
    border: "#16a34a",
    text: "#14532d",
    badgeBg: "#16a34a",
    badgeText: "#ffffff",
  },
  failed: {
    bg: "#fee2e2",
    border: "#dc2626",
    text: "#7f1d1d",
    badgeBg: "#dc2626",
    badgeText: "#ffffff",
  },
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

interface AgentNodeData {
  agentId: AgentId;
  label: string;
  state: AgentNodeState;
  sourcePosition: Position;
  targetPosition: Position;
  [key: string]: unknown;
}

function AgentCardNode({ data }: NodeProps<Node<AgentNodeData>>) {
  const palette = STATE_STYLES[data.state];

  return (
    <div
      style={{
        width: NODE_WIDTH,
        height: NODE_HEIGHT,
        padding: "10px 12px",
        borderRadius: 10,
        border: `2.5px solid ${palette.border}`,
        background: palette.bg,
        color: palette.text,
        boxShadow:
          data.state === "running"
            ? "0 0 0 4px rgba(37, 99, 235, 0.25)"
            : "0 1px 3px rgba(15, 23, 42, 0.08)",
        textAlign: "center",
        display: "flex",
        flexDirection: "column",
        justifyContent: "center",
        alignItems: "center",
      }}
    >
      <Handle
        type="target"
        position={data.targetPosition}
        style={HIDDEN_HANDLE_STYLE}
      />
      {data.agentId === "hypothesis" && (
        <Handle
          id="retry-target"
          type="target"
          position={Position.Bottom}
          style={{ ...HIDDEN_HANDLE_STYLE, left: "25%" }}
        />
      )}
      <div style={{ fontWeight: 700, fontSize: 15, marginBottom: 6 }}>
        {data.label}
      </div>
      <span
        style={{
          display: "inline-block",
          fontSize: 11,
          fontWeight: 700,
          letterSpacing: "0.05em",
          textTransform: "uppercase",
          padding: "2px 8px",
          borderRadius: 999,
          background: palette.badgeBg,
          color: palette.badgeText,
        }}
      >
        {data.state}
      </span>
      <Handle
        type="source"
        position={data.sourcePosition}
        style={HIDDEN_HANDLE_STYLE}
      />
      {data.agentId === "critic" && (
        <Handle
          id="retry-source"
          type="source"
          position={Position.Top}
          style={HIDDEN_HANDLE_STYLE}
        />
      )}
    </div>
  );
}

const NODE_TYPES = { agentCard: AgentCardNode };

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

  useEffect(() => {
    if (nodesInitialized) {
      flowInstanceRef.current?.fitView({ padding: 0.12 });
    }
  }, [nodesInitialized]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver(() => {
      flowInstanceRef.current?.fitView({ padding: 0.12 });
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const nodes: Node<AgentNodeData>[] = useMemo(
    () =>
      AGENTS.map((agent) => ({
        id: agent.id,
        type: "agentCard",
        position: { x: agent.x, y: agent.y },
        width: NODE_WIDTH,
        height: NODE_HEIGHT,
        draggable: false,
        selectable: false,
        data: {
          agentId: agent.id,
          label: agent.label,
          state: agentStates[agent.id] || "waiting",
          sourcePosition: agent.sourcePosition,
          targetPosition: agent.targetPosition,
        },
      })),
    [agentStates]
  );

  const edges: Edge[] = useMemo(
    () => [
      {
        id: "e-lead-lit",
        source: "research_lead",
        target: "literature",
        markerEnd: { type: MarkerType.ArrowClosed, color: "#64748b" },
        style: { stroke: "#64748b", strokeWidth: 2 },
      },
      {
        id: "e-lit-data",
        source: "literature",
        target: "data",
        markerEnd: { type: MarkerType.ArrowClosed, color: "#64748b" },
        style: { stroke: "#64748b", strokeWidth: 2 },
      },
      {
        id: "e-data-hyp",
        source: "data",
        target: "hypothesis",
        markerEnd: { type: MarkerType.ArrowClosed, color: "#64748b" },
        style: { stroke: "#64748b", strokeWidth: 2 },
      },
      {
        id: "e-hyp-exp",
        source: "hypothesis",
        target: "experiment",
        markerEnd: { type: MarkerType.ArrowClosed, color: "#64748b" },
        style: { stroke: "#64748b", strokeWidth: 2 },
      },
      {
        id: "e-exp-crit",
        source: "experiment",
        target: "critic",
        markerEnd: { type: MarkerType.ArrowClosed, color: "#64748b" },
        style: { stroke: "#64748b", strokeWidth: 2 },
      },
      {
        id: "e-crit-rep",
        source: "critic",
        target: "report",
        markerEnd: { type: MarkerType.ArrowClosed, color: "#64748b" },
        style: { stroke: "#64748b", strokeWidth: 2 },
      },
      {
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
          color: retryActive ? "#d97706" : "#64748b",
        },
        style: {
          stroke: retryActive ? "#d97706" : "#64748b",
          strokeWidth: retryActive ? 3 : 2,
          strokeDasharray: "6 4",
        },
        labelBgStyle: {
          fill: "#f8fafc",
          fillOpacity: 0.95,
        },
        labelBgPadding: [6, 3],
        labelBgBorderRadius: 4,
        labelStyle: {
          fill: retryActive ? "#b45309" : "#475569",
          fontWeight: 700,
          fontSize: 12,
        },
      },
    ],
    [retryActive]
  );

  return (
    <div className="panel">
      <div className="panel-header">
        <h2>Pipeline Graph (7 Agents)</h2>
        <div className="graph-controls">
          {isReplaying ? (
            <>
              <span className="replay-badge">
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
          height: 310,
          borderRadius: 8,
          overflow: "hidden",
          backgroundColor: "#f8fafc",
        }}
      >
        <ReactFlow
          nodes={nodes}
          edges={edges}
          nodeTypes={NODE_TYPES}
          onInit={(instance) => {
            flowInstanceRef.current = instance;
            instance.fitView({ padding: 0.12 });
          }}
          fitView
          fitViewOptions={{ padding: 0.12 }}
          nodesDraggable={false}
          nodesConnectable={false}
          elementsSelectable={false}
          panOnDrag={false}
          zoomOnScroll={false}
          zoomOnPinch={false}
          zoomOnDoubleClick={false}
          preventScrolling={false}
          style={{ backgroundColor: "#f8fafc" }}
          proOptions={{ hideAttribution: true }}
        >
          <Background gap={20} size={1.2} color="#cbd5e1" />
        </ReactFlow>
      </div>
    </div>
  );
}

export default function AgentGraph(props: AgentGraphProps) {
  return (
    <ReactFlowProvider>
      <AgentGraphInner {...props} />
    </ReactFlowProvider>
  );
}
