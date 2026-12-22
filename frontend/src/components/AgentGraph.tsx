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

const NODE_WIDTH = 168;
const NODE_HEIGHT = 64;

const AGENTS: AgentMeta[] = [
  {
    id: "research_lead",
    label: "Research Lead",
    x: 16,
    y: 24,
    sourcePosition: Position.Right,
    targetPosition: Position.Left,
  },
  {
    id: "literature",
    label: "Literature",
    x: 224,
    y: 24,
    sourcePosition: Position.Right,
    targetPosition: Position.Left,
  },
  {
    id: "data",
    label: "Data",
    x: 432,
    y: 24,
    sourcePosition: Position.Right,
    targetPosition: Position.Left,
  },
  {
    id: "hypothesis",
    label: "Hypothesis",
    x: 640,
    y: 24,
    sourcePosition: Position.Bottom,
    targetPosition: Position.Left,
  },
  {
    id: "experiment",
    label: "Experiment",
    x: 640,
    y: 176,
    sourcePosition: Position.Left,
    targetPosition: Position.Top,
  },
  {
    id: "critic",
    label: "Critic",
    x: 432,
    y: 176,
    sourcePosition: Position.Left,
    targetPosition: Position.Right,
  },
  {
    id: "report",
    label: "Report",
    x: 224,
    y: 176,
    sourcePosition: Position.Left,
    targetPosition: Position.Right,
  },
];

const STATE_DOT_COLOR: Record<AgentNodeState, string> = {
  waiting: "#8a8f98",
  running: "#a9bde8",
  done: "#4ade80",
  failed: "#f87171",
};

const STATE_BORDER_COLOR: Record<AgentNodeState, string> = {
  waiting: "rgba(255, 255, 255, 0.08)",
  running: "#a9bde8",
  done: "rgba(74, 222, 128, 0.45)",
  failed: "rgba(248, 113, 113, 0.55)",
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
  const dotColor = STATE_DOT_COLOR[data.state];
  const borderColor = STATE_BORDER_COLOR[data.state];

  return (
    <div
      style={{
        width: NODE_WIDTH,
        height: NODE_HEIGHT,
        padding: "8px 12px",
        borderRadius: 16,
        border: `1px solid ${borderColor}`,
        background: "rgba(16, 15, 24, 0.6)",
        backdropFilter: "blur(20px)",
        WebkitBackdropFilter: "blur(20px)",
        color: "#e8e9eb",
        display: "flex",
        flexDirection: "column",
        justifyContent: "center",
        alignItems: "center",
        gap: 4,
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
      <div style={{ fontWeight: 600, fontSize: 14, lineHeight: 1.2 }}>
        {data.label}
      </div>
      <div
        style={{
          display: "inline-flex",
          alignItems: "center",
          gap: 6,
          fontSize: 13,
          color: "#8a8f98",
        }}
      >
        <span
          style={{
            width: 6,
            height: 6,
            borderRadius: "50%",
            backgroundColor: dotColor,
            display: "inline-block",
          }}
        />
        <span>{data.state}</span>
      </div>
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
      flowInstanceRef.current?.fitView({ padding: 0.18 });
    }
  }, [nodesInitialized]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver(() => {
      flowInstanceRef.current?.fitView({ padding: 0.18 });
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

  const edges: Edge[] = useMemo(() => {
    const edgeFor = (
      id: string,
      source: AgentId,
      target: AgentId
    ): Edge => {
      const isAnimated = agentStates[target] === "running";
      const stroke = isAnimated ? "#a9bde8" : "rgba(255, 255, 255, 0.2)";
      return {
        id,
        source,
        target,
        animated: isAnimated,
        markerEnd: { type: MarkerType.ArrowClosed, color: stroke },
        style: { stroke, strokeWidth: isAnimated ? 2 : 1.5 },
      };
    };

    return [
      edgeFor("e-lead-lit", "research_lead", "literature"),
      edgeFor("e-lit-data", "literature", "data"),
      edgeFor("e-data-hyp", "data", "hypothesis"),
      edgeFor("e-hyp-exp", "hypothesis", "experiment"),
      edgeFor("e-exp-crit", "experiment", "critic"),
      edgeFor("e-crit-rep", "critic", "report"),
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
          color: retryActive ? "#a9bde8" : "rgba(255, 255, 255, 0.2)",
        },
        style: {
          stroke: retryActive ? "#a9bde8" : "rgba(255, 255, 255, 0.2)",
          strokeWidth: retryActive ? 2 : 1.5,
          strokeDasharray: "5 4",
        },
        labelBgStyle: {
          fill: "#0b0a10",
          fillOpacity: 0.85,
        },
        labelBgPadding: [6, 3],
        labelBgBorderRadius: 4,
        labelStyle: {
          fill: retryActive ? "#a9bde8" : "#9aa4b8",
          fontWeight: 500,
          fontSize: 13,
        },
      },
    ];
  }, [agentStates, retryActive]);

  return (
    <div className="panel">
      <div className="panel-header">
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
          height: 328,
          borderRadius: 16,
          overflow: "hidden",
          backgroundColor: "transparent",
          border: "1px solid rgba(255, 255, 255, 0.08)",
        }}
      >
        <ReactFlow
          nodes={nodes}
          edges={edges}
          nodeTypes={NODE_TYPES}
          onInit={(instance) => {
            flowInstanceRef.current = instance;
            instance.fitView({ padding: 0.18 });
          }}
          fitView
          fitViewOptions={{ padding: 0.18 }}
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
        >
          <Background gap={24} size={1} color="rgba(255, 255, 255, 0.08)" />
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
