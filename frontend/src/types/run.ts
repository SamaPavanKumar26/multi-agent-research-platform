export type RunStatus = "queued" | "running" | "completed" | "failed";

export type AgentId =
  | "research_lead"
  | "literature"
  | "data"
  | "hypothesis"
  | "experiment"
  | "critic"
  | "report";

export type AgentNodeState = "waiting" | "running" | "done" | "failed";

export interface RunRecord {
  run_id: string;
  question: string;
  topic: string | null;
  status: RunStatus;
  current_agent: string | null;
  error: string | null;
  execution_log: string[];
  retry_count: number;
  critic_approved: boolean;
  created_at: string;
  updated_at: string;
}
