"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";

import AgentGraph from "@/components/AgentGraph";
import DotText from "@/components/DotText";
import LightRibbons from "@/components/LightRibbons";
import ParticleBackground from "@/components/ParticleBackground";
import ReportViewer from "@/components/ReportViewer";
import type { AgentId, AgentNodeState, RunRecord } from "@/types/run";

const AGENT_ORDER: AgentId[] = [
  "research_lead",
  "literature",
  "data",
  "hypothesis",
  "experiment",
  "critic",
  "report",
];

const NAV_ITEMS = [
  { id: "pipeline", label: "Pipeline", href: "#pipeline" },
  { id: "run-form", label: "New run", href: "#run-form" },
  { id: "report-panel", label: "Report", href: "#report-panel" },
] as const;

const REPLAY_INTERVAL_MS = 700;
const POLL_INTERVAL_MS = 1000;

function makeInitialAgentStates(): Record<AgentId, AgentNodeState> {
  return {
    research_lead: "waiting",
    literature: "waiting",
    data: "waiting",
    hypothesis: "waiting",
    experiment: "waiting",
    critic: "waiting",
    report: "waiting",
  };
}

function deriveAgentStatesFromRun(run: RunRecord): Record<AgentId, AgentNodeState> {
  const states = makeInitialAgentStates();
  for (const agent of run.execution_log) {
    if (agent in states) {
      states[agent as AgentId] = "done";
    }
  }
  if (run.status === "running" && run.current_agent && run.current_agent in states) {
    states[run.current_agent as AgentId] = "running";
  } else if (run.status === "failed" && run.current_agent && run.current_agent in states) {
    states[run.current_agent as AgentId] = "failed";
  }
  return states;
}

function deriveReplayStates(
  log: string[],
  stepIndex: number
): { states: Record<AgentId, AgentNodeState>; retryActive: boolean } {
  const states = makeInitialAgentStates();
  for (let i = 0; i < stepIndex; i++) {
    const agent = log[i];
    if (agent in states) {
      states[agent as AgentId] = "done";
    }
  }
  const active = log[stepIndex];
  if (active && active in states) {
    states[active as AgentId] = "running";
  }
  const prev = stepIndex > 0 ? log[stepIndex - 1] : null;
  const retryActive = prev === "critic" && active === "hypothesis";
  return { states, retryActive };
}

function formatBackendError(err: unknown): string {
  if (err instanceof TypeError) {
    return "Cannot reach the backend at 127.0.0.1:8000. Please verify uvicorn is running.";
  }
  if (err instanceof Error) {
    return err.message;
  }
  return "An unexpected error occurred.";
}

export default function HomePage() {
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [activeRun, setActiveRun] = useState<RunRecord | null>(null);
  const [agentStates, setAgentStates] = useState<Record<AgentId, AgentNodeState>>(
    makeInitialAgentStates
  );
  const [reportMarkdown, setReportMarkdown] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [question, setQuestion] = useState("");
  const [topic, setTopic] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const [isReplaying, setIsReplaying] = useState(false);
  const [replayStep, setReplayStep] = useState(0);
  const [replayTotal, setReplayTotal] = useState(0);
  const [retryActive, setRetryActive] = useState(false);

  const [isScrolled, setIsScrolled] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [activeNav, setActiveNav] = useState<string | null>(null);
  const [hoveredNav, setHoveredNav] = useState<string | null>(null);

  const pollTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const replayTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const sessionRef = useRef(0);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const cancelTimers = useCallback(() => {
    if (pollTimerRef.current !== null) {
      clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    if (replayTimerRef.current !== null) {
      clearTimeout(replayTimerRef.current);
      replayTimerRef.current = null;
    }
  }, []);

  const fetchRunsList = useCallback(async () => {
    try {
      const resp = await fetch("/api/runs");
      if (!resp.ok) {
        throw new Error(`Failed to load past runs (HTTP ${resp.status}).`);
      }
      const data = await resp.json();
      setRuns(data.runs || []);
    } catch (err) {
      setErrorMsg(formatBackendError(err));
    }
  }, []);

  const fetchReport = useCallback(async (runId: string, sessionId: number) => {
    try {
      const resp = await fetch(`/api/runs/${runId}/report`);
      if (sessionId !== sessionRef.current) return;
      if (!resp.ok) {
        const body = await resp.json().catch(() => ({}));
        throw new Error(body.detail || `Failed to load report (HTTP ${resp.status}).`);
      }
      const text = await resp.text();
      if (sessionId !== sessionRef.current) return;
      setReportMarkdown(text);
    } catch (err) {
      if (sessionId === sessionRef.current) {
        setErrorMsg(formatBackendError(err));
      }
    }
  }, []);

  const startReplay = useCallback(
    (run: RunRecord, sessionId: number) => {
      cancelTimers();
      const log =
        run.execution_log && run.execution_log.length > 0
          ? run.execution_log
          : AGENT_ORDER;
      setIsReplaying(true);
      setReplayTotal(log.length);

      let idx = 0;
      const tick = () => {
        if (sessionId !== sessionRef.current) return;
        if (idx >= log.length) {
          setIsReplaying(false);
          setRetryActive(false);
          setAgentStates(deriveAgentStatesFromRun(run));
          return;
        }
        const { states, retryActive: isRetry } = deriveReplayStates(log, idx);
        setAgentStates(states);
        setRetryActive(isRetry);
        setReplayStep(idx + 1);
        idx += 1;
        replayTimerRef.current = setTimeout(tick, REPLAY_INTERVAL_MS);
      };

      tick();
    },
    [cancelTimers]
  );

  const handleSkipReplay = useCallback(() => {
    if (replayTimerRef.current !== null) {
      clearTimeout(replayTimerRef.current);
      replayTimerRef.current = null;
    }
    setIsReplaying(false);
    setRetryActive(false);
    if (activeRun) {
      setAgentStates(deriveAgentStatesFromRun(activeRun));
    }
  }, [activeRun]);

  const pollRun = useCallback(
    async (runId: string, sessionId: number, replayOnComplete: boolean) => {
      if (sessionId !== sessionRef.current) return;
      try {
        const resp = await fetch(`/api/runs/${runId}`);
        if (sessionId !== sessionRef.current) return;
        if (!resp.ok) {
          const body = await resp.json().catch(() => ({}));
          throw new Error(body.detail || `Failed to fetch run (HTTP ${resp.status}).`);
        }
        const run: RunRecord = await resp.json();
        if (sessionId !== sessionRef.current) return;

        setActiveRun(run);
        setAgentStates(deriveAgentStatesFromRun(run));

        if (run.status === "queued" || run.status === "running") {
          pollTimerRef.current = setTimeout(
            () => pollRun(runId, sessionId, replayOnComplete),
            POLL_INTERVAL_MS
          );
          return;
        }

        fetchRunsList();
        if (run.status === "failed") {
          setErrorMsg(run.error || "Run failed.");
          return;
        }

        if (run.status === "completed") {
          await fetchReport(run.run_id, sessionId);
          if (sessionId !== sessionRef.current) return;
          if (replayOnComplete) {
            startReplay(run, sessionId);
          }
        }
      } catch (err) {
        if (sessionId === sessionRef.current) {
          setErrorMsg(formatBackendError(err));
        }
      }
    },
    [fetchReport, fetchRunsList, startReplay]
  );

  useEffect(() => {
    fetchRunsList();
    const updateScrollAndNav = () => {
      setIsScrolled(window.scrollY > 40);

      const heroEl = document.querySelector(".hero-section");
      if (heroEl) {
        const heroRect = heroEl.getBoundingClientRect();
        if (heroRect.bottom > window.innerHeight * 0.45) {
          setActiveNav(null);
          return;
        }
      }

      const probeY = window.innerHeight * 0.35;
      let matched: string | null = null;
      for (const item of NAV_ITEMS) {
        const el = document.getElementById(item.id);
        if (!el) continue;
        const rect = el.getBoundingClientRect();
        if (rect.top <= probeY && rect.bottom >= 80) {
          matched = item.id;
        }
      }
      setActiveNav(matched);
    };

    updateScrollAndNav();
    window.addEventListener("scroll", updateScrollAndNav, { passive: true });
    return () => {
      window.removeEventListener("scroll", updateScrollAndNav);
      sessionRef.current += 1;
      cancelTimers();
    };
  }, [cancelTimers, fetchRunsList]);

  const handleSelectRun = (runId: string) => {
    sessionRef.current += 1;
    const sessionId = sessionRef.current;
    cancelTimers();
    setIsReplaying(false);
    setRetryActive(false);
    setReportMarkdown(null);
    setErrorMsg(null);
    setDrawerOpen(false);
    pollRun(runId, sessionId, false);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isSubmitting) return;

    if (!file) {
      setErrorMsg("Please select a CSV file.");
      return;
    }
    if (!question.trim()) {
      setErrorMsg("Please enter a research question.");
      return;
    }

    sessionRef.current += 1;
    const sessionId = sessionRef.current;
    cancelTimers();
    setIsReplaying(false);
    setRetryActive(false);
    setReportMarkdown(null);
    setErrorMsg(null);
    setAgentStates(makeInitialAgentStates());
    setIsSubmitting(true);

    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("question", question.trim());
      if (topic.trim()) {
        formData.append("topic", topic.trim());
      }

      const resp = await fetch("/api/runs", {
        method: "POST",
        body: formData,
      });
      if (sessionId !== sessionRef.current) return;

      if (!resp.ok) {
        const body = await resp.json().catch(() => ({}));
        throw new Error(body.detail || `Submission failed (HTTP ${resp.status}).`);
      }

      const created = await resp.json();
      if (sessionId !== sessionRef.current) return;

      setQuestion("");
      setTopic("");
      setFile(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }

      await fetchRunsList();
      if (sessionId !== sessionRef.current) return;
      pollRun(created.run_id, sessionId, true);
    } catch (err) {
      if (sessionId === sessionRef.current) {
        setErrorMsg(formatBackendError(err));
      }
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleManualReplay = () => {
    if (!activeRun || activeRun.status !== "completed") return;
    sessionRef.current += 1;
    const sessionId = sessionRef.current;
    startReplay(activeRun, sessionId);
  };

  const latestCompletedRun = runs.find((r) => r.status === "completed") || null;

  const handleWatchDemo = async () => {
    if (!latestCompletedRun) return;
    sessionRef.current += 1;
    const sessionId = sessionRef.current;
    cancelTimers();
    setIsReplaying(false);
    setRetryActive(false);
    setReportMarkdown(null);
    setErrorMsg(null);
    document.getElementById("pipeline")?.scrollIntoView({ behavior: "smooth" });
    await pollRun(latestCompletedRun.run_id, sessionId, true);
  };

  const highlightedNav = hoveredNav ?? activeNav;
  const navIndex = NAV_ITEMS.findIndex((item) => item.id === highlightedNav);

  return (
    <>
      <div className="aurora-fixed-layer" aria-hidden="true">
        <ParticleBackground />
      </div>
      <div className="aurora-blue-tint" aria-hidden="true" />
      <div className="page-dark-overlay" aria-hidden="true" />

      <nav className={`floating-nav ${isScrolled ? "scrolled" : ""}`}>
        <div className="nav-left">
          <svg
            width="20"
            height="20"
            viewBox="0 0 24 24"
            fill="none"
            aria-hidden="true"
          >
            <circle cx="12" cy="12" r="9" stroke="#a9bde8" strokeWidth="1.8" />
            <circle cx="12" cy="12" r="3" fill="#8fd3e0" />
          </svg>
          <span className="nav-brand">Research Lab</span>
        </div>

        <div
          className="nav-links"
          onMouseLeave={() => setHoveredNav(null)}
        >
          <span
            className="nav-slider"
            style={{
              opacity: navIndex >= 0 ? 1 : 0,
              transform: `translateX(${Math.max(0, navIndex) * 100}%)`,
            }}
            aria-hidden="true"
          />
          {NAV_ITEMS.map((item) => (
            <a
              key={item.id}
              href={item.href}
              className={`nav-link ${highlightedNav === item.id ? "active" : ""}`}
              onMouseEnter={() => setHoveredNav(item.id)}
              onClick={() => setActiveNav(item.id)}
            >
              {item.label}
            </a>
          ))}
        </div>

        <div className="nav-right">
          <span className="status-inline">
            <span
              className={`status-dot dot-${activeRun ? activeRun.status : "waiting"}`}
            />
            <span>{activeRun ? activeRun.status : "idle"}</span>
          </span>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setDrawerOpen(true)}
          >
            History
          </button>
        </div>
      </nav>

      <div className="page-root">
        <section className="hero-section">
          <div className="hero-ribbons" aria-hidden="true">
            <LightRibbons />
          </div>
          <div className="hero-left-fade" aria-hidden="true" />
          <div className="hero-inner">
            <div className="hero-content">
              <div className="hero-pill">
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="#7cb4ff"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M12 3l1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3z" />
                </svg>
                <span>AI Research Platform</span>
              </div>
              <h1 className="hero-title">
                Seven agents.
                <br />
                One <span className="hero-title-gradient">research</span> report.
              </h1>
              <p className="hero-subtitle">
                Upload a dataset, ask a question, watch it work.
              </p>
              <div className="hero-actions">
                <a href="#workspace" className="hero-button">
                  <span>Start a run</span>
                  <span aria-hidden="true">→</span>
                </a>
                <button
                  type="button"
                  className="demo-button"
                  disabled={!latestCompletedRun}
                  onClick={handleWatchDemo}
                >
                  <span className="demo-play-circle" aria-hidden="true">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor">
                      <polygon points="6 4 20 12 6 20 6 4" />
                    </svg>
                  </span>
                  <span>Watch demo</span>
                </button>
              </div>
            </div>
          </div>
          <div className="hero-dottext" aria-hidden="true">
            <DotText />
          </div>
        </section>

        <div id="workspace" className="app-shell">
          <div className="container">
            {errorMsg && <div className="error-banner">{errorMsg}</div>}

            <AgentGraph
              agentStates={agentStates}
              isReplaying={isReplaying}
              replayStep={replayStep}
              replayTotal={replayTotal}
              retryActive={retryActive}
              canReplay={activeRun?.status === "completed"}
              onSkipReplay={handleSkipReplay}
              onStartReplay={handleManualReplay}
            />

            <div className="workspace-grid">
              <div id="run-form" className="panel">
                <div className="panel-header">
                  <h2>New Run</h2>
                </div>
                <form onSubmit={handleSubmit}>
                  <div className="form-group">
                    <label htmlFor="csv-file">Dataset (CSV)</label>
                    <div
                      className={`dropzone ${isDragging ? "dragging" : ""}`}
                      onDragOver={(e) => {
                        e.preventDefault();
                        setIsDragging(true);
                      }}
                      onDragLeave={() => setIsDragging(false)}
                      onDrop={(e) => {
                        e.preventDefault();
                        setIsDragging(false);
                        const dropped = e.dataTransfer.files?.[0];
                        if (dropped) {
                          setFile(dropped);
                        }
                      }}
                      onClick={() => fileInputRef.current?.click()}
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          fileInputRef.current?.click();
                        }
                      }}
                    >
                      <input
                        id="csv-file"
                        ref={fileInputRef}
                        type="file"
                        accept=".csv,text/csv"
                        className="sr-only-input"
                        onChange={(e) => setFile(e.target.files?.[0] || null)}
                      />
                      <span className="dropzone-text">
                        {file ? file.name : "Drop a CSV file here, or click to browse"}
                      </span>
                    </div>
                  </div>
                  <div className="form-group">
                    <label htmlFor="question">Research Question</label>
                    <input
                      id="question"
                      type="text"
                      placeholder="Does variant B increase revenue_usd?"
                      value={question}
                      onChange={(e) => setQuestion(e.target.value)}
                    />
                  </div>
                  <div className="form-group">
                    <label htmlFor="topic">arXiv Topic (Optional)</label>
                    <input
                      id="topic"
                      type="text"
                      placeholder="A/B testing online revenue"
                      value={topic}
                      onChange={(e) => setTopic(e.target.value)}
                    />
                  </div>
                  <button
                    type="submit"
                    className="btn-primary"
                    disabled={isSubmitting}
                  >
                    {isSubmitting ? "Submitting..." : "Run Analysis"}
                  </button>
                </form>
              </div>

              <div id="report-panel">
                <ReportViewer
                  markdown={reportMarkdown}
                  isReplaying={isReplaying}
                  status={activeRun?.status || null}
                />
              </div>
            </div>
          </div>
        </div>
      </div>

      {drawerOpen && (
        <div
          className="drawer-backdrop"
          onClick={() => setDrawerOpen(false)}
          aria-hidden="true"
        />
      )}
      <aside
        className={`history-drawer ${drawerOpen ? "open" : ""}`}
        aria-label="Past runs"
      >
        <div className="panel-header">
          <h2>Past Runs</h2>
          <div className="graph-controls">
            <button
              type="button"
              className="btn-secondary"
              onClick={fetchRunsList}
            >
              Refresh
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => setDrawerOpen(false)}
            >
              Close
            </button>
          </div>
        </div>
        {runs.length === 0 ? (
          <p className="muted-note">No runs recorded yet.</p>
        ) : (
          <ul className="runs-list">
            {runs.map((r) => (
              <li key={r.run_id}>
                <button
                  type="button"
                  className={`run-item ${
                    activeRun?.run_id === r.run_id ? "active" : ""
                  }`}
                  onClick={() => handleSelectRun(r.run_id)}
                >
                  <div className="run-item-top">
                    <span className="status-inline">
                      <span className={`status-dot dot-${r.status}`} />
                      <span>{r.status}</span>
                    </span>
                    <span className="run-id-text">{r.run_id.slice(0, 8)}</span>
                  </div>
                  <span className="run-question">{r.question}</span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </aside>
    </>
  );
}
