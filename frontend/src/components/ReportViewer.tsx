"use client";

import React from "react";
import ReactMarkdown from "react-markdown";

interface ReportViewerProps {
  markdown: string | null;
  isReplaying: boolean;
  status: string | null;
}

export default function ReportViewer({
  markdown,
  isReplaying,
  status,
}: ReportViewerProps) {
  return (
    <div className="panel report-panel">
      <div className="panel-header">
        <h2>Research Report</h2>
      </div>
      {isReplaying ? (
        <p className="muted-note">
          Replay in progress — the report will appear once replay finishes (or click &ldquo;Skip replay&rdquo;).
        </p>
      ) : status === "completed" && markdown ? (
        <div className="markdown-body">
          {/* No rehype-raw: raw HTML is never rendered */}
          <ReactMarkdown>{markdown}</ReactMarkdown>
        </div>
      ) : status === "queued" || status === "running" ? (
        <p className="muted-note">Run is {status}. Waiting for completion...</p>
      ) : status === "failed" ? (
        <p className="muted-note">No report generated because this run failed.</p>
      ) : (
        <p className="muted-note">
          Submit a CSV and research question, or select a past run to view its report.
        </p>
      )}
    </div>
  );
}
