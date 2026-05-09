import { useState } from "react";
import { ChevronDown, ChevronUp, FlaskConical, Loader2 } from "lucide-react";
import { postEvaluate } from "../api/client";
import type { EvaluateApiResponse } from "../types";

const METRIC_LABELS: Record<string, string> = {
  faithfulness: "Faithfulness",
  answer_relevancy: "Answer Relevancy",
  context_precision: "Context Precision",
  context_recall: "Context Recall",
};

function ScoreBar({ name, value }: { name: string; value: number }) {
  const pct = Math.max(0, Math.min(1, value)) * 100;
  const label = METRIC_LABELS[name] ?? name;
  const tone =
    value >= 0.8
      ? "bg-emerald-500"
      : value >= 0.5
      ? "bg-violet-500"
      : "bg-amber-500";

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <span className="text-zinc-300">{label}</span>
        <span className="font-mono text-zinc-200">{value.toFixed(3)}</span>
      </div>
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-ink-700">
        <div
          className={`h-full ${tone}`}
          style={
            {
              width: `${pct}%`,
              ["--target-width" as unknown as string]: `${pct}%`,
              animation: "progress 0.8s ease-out forwards",
            } as React.CSSProperties
          }
        />
      </div>
    </div>
  );
}

export function EvalPanel() {
  const [open, setOpen] = useState(false);
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [contextText, setContextText] = useState("");
  const [groundTruth, setGroundTruth] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<EvaluateApiResponse | null>(null);

  const run = async () => {
    setError(null);
    setResult(null);
    if (!question.trim() || !answer.trim() || !contextText.trim()) {
      setError("question, answer, and context are required");
      return;
    }
    const contexts = contextText
      .split(/\n\s*---+\s*\n/g)
      .map((s) => s.trim())
      .filter(Boolean);

    setRunning(true);
    try {
      const res = await postEvaluate({
        questions: [question.trim()],
        answers: [answer.trim()],
        contexts: [contexts.length ? contexts : [contextText.trim()]],
        ground_truths: groundTruth.trim() ? [groundTruth.trim()] : [],
      });
      setResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "evaluation failed");
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="card overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between px-4 py-3 text-left"
      >
        <div className="flex items-center gap-2">
          <FlaskConical size={16} className="text-violet-300" />
          <span className="text-sm font-medium text-zinc-100">
            RAGAS Evaluation
          </span>
          <span className="rounded-full bg-violet-500/15 px-2 py-0.5 text-[10px] uppercase tracking-wide text-violet-300">
            optional
          </span>
        </div>
        {open ? (
          <ChevronUp size={16} className="text-zinc-400" />
        ) : (
          <ChevronDown size={16} className="text-zinc-400" />
        )}
      </button>

      {open && (
        <div className="border-t border-zinc-800/80 p-4 space-y-4">
          <div className="grid gap-3 md:grid-cols-2">
            <div className="space-y-1">
              <label className="text-xs text-zinc-400">Question</label>
              <textarea
                rows={2}
                className="input"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="What is the warranty period?"
              />
            </div>
            <div className="space-y-1">
              <label className="text-xs text-zinc-400">Generated answer</label>
              <textarea
                rows={2}
                className="input"
                value={answer}
                onChange={(e) => setAnswer(e.target.value)}
                placeholder="The warranty covers …"
              />
            </div>
          </div>

          <div className="space-y-1">
            <label className="text-xs text-zinc-400">
              Retrieved contexts <span className="text-zinc-500">(separate multiple chunks with a line containing only ---)</span>
            </label>
            <textarea
              rows={5}
              className="input font-mono text-xs"
              value={contextText}
              onChange={(e) => setContextText(e.target.value)}
              placeholder={"chunk one\n---\nchunk two"}
            />
          </div>

          <div className="space-y-1">
            <label className="text-xs text-zinc-400">
              Ground truth <span className="text-zinc-500">(optional, enables context_recall)</span>
            </label>
            <textarea
              rows={2}
              className="input"
              value={groundTruth}
              onChange={(e) => setGroundTruth(e.target.value)}
              placeholder="The reference answer …"
            />
          </div>

          <div className="flex items-center justify-between gap-3">
            <button
              type="button"
              onClick={run}
              disabled={running}
              className="btn-primary"
            >
              {running ? (
                <Loader2 size={14} className="animate-spin" />
              ) : (
                <FlaskConical size={14} />
              )}
              Run evaluation
            </button>
            {error && (
              <span className="text-xs text-red-300">{error}</span>
            )}
          </div>

          {result && (
            <div className="space-y-3 rounded-lg border border-zinc-800/80 bg-ink-800/40 p-4">
              <div className="flex items-center justify-between text-xs text-zinc-500">
                <span>{result.sample_count} sample(s)</span>
                <span className="font-mono">
                  metrics: {result.metrics_used.join(", ")}
                </span>
              </div>
              <div className="space-y-3">
                {Object.entries(result.scores).map(([name, val]) => (
                  <ScoreBar key={name} name={name} value={val} />
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
