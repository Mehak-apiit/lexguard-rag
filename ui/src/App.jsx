import { useEffect, useState } from "react";
import {
  ShieldCheck,
  Search,
  FileText,
  Clock,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  BarChart3,
  Sparkles,
  Loader2,
} from "lucide-react";

const API_BASE = "http://127.0.0.1:8000";

const MODES = [
  { id: "baseline", label: "Baseline", desc: "Dense Vector Only" },
  { id: "hybrid", label: "Hybrid", desc: "Dense + BM25 + RRF" },
  { id: "hybrid_rerank", label: "Hybrid + Rerank", desc: "RRF + Cross-Encoder" },
];

const SAMPLE_QUESTIONS = [
  "What penalty is specified under the DPDP Act 2023 for breach of security safeguards?",
  "Can a company process a child's personal data without parental consent?",
  "What are the periodic updation of KYC timelines for high, medium, and low risk customers?",
  "What is the US HIPAA penalty for unauthorized disclosure of health information?",
];

export default function App() {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState("hybrid_rerank");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [response, setResponse] = useState(null);
  const [docs, setDocs] = useState([]);
  const [evalData, setEvalData] = useState([]);
  const [expandedCite, setExpandedCite] = useState(null);

  useEffect(() => {
    fetch(`${API_BASE}/documents`)
      .then((r) => r.json())
      .then((d) => setDocs(d.documents || []))
      .catch(() => {});

    fetch(`${API_BASE}/eval/latest`)
      .then((r) => r.json())
      .then((d) => setEvalData(d.results || []))
      .catch(() => {});
  }, []);

  async function handleAsk(e, customQuestion = null) {
    if (e) e.preventDefault();
    const q = (customQuestion ?? question).trim();
    if (q.length < 3) {
      setError("Please enter at least 3 characters.");
      return;
    }
    if (customQuestion) setQuestion(customQuestion);

    setLoading(true);
    setError("");
    setExpandedCite(null);

    try {
      const res = await fetch(`${API_BASE}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, mode, top_k: 5 }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      setResponse(data);
    } catch (err) {
      setError(err.message || "Failed to reach FastAPI server.");
    } finally {
      setLoading(false);
    }
  }

  const badgeStyle = (level, abstained) => {
    if (abstained) return "bg-amber-500/15 text-amber-300 border-amber-500/30";
    if (level === "high") return "bg-emerald-500/15 text-emerald-300 border-emerald-500/30";
    if (level === "medium") return "bg-sky-500/15 text-sky-300 border-sky-500/30";
    return "bg-rose-500/15 text-rose-300 border-rose-500/30";
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col md:flex-row">
      {/* Sidebar */}
      <aside className="w-full md:w-72 shrink-0 border-b md:border-b-0 md:border-r border-slate-800 bg-slate-900/60 p-5 flex flex-col gap-6">
        <div className="flex items-center gap-2.5">
          <div className="p-2 rounded-xl bg-indigo-500/15 border border-indigo-500/30 text-indigo-400">
            <ShieldCheck className="w-5 h-5" />
          </div>
          <div>
            <h1 className="font-semibold text-base tracking-tight">LexGuard RAG</h1>
            <p className="text-xs text-slate-400">Compliance Audit Engine</p>
          </div>
        </div>

        {/* Mode Selector */}
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400 mb-2.5">
            Retrieval Mode
          </p>
          <div className="flex flex-col gap-2">
            {MODES.map((m) => {
              const active = mode === m.id;
              return (
                <button
                  key={m.id}
                  onClick={() => setMode(m.id)}
                  className={`text-left px-3 py-2.5 rounded-xl border transition ${
                    active
                      ? "bg-indigo-600/20 border-indigo-500/60 text-indigo-200"
                      : "bg-slate-900 border-slate-800 text-slate-300 hover:border-slate-700"
                  }`}
                >
                  <div className="text-sm font-medium">{m.label}</div>
                  <div className="text-[11px] text-slate-400">{m.desc}</div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Indexed Documents */}
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400 mb-2.5">
            Indexed Corpus ({docs.length})
          </p>
          <div className="flex flex-col gap-1.5 max-h-40 overflow-y-auto pr-1">
            {docs.length === 0 ? (
              <p className="text-xs text-slate-500">Start FastAPI to load docs.</p>
            ) : (
              docs.map((d) => (
                <div
                  key={d.filename}
                  className="flex items-center gap-2 text-xs text-slate-300 bg-slate-900/80 border border-slate-800 rounded-lg px-2.5 py-2"
                >
                  <FileText className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
                  <span className="truncate">{d.filename}</span>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Latest Eval Snapshot */}
        {evalData.length > 0 && (
          <div className="mt-auto pt-4 border-t border-slate-800">
            <div className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-wider text-slate-400 mb-2.5">
              <BarChart3 className="w-3.5 h-3.5" />
              Eval Snapshot
            </div>
            <div className="flex flex-col gap-1.5">
              {evalData.map((r) => (
                <div
                  key={r.mode}
                  className="flex items-center justify-between text-[11px] bg-slate-900 border border-slate-800 rounded-lg px-2.5 py-1.5"
                >
                  <span className="font-medium text-slate-300">{r.mode}</span>
                  <span className="text-emerald-400">
                    Hit {Math.round(r.keyword_hit_rate * 100)}% · Abs{" "}
                    {Math.round(r.abstention_accuracy * 100)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </aside>

      {/* Main Content */}
      <main className="flex-1 p-6 overflow-y-auto">
        <div className="max-w-5xl mx-auto flex flex-col gap-6">
          {/* Header + Search */}
          <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-5">
            <form onSubmit={handleAsk} className="flex gap-3">
              <div className="relative flex-1">
                <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="Ask about DPDP Act 2023, RBI KYC Master Directions, penalties, or clauses..."
                  className="w-full bg-slate-950 border border-slate-700 rounded-xl pl-10 pr-4 py-3 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-indigo-500"
                />
              </div>
              <button
                type="submit"
                disabled={loading}
                className="px-5 py-3 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-sm font-medium flex items-center gap-2 transition cursor-pointer"
              >
                {loading ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Auditing...
                  </>
                ) : (
                  <>
                    <Sparkles className="w-4 h-4" />
                    Ask Engine
                  </>
                )}
              </button>
            </form>

            {/* Quick Sample Queries */}
            <div className="flex flex-wrap gap-2 mt-3.5">
              {SAMPLE_QUESTIONS.map((sq) => (
                <button
                  key={sq}
                  onClick={() => handleAsk(null, sq)}
                  className="text-xs px-3 py-1.5 rounded-full bg-slate-800/80 hover:bg-slate-700 text-slate-300 border border-slate-700 transition cursor-pointer"
                >
                  {sq.length > 52 ? sq.slice(0, 52) + "..." : sq}
                </button>
              ))}
            </div>
          </div>

          {error && (
            <div className="bg-rose-500/10 border border-rose-500/30 text-rose-300 rounded-xl px-4 py-3 text-sm flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {/* Split Result View */}
          {response && (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
              {/* Left 2 cols: Answer + Telemetry */}
              <div className="lg:col-span-2 flex flex-col gap-4">
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6">
                  <div className="flex items-center justify-between mb-4">
                    <span
                      className={`inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1 rounded-full border ${badgeStyle(
                        response.confidence_level,
                        response.abstained
                      )}`}
                    >
                      {response.abstained ? (
                        <>
                          <AlertTriangle className="w-3.5 h-3.5" />
                          ABSTAINED
                        </>
                      ) : (
                        <>
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          {response.confidence_level.toUpperCase()} CONFIDENCE
                        </>
                      )}
                    </span>

                    <span className="text-xs text-slate-400">
                      Evidence score: {Number(response.evidence_score).toFixed(3)}
                    </span>
                  </div>

                  <p className="text-sm leading-relaxed text-slate-200 whitespace-pre-wrap">
                    {response.answer.replace(/\*\*/g, "")}
                  </p>

                  {response.rewritten_query && (
                    <div className="mt-4 pt-3 border-t border-slate-800 text-xs text-slate-400">
                      <span className="text-indigo-400 font-medium">
                        Rewritten query:
                      </span>{" "}
                      {response.rewritten_query}
                    </div>
                  )}
                </div>

                {/* Latency Trace */}
                <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-4">
                  <div className="flex items-center gap-1.5 text-xs font-medium text-slate-400 mb-3">
                    <Clock className="w-3.5 h-3.5" />
                    Stage Latency Breakdown (ms)
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-6 gap-2">
                    {Object.entries(response.latency_ms || {}).map(([k, v]) => (
                      <div
                        key={k}
                        className="bg-slate-950 border border-slate-800 rounded-xl px-3 py-2"
                      >
                        <div className="text-[11px] text-slate-500">
                          {k.replace("_ms", "").toUpperCase()}
                        </div>
                        <div className="text-sm font-semibold text-slate-200">
                          {Number(v).toFixed(0)} ms
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Right col: Citation Evidence Cards */}
              <div className="flex flex-col gap-3">
                <h2 className="text-xs font-medium uppercase tracking-wider text-slate-400 px-1">
                  Verified Citations ({response.citations?.length || 0})
                </h2>

                {!response.citations || response.citations.length === 0 ? (
                  <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 text-xs text-slate-500">
                    No inline citations attached to this response.
                  </div>
                ) : (
                  response.citations.map((c, idx) => {
                    const isOpen = expandedCite === idx;
                    return (
                      <div
                        key={`${c.chunk_id}-${idx}`}
                        className="bg-slate-900 border border-slate-800 rounded-2xl p-4"
                      >
                        <button
                          onClick={() => setExpandedCite(isOpen ? null : idx)}
                          className="w-full text-left flex items-start justify-between gap-2 cursor-pointer"
                        >
                          <div>
                            <div className="text-xs font-semibold text-indigo-400">
                              [{c.chunk_id}]
                            </div>
                            <div className="text-sm font-medium text-slate-200 mt-0.5">
                              {c.doc_title}
                            </div>
                            <div className="text-[11px] text-slate-400 mt-0.5">
                              {c.section_ref} · Page {c.page_number ?? "N/A"} · Score{" "}
                              {c.relevance_score}
                            </div>
                          </div>
                          {isOpen ? (
                            <ChevronUp className="w-4 h-4 text-slate-400 shrink-0" />
                          ) : (
                            <ChevronDown className="w-4 h-4 text-slate-400 shrink-0" />
                          )}
                        </button>
                        {isOpen && (
                          <p className="mt-3 pt-3 border-t border-slate-800 text-xs text-slate-300 leading-relaxed">
                            “{c.quote_snippet}”
                          </p>
                        )}
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
