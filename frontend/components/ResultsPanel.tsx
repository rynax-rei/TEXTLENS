"use client";

import { AIDetectResponse, SimilarityResponse } from "@/lib/api";

interface ResultsPanelProps { aiResult?: AIDetectResponse | null; similarityResult?: SimilarityResponse | null; }

function ScoreBar({ label, value, color }: { label: string; value: number; color: string }) {
  return <div className="flex flex-col gap-2"><div className="flex justify-between text-sm"><span className="font-semibold text-slate-700">{label}</span><span className="font-mono text-slate-600">{value.toFixed(1)}%</span></div><div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100"><div className={`h-full rounded-full ${color}`} style={{ width: `${Math.min(100, Math.max(0, value))}%` }} /></div></div>;
}

function ClassifierSentence({ sentence, score, index }: { sentence: string; score: number; index: number }) {
  const tier = score >= 70 ? "Higher AI-class signal" : score >= 40 ? "Mixed model signal" : "Lower AI-class signal";
  const tone = score >= 70 ? "border-rose-300 bg-rose-50/60" : score >= 40 ? "border-amber-300 bg-amber-50/60" : "border-emerald-200 bg-emerald-50/40";
  return <div key={index} className={`rounded-lg border-l-2 p-3 ${tone}`}><p className="text-sm leading-6 text-slate-700">{sentence}</p><span className="mt-1 inline-block text-xs text-slate-500">{tier} · model score {score.toFixed(1)}%</span></div>;
}

function SignalSentence({ sentence, score, index }: { sentence: string; score: number | null | undefined; index: number }) {
  const signal = score == null ? "Unscored" : score < 40 ? "Lower perplexity signal" : score > 120 ? "Higher perplexity signal" : "Mid-range signal";
  const tone = score == null ? "border-slate-200 bg-slate-50" : score < 40 ? "border-amber-300 bg-amber-50/60" : score > 120 ? "border-emerald-200 bg-emerald-50/40" : "border-slate-200 bg-white";
  return <div key={index} className={`rounded-lg border-l-2 p-3 ${tone}`}><p className="text-sm leading-6 text-slate-700">{sentence}</p><span className="mt-1 inline-block text-xs text-slate-500">{signal}{score == null ? "" : ` · perplexity ${score}`}</span></div>;
}

export default function ResultsPanel({ aiResult, similarityResult }: ResultsPanelProps) {
  if (!aiResult && !similarityResult) return <p className="text-sm text-slate-400">Your report will appear here when analysis finishes.</p>;
  return <div className="flex flex-col gap-7">
    {aiResult && <div className="flex flex-col gap-4">
      <div className="flex items-start justify-between gap-4"><div><h3 className="text-lg font-bold text-slate-800">Document AI-writing signals</h3><p className="mt-1 max-w-xl text-sm leading-6 text-slate-500">Scores summarize the text submitted for analysis. They are experimental model outputs, not calibrated probabilities or proof of authorship.</p></div><span className="rounded-lg bg-emerald-50 px-3 py-2 text-xs font-bold text-emerald-800">{aiResult.ai_likelihood.toFixed(1)} / 100</span></div>
      <ScoreBar label="Combined writing-pattern score" value={aiResult.ai_likelihood} color="bg-emerald-700" />
      {aiResult.classifier_ai_score != null && <div className="rounded-xl border border-indigo-100 bg-indigo-50/50 p-4 flex flex-col gap-3"><div className="flex items-start justify-between gap-3"><div><h4 className="text-sm font-bold text-slate-800">Neural classifier AI score</h4><p className="mt-1 text-xs leading-5 text-slate-500">{aiResult.classifier_model || "Configured classifier"} · {aiResult.classifier_chunks ?? 1} text window(s)</p></div><span className="font-mono text-lg font-bold text-indigo-800">{aiResult.classifier_ai_score.toFixed(1)}%</span></div><ScoreBar label="Classifier output (not calibrated)" value={aiResult.classifier_ai_score} color="bg-indigo-600" />{aiResult.classifier_note && <p className="text-xs leading-5 text-slate-600">{aiResult.classifier_note}</p>}</div>}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">{[["Analyzed words", aiResult.word_count?.toLocaleString() ?? "—"],["Mean perplexity", String(aiResult.avg_perplexity)],["Burstiness", String(aiResult.burstiness)],["Calibration", "Not validated"]].map(([label,value])=><div key={label} className="rounded-xl border border-slate-100 bg-slate-50 p-3"><div className="text-xs text-slate-500">{label}</div><div className="mt-2 font-mono text-sm font-semibold text-slate-700">{value}</div></div>)}</div>
      {aiResult.warning && <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs leading-5 text-amber-900">{aiResult.warning}</div>}
      {aiResult.sentence_classifier_scores && aiResult.sentence_classifier_scores.length === aiResult.sentences.length && <details className="rounded-xl border border-slate-200 p-4"><summary className="cursor-pointer text-sm font-semibold text-slate-700">Sentence-by-sentence AI model signals ({aiResult.sentences.length})</summary><p className="mt-2 text-xs leading-5 text-slate-500">Each sentence is scored independently by the configured classifier. Short sentence scores can be noisy and are experimental indicators, not proof of authorship or calibrated probabilities.</p><div className="mt-4 flex flex-col gap-3">{aiResult.sentences.map((s,i)=><ClassifierSentence sentence={s} score={aiResult.sentence_classifier_scores![i]} index={i} key={i} />)}</div></details>}
      {aiResult.sentences?.length > 0 && <details className="rounded-xl border border-slate-200 p-4"><summary className="cursor-pointer text-sm font-semibold text-slate-700">Inspect sentence-level signals ({aiResult.sentences.length})</summary><p className="mt-2 text-xs leading-5 text-slate-500">Sentence scores are perplexity signals—not sentence-level AI probabilities. Color is a rough reading aid, not a verdict.</p><div className="mt-4 flex flex-col gap-3">{aiResult.sentences.map((s,i)=><SignalSentence sentence={s} score={aiResult.sentence_scores?.[i]} index={i} key={i} />)}</div></details>}
    </div>}
    {similarityResult && <div className="flex flex-col gap-4">
      <div><h3 className="text-lg font-bold text-slate-800">Text overlap</h3><p className="mt-1 text-sm leading-6 text-slate-500">Similarity between the two texts you provided. This is not a web-wide plagiarism search.</p></div>
      <ScoreBar label="Pairwise text similarity" value={similarityResult.similarity_score} color="bg-amber-500" />
      {similarityResult.overlaps?.length ? <div><h4 className="mb-2 text-sm font-semibold text-slate-700">Exact phrase matches ({similarityResult.overlaps.length})</h4><ul className="flex flex-col gap-2">{similarityResult.overlaps.slice(0,20).map((o,i)=><li key={`${o.start_a}-${o.start_b}-${i}`} className="rounded-lg border border-amber-100 bg-amber-50/60 p-3"><p className="text-sm leading-6 text-slate-700">“{o.text}”</p><p className="mt-1 text-xs text-slate-400">Word position in text A: {o.start_a} · text B: {o.start_b}</p></li>)}</ul></div>:<p className="rounded-lg bg-slate-50 p-4 text-sm text-slate-600">No exact phrase matches were found by this check. This does not rule out paraphrased similarity or unattributed ideas.</p>}
    </div>}
  </div>;
}
