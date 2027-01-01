import * as React from 'react'
import {
  AlertTriangle,
  Clock,
  Crosshair,
  Loader2,
  Send,
  ShieldAlert,
  ShieldCheck,
  ShieldOff,
  SlidersHorizontal,
} from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { cn, formatMetric, formatPercent } from '@/lib/utils'
import type { QAResponse } from '@/types/api'

interface TrustInspectorProps {
  docId: string | null
  docFilename: string | null
  docReady: boolean
  pageNumber: number
  asking: boolean
  qaError: string | null
  activeQa: QAResponse | null
  history: QAResponse[]
  tauLow: number
  tauHigh: number
  onThresholdsChange: (tauLow: number, tauHigh: number) => void
  onAsk: (question: string) => void
  onSelectHistory: (item: QAResponse) => void
}

const SAMPLE_PROMPTS: Record<string, string[]> = {
  'sample-83823750': [
    'What is the Sender Voice Number?',
    'Who is this sent To?',
    'What is the Steel tips?',
  ],
  'sample-82250337_0338': [
    'What is the Brand?',
    'What is the Steel tips?',
    'What is the Pressure Drop?',
  ],
  'sample-87137840': [
    'What is the DATE?',
    'What is the Paper?',
  ],
  'sample-82253058_3059': [
    'What is the DATE?',
    'What is the Name of Account?',
  ],
}

const DEFAULT_PROMPTS = [
  'What is the Date?',
  'What is the Total Amount?',
  'What is the Reference Number?',
]

function SignalBar({
  label,
  value,
  signed = false,
}: {
  label: string
  value: number
  signed?: boolean
}) {
  const normalized = signed ? Math.max(0, Math.min(1, (value + 1) / 2)) : Math.max(0, Math.min(1, value))
  const tone =
    signed && value < 0
      ? 'bg-rose-500'
      : normalized >= 0.65
        ? 'bg-emerald-500'
        : normalized >= 0.35
          ? 'bg-amber-500'
          : 'bg-rose-500'
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-slate-600">{label}</span>
        <span className="font-mono font-medium text-slate-800">{formatMetric(value, 3)}</span>
      </div>
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
        <div
          className={cn('h-full rounded-full transition-all duration-300', tone)}
          style={{ width: `${Math.round(normalized * 100)}%` }}
        />
      </div>
    </div>
  )
}

export function TrustInspector({
  docId,
  docFilename,
  docReady,
  pageNumber,
  asking,
  qaError,
  activeQa,
  history,
  tauLow,
  tauHigh,
  onThresholdsChange,
  onAsk,
  onSelectHistory,
}: TrustInspectorProps) {
  const [question, setQuestion] = React.useState('')
  const [showPolicyControls, setShowPolicyControls] = React.useState(false)

  const prompts = (docId && SAMPLE_PROMPTS[docId]) || DEFAULT_PROMPTS

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (!question.trim() || !docReady || asking) return
    onAsk(question.trim())
  }

  return (
    <aside className="flex h-full flex-col border-l border-slate-200 bg-white">
      {/* Query Bar */}
      <div className="border-b border-slate-100 p-4">
        <div className="mb-2 flex items-center justify-between">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Evidence-Grounded QA
            </p>
            <p className="truncate text-[11px] text-slate-500" title={docFilename ?? undefined}>
              {docFilename ? `${docFilename} · Page ${pageNumber}` : 'No document selected'}
            </p>
          </div>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="h-7 px-2 text-[11px]"
            onClick={() => setShowPolicyControls((p) => !p)}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Thresholds
          </Button>
        </div>

        {showPolicyControls && (
          <div className="mb-3 rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-[11px] space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-medium text-slate-700">Abstain &lt; τ_low</span>
              <span className="font-mono font-semibold">{tauLow.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.1}
              max={0.6}
              step={0.05}
              value={tauLow}
              onChange={(e) => {
                const v = Number(e.target.value)
                onThresholdsChange(v, Math.max(v + 0.05, tauHigh))
              }}
              className="w-full accent-slate-900"
            />
            <div className="flex items-center justify-between">
              <span className="font-medium text-slate-700">Answer ≥ τ_high</span>
              <span className="font-mono font-semibold">{tauHigh.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.4}
              max={0.9}
              step={0.05}
              value={tauHigh}
              onChange={(e) => {
                const v = Number(e.target.value)
                onThresholdsChange(Math.min(tauLow, v - 0.05), v)
              }}
              className="w-full accent-slate-900"
            />
          </div>
        )}

        <form onSubmit={handleSubmit} className="flex gap-2">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder={docReady ? 'Ask a question grounded in this page...' : 'Waiting for OCR...'}
            disabled={!docReady || asking}
            className="h-9 flex-1 rounded-lg border border-slate-200 bg-white px-3 text-xs text-slate-900 placeholder:text-slate-400 focus:border-slate-900 focus:outline-none disabled:bg-slate-50"
          />
          <Button type="submit" size="sm" className="h-9 px-3" disabled={!docReady || asking || !question.trim()}>
            {asking ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
            Ask
          </Button>
        </form>

        <div className="mt-2.5 flex flex-wrap gap-1.5">
          {prompts.map((p) => (
            <button
              key={p}
              type="button"
              disabled={!docReady || asking}
              onClick={() => {
                setQuestion(p)
                onAsk(p)
              }}
              className="rounded-md border border-slate-200 bg-slate-50 px-2 py-1 text-[11px] text-slate-700 transition-colors hover:border-slate-300 hover:bg-slate-100 disabled:opacity-50"
            >
              {p}
            </button>
          ))}
        </div>

        {qaError && (
          <div className="mt-2.5 flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 p-2 text-xs text-rose-700">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>{qaError}</span>
          </div>
        )}
      </div>

      {/* Results & Diagnostics Scroll Area */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {!activeQa ? (
          <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center">
            <Crosshair className="mx-auto mb-2 h-6 w-6 text-slate-400" />
            <p className="text-xs font-medium text-slate-700">
              Ask a question or pick a prompt chip above
            </p>
            <p className="mt-1 text-[11px] text-slate-500">
              TrustDoc runs LayoutLM-DocQA, spatial key-value matching, DeBERTa NLI verification,
              and calibrated reliability gating.
            </p>
          </div>
        ) : (
          <>
            {/* Trust Decision Banner */}
            <div
              className={cn(
                'rounded-xl border p-3.5',
                activeQa.decision === 'ANSWER'
                  ? 'border-emerald-200 bg-emerald-50/70'
                  : activeQa.decision === 'REVIEW'
                    ? 'border-amber-200 bg-amber-50/70'
                    : 'border-rose-200 bg-rose-50/70',
              )}
            >
              <div className="flex items-center justify-between gap-2">
                <Badge
                  variant={
                    activeQa.decision === 'ANSWER'
                      ? 'answer'
                      : activeQa.decision === 'REVIEW'
                        ? 'review'
                        : 'abstain'
                  }
                >
                  {activeQa.decision === 'ANSWER' ? (
                    <ShieldCheck className="h-3.5 w-3.5" />
                  ) : activeQa.decision === 'REVIEW' ? (
                    <ShieldAlert className="h-3.5 w-3.5" />
                  ) : (
                    <ShieldOff className="h-3.5 w-3.5" />
                  )}
                  {activeQa.decision}
                </Badge>

                <span className="font-mono text-xs font-semibold text-slate-700">
                  Reliability {formatPercent(activeQa.reliability_score, 1)}
                </span>
              </div>

              <div className="mt-2.5">
                {activeQa.decision === 'ABSTAIN' ? (
                  <p className="text-sm font-semibold text-rose-900">
                    Abstained — insufficient grounded evidence
                  </p>
                ) : (
                  <p className="text-base font-semibold tracking-tight text-slate-950">
                    {activeQa.predicted_answer}
                  </p>
                )}
                <p className="mt-1 text-[11px] text-slate-600">
                  Query: &ldquo;{activeQa.question}&rdquo;
                </p>
              </div>

              {/* Calibrated vs Raw Comparison */}
              <div className="mt-3 grid grid-cols-2 gap-2 rounded-lg bg-white/80 p-2.5 ring-1 ring-slate-200/70">
                <div>
                  <p className="text-[10px] font-medium uppercase text-slate-500">Raw QA Softmax</p>
                  <p className="font-mono text-sm font-semibold text-slate-800">
                    {formatPercent(activeQa.raw_confidence, 1)}
                  </p>
                </div>
                <div>
                  <p className="text-[10px] font-medium uppercase text-slate-500">
                    Calibrated Score
                  </p>
                  <p className="font-mono text-sm font-semibold text-slate-950">
                    {formatPercent(activeQa.reliability_score, 1)}
                  </p>
                </div>
              </div>

              {activeQa.reasons.length > 0 && (
                <div className="mt-2.5 flex flex-wrap gap-1">
                  {activeQa.reasons.map((reason) => (
                    <Badge key={reason} variant="outline" className="bg-white font-mono text-[10px]">
                      {reason}
                    </Badge>
                  ))}
                </div>
              )}
            </div>

            {/* Traceable Evidence */}
            <Card>
              <CardHeader className="py-2.5">
                <CardTitle className="text-xs uppercase tracking-wider text-slate-500">
                  Traceable Evidence &amp; Spatial Grounding
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-2.5 p-3 text-xs">
                <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                  <div className="rounded-lg bg-slate-50 p-2">
                    <span className="block text-[10px] text-indigo-700">Anchor Box</span>
                    {activeQa.anchor_box
                      ? `[${activeQa.anchor_box.x1}, ${activeQa.anchor_box.y1}, ${activeQa.anchor_box.x2}, ${activeQa.anchor_box.y2}]`
                      : 'None matched'}
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2">
                    <span className="block text-[10px] text-emerald-700">Answer Box</span>
                    {activeQa.answer_box
                      ? `[${activeQa.answer_box.x1}, ${activeQa.answer_box.y1}, ${activeQa.answer_box.x2}, ${activeQa.answer_box.y2}]`
                      : 'None matched'}
                  </div>
                </div>

                {activeQa.evidence_premise && (
                  <div className="rounded-lg border border-slate-100 bg-slate-50 p-2.5">
                    <p className="mb-1 text-[10px] font-semibold uppercase text-slate-500">
                      NLI Verification Premise
                    </p>
                    <p className="font-mono text-[11px] leading-relaxed text-slate-700">
                      {activeQa.evidence_premise}
                    </p>
                  </div>
                )}

                <div className="flex flex-wrap items-center gap-2 pt-1 font-mono text-[10px] text-slate-500">
                  <Clock className="h-3 w-3" />
                  <span>QA {activeQa.stage_latencies_ms.qa_inference_ms?.toFixed(0) ?? '0'} ms</span>
                  <span>·</span>
                  <span>
                    NLI {activeQa.stage_latencies_ms.verification_and_nli_ms?.toFixed(0) ?? '0'} ms
                  </span>
                  <span>·</span>
                  <span>Total {activeQa.stage_latencies_ms.total_ms?.toFixed(0) ?? '0'} ms</span>
                </div>
              </CardContent>
            </Card>

            {/* 14 Verification Signals Breakdown */}
            <Card>
              <CardHeader className="py-2.5">
                <CardTitle className="text-xs uppercase tracking-wider text-slate-500">
                  Multi-Signal Verification Vector (14 Features)
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-3 p-3">
                <div className="space-y-2">
                  <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                    Evidence &amp; Spatial Grounding
                  </p>
                  <SignalBar
                    label="Question Token Coverage"
                    value={activeQa.signals.question_token_coverage}
                  />
                  <SignalBar
                    label="Question Char Similarity"
                    value={activeQa.signals.question_char_similarity}
                  />
                  <SignalBar
                    label="Answer Region Match"
                    value={activeQa.signals.answer_region_match}
                  />
                  <SignalBar
                    label="Spatial Key-Value Proximity"
                    value={activeQa.signals.qa_spatial_proximity}
                  />
                </div>

                <div className="space-y-2 border-t border-slate-100 pt-2.5">
                  <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                    NLI &amp; Document Quality
                  </p>
                  <SignalBar label="NLI Entailment" value={activeQa.signals.nli_entailment} />
                  <SignalBar
                    label="NLI Support Margin"
                    value={activeQa.signals.nli_support_margin}
                    signed
                  />
                  <SignalBar
                    label="Mean Page OCR Confidence"
                    value={activeQa.signals.mean_ocr_confidence}
                  />
                  <SignalBar
                    label="Normalized Image Sharpness"
                    value={activeQa.signals.normalized_sharpness}
                  />
                </div>
              </CardContent>
            </Card>
          </>
        )}

        {/* Query Audit History */}
        {history.length > 0 && (
          <Card>
            <CardHeader className="py-2.5">
              <CardTitle className="text-xs uppercase tracking-wider text-slate-500">
                Document Query History ({history.length})
              </CardTitle>
            </CardHeader>
            <CardContent className="divide-y divide-slate-100 p-0">
              {history.map((item) => (
                <button
                  key={item.query_id}
                  type="button"
                  onClick={() => onSelectHistory(item)}
                  className={cn(
                    'flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-xs transition-colors hover:bg-slate-50',
                    activeQa?.query_id === item.query_id && 'bg-slate-50 font-medium',
                  )}
                >
                  <div className="min-w-0">
                    <p className="truncate text-slate-800">{item.question}</p>
                    <p className="truncate font-mono text-[10px] text-slate-500">
                      {item.decision === 'ABSTAIN' ? 'ABSTAINED' : item.predicted_answer} · Rel{' '}
                      {formatPercent(item.reliability_score, 1)}
                    </p>
                  </div>
                  <Badge
                    variant={
                      item.decision === 'ANSWER'
                        ? 'answer'
                        : item.decision === 'REVIEW'
                          ? 'review'
                          : 'abstain'
                    }
                    className="shrink-0 text-[10px]"
                  >
                    {item.decision}
                  </Badge>
                </button>
              ))}
            </CardContent>
          </Card>
        )}
      </div>
    </aside>
  )
}
