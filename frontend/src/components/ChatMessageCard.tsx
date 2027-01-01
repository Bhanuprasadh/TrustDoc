import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Crosshair,
  ShieldAlert,
  ShieldCheck,
  ShieldOff,
} from 'lucide-react'
import * as React from 'react'

import { Badge } from '@/components/ui/badge'
import { cn, formatMetric, formatPercent } from '@/lib/utils'
import type { QAResponse } from '@/types/api'

interface ChatMessageCardProps {
  item: QAResponse
  isSelected: boolean
  onInspectEvidence: (item: QAResponse) => void
}

export function ChatMessageCard({
  item,
  isSelected,
  onInspectEvidence,
}: ChatMessageCardProps) {
  const [showSignals, setShowSignals] = React.useState(false)

  const badgeVariant =
    item.decision === 'ANSWER'
      ? 'answer'
      : item.decision === 'REVIEW'
        ? 'review'
        : 'abstain'

  return (
    <div className="space-y-3">
      {/* User Prompt */}
      <div className="flex justify-end">
        <div className="max-w-[82%] rounded-2xl border border-neutral-200 bg-neutral-100 px-4 py-2.5 text-sm text-neutral-900">
          {item.question}
        </div>
      </div>

      {/* Assistant Response */}
      <div className="flex justify-start">
        <div
          className={cn(
            'w-full rounded-2xl border bg-white p-4 transition-colors',
            isSelected ? 'border-emerald-300 bg-emerald-50/20' : 'border-neutral-200',
          )}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Badge variant={badgeVariant}>
                {item.decision === 'ANSWER' ? (
                  <ShieldCheck className="h-3.5 w-3.5" />
                ) : item.decision === 'REVIEW' ? (
                  <ShieldAlert className="h-3.5 w-3.5" />
                ) : (
                  <ShieldOff className="h-3.5 w-3.5" />
                )}
                {item.decision === 'ANSWER'
                  ? 'Verified Answer'
                  : item.decision === 'REVIEW'
                    ? 'Needs Human Verification'
                    : 'Abstained'}
              </Badge>

              <span className="font-mono text-xs text-neutral-600">
                Page {item.page_number}
              </span>
            </div>

            <button
              type="button"
              onClick={() => onInspectEvidence(item)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-200 bg-emerald-50/70 px-2.5 py-1 text-xs font-medium text-emerald-900 transition-colors hover:bg-emerald-100/80"
            >
              <Crosshair className="h-3.5 w-3.5" />
              Inspect Evidence
            </button>
          </div>

          <div className="mt-3 text-sm leading-relaxed text-neutral-900">
            {item.decision === 'ABSTAIN' ? (
              <p className="text-neutral-700">
                I cannot reliably answer this question from the document. Available page evidence
                does not sufficiently support a grounded response (calibrated reliability{' '}
                <span className="font-mono font-medium">
                  {formatPercent(item.reliability_score, 1)}
                </span>{' '}
                &lt; threshold{' '}
                <span className="font-mono">{item.tau_low.toFixed(2)}</span>).
              </p>
            ) : (
              <div>
                <p className="text-[15px] font-medium text-neutral-950">
                  {item.predicted_answer}
                </p>
                {item.decision === 'REVIEW' && (
                  <p className="mt-1 inline-flex items-center gap-1 text-xs text-amber-800">
                    <AlertTriangle className="h-3.5 w-3.5" />
                    Moderate uncertainty — verify highlighted source region before relying on this
                    value.
                  </p>
                )}
              </div>
            )}
          </div>

          {item.evidence_premise && (
            <div className="mt-3 rounded-lg border border-neutral-100 bg-neutral-50 px-3 py-2 text-xs text-neutral-600">
              <span className="font-medium text-neutral-700">Evidence snippet: </span>
              <span className="font-mono text-[11px]">{item.evidence_premise}</span>
            </div>
          )}

          {/* Honest Trust & Calibration Metadata Strip */}
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-neutral-100 pt-2.5 text-xs text-neutral-600">
            <div className="flex flex-wrap items-center gap-3 font-mono text-[11px]">
              <span title="Calibrated multi-signal probability that extracted answer is answerable & valid">
                Calibrated Reliability:{' '}
                <strong className="text-neutral-900">
                  {formatPercent(item.reliability_score, 1)}
                </strong>
              </span>
              <span className="text-neutral-300">|</span>
              <span title="Uncalibrated extractive QA softmax score (not reliability)">
                Raw QA Softmax: {formatPercent(item.raw_confidence, 1)}
              </span>
              {item.reasons.length === 0 ? (
                <>
                  <span className="text-neutral-300">|</span>
                  <span className="inline-flex items-center gap-1 font-sans text-emerald-700">
                    <CheckCircle2 className="h-3 w-3" />
                    Evidence aligned
                  </span>
                </>
              ) : (
                <>
                  <span className="text-neutral-300">|</span>
                  <span className="font-sans text-neutral-500">
                    Flags: {item.reasons.join(', ')}
                  </span>
                </>
              )}
            </div>

            <button
              type="button"
              onClick={() => setShowSignals((p) => !p)}
              className="inline-flex items-center gap-1 text-[11px] font-medium text-neutral-500 hover:text-neutral-900"
            >
              {showSignals ? (
                <>
                  Hide signals <ChevronUp className="h-3.5 w-3.5" />
                </>
              ) : (
                <>
                  Verification details <ChevronDown className="h-3.5 w-3.5" />
                </>
              )}
            </button>
          </div>

          {showSignals && (
            <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1.5 rounded-lg border border-neutral-100 bg-neutral-50/70 p-3 font-mono text-[11px] text-neutral-700 sm:grid-cols-3">
              <div>Q Coverage: {formatMetric(item.signals.question_token_coverage, 2)}</div>
              <div>Q Char Sim: {formatMetric(item.signals.question_char_similarity, 2)}</div>
              <div>Ans Match: {formatMetric(item.signals.answer_region_match, 2)}</div>
              <div>Spatial Prox: {formatMetric(item.signals.qa_spatial_proximity, 2)}</div>
              <div>NLI Entail: {formatMetric(item.signals.nli_entailment, 2)}</div>
              <div>NLI Margin: {formatMetric(item.signals.nli_support_margin, 2)}</div>
              <div>OCR Conf: {formatMetric(item.signals.mean_ocr_confidence, 2)}</div>
              <div>Sharpness: {formatMetric(item.signals.normalized_sharpness, 2)}</div>
              <div>Latency: {item.stage_latencies_ms.total_ms?.toFixed(0) ?? '0'} ms</div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
