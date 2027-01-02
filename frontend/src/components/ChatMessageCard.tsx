import {
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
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

const REASON_LABELS: Record<string, string> = {
  empty_model_output: 'No Answer Span Found',
  weak_question_grounding: 'Weak Question Word Match',
  weak_answer_region_match: 'Weak Answer Region Match',
  poor_spatial_proximity: 'Low Spatial Proximity Between Question and Answer',
  weak_nli_evidence_support: 'Insufficient Evidence Entailment Support',
  degraded_ocr_quality: 'Low Text Recognition Confidence',
  low_image_sharpness: 'Low Document Image Sharpness',
}

function renderInlineBold(text: string) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g)
  return parts.map((part, index) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return (
        <strong key={index} className="font-semibold text-neutral-950">
          {part.slice(2, -2)}
        </strong>
      )
    }
    return <React.Fragment key={index}>{part}</React.Fragment>
  })
}

function renderFormattedReply(text: string) {
  const blocks = text.split(/\n{2,}/)
  return (
    <div className="space-y-2">
      {blocks.map((block, bIdx) => {
        const lines = block
          .split('\n')
          .map((l) => l.trim())
          .filter(Boolean)
        const isBulletList = lines.length > 0 && lines.every((l) => l.startsWith('- '))
        if (isBulletList) {
          return (
            <ul key={bIdx} className="space-y-1 rounded-lg border border-neutral-100 bg-neutral-50/70 px-3 py-2 text-[13px]">
              {lines.map((line, lIdx) => {
                const body = line.slice(2)
                const colonIdx = body.indexOf(': ')
                if (colonIdx > 0 && colonIdx <= 32 && !body.includes('**')) {
                  const field = body.slice(0, colonIdx)
                  const value = body.slice(colonIdx + 2)
                  return (
                    <li key={lIdx} className="flex flex-wrap gap-1.5">
                      <span className="font-semibold text-neutral-800">{field}:</span>
                      <span className="text-neutral-700">{value}</span>
                    </li>
                  )
                }
                return (
                  <li key={lIdx} className="list-inside list-disc text-neutral-700">
                    {renderInlineBold(body)}
                  </li>
                )
              })}
            </ul>
          )
        }
        return (
          <div key={bIdx} className="space-y-1">
            {lines.map((line, lIdx) => (
              <p key={lIdx}>{renderInlineBold(line)}</p>
            ))}
          </div>
        )
      })}
    </div>
  )
}

export function ChatMessageCard({
  item,
  isSelected,
  onInspectEvidence,
}: ChatMessageCardProps) {
  const [showSignals, setShowSignals] = React.useState(false)
  const [copied, setCopied] = React.useState(false)

  const badgeVariant =
    item.decision === 'ANSWER'
      ? 'answer'
      : item.decision === 'REVIEW'
        ? 'review'
        : 'abstain'

  const replyText =
    item.conversational_reply && item.conversational_reply.trim().length > 0
      ? item.conversational_reply
      : item.decision === 'ABSTAIN'
        ? `I cannot reliably answer this question from the document. Available page evidence does not sufficiently support a grounded response (calibrated reliability: ${formatPercent(item.reliability_score, 1)}).`
        : `Based on the document, the answer is **${item.predicted_answer}**.`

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
                    : 'Abstained for Safety'}
              </Badge>

              <span className="font-mono text-xs text-neutral-600">
                Page {item.page_number}
              </span>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  void navigator.clipboard?.writeText(replyText)
                  setCopied(true)
                  window.setTimeout(() => setCopied(false), 1600)
                }}
                className="inline-flex items-center gap-1 rounded-lg border border-neutral-200 bg-white px-2.5 py-1 text-xs font-medium text-neutral-700 transition-colors hover:bg-neutral-50"
              >
                {copied ? <Check className="h-3.5 w-3.5 text-emerald-700" /> : <Copy className="h-3.5 w-3.5" />}
                {copied ? 'Copied' : 'Copy'}
              </button>

              <button
                type="button"
                onClick={() => onInspectEvidence(item)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-200 bg-emerald-50/70 px-2.5 py-1 text-xs font-medium text-emerald-900 transition-colors hover:bg-emerald-100/80"
              >
                <Crosshair className="h-3.5 w-3.5" />
                Inspect Highlighted Evidence
              </button>
            </div>
          </div>

          <div className="mt-3 text-sm leading-relaxed text-neutral-800">
            {renderFormattedReply(replyText)}
          </div>

          {item.evidence_premise && (
            <div className="mt-3 rounded-lg border border-neutral-100 bg-neutral-50 px-3 py-2 text-xs text-neutral-600">
              <span className="font-medium text-neutral-700">Supporting Source Context: </span>
              <span className="font-mono text-[11px]">{item.evidence_premise}</span>
            </div>
          )}

          {/* Complete-Word Trust & Calibration Footer */}
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-neutral-100 pt-2.5 text-xs text-neutral-600">
            <div className="flex flex-wrap items-center gap-3 font-mono text-[11px]">
              <span title="Calibrated multi-signal probability that the extracted answer is answerable and valid">
                Calibrated Reliability:{' '}
                <strong className="text-neutral-900">
                  {formatPercent(item.reliability_score, 1)}
                </strong>
              </span>
              <span className="text-neutral-300">|</span>
              <span title="Uncalibrated extraction model probability before verification">
                Uncalibrated Model Confidence: {formatPercent(item.raw_confidence, 1)}
              </span>
              {item.reasons.length === 0 ? (
                <>
                  <span className="text-neutral-300">|</span>
                  <span className="inline-flex items-center gap-1 font-sans text-emerald-700">
                    <CheckCircle2 className="h-3 w-3" />
                    Evidence Aligned
                  </span>
                </>
              ) : (
                <>
                  <span className="text-neutral-300">|</span>
                  <span className="font-sans text-neutral-500">
                    Verification Notes:{' '}
                    {item.reasons.map((r) => REASON_LABELS[r] ?? r).join(', ')}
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
                  Hide verification details <ChevronUp className="h-3.5 w-3.5" />
                </>
              ) : (
                <>
                  Show verification details <ChevronDown className="h-3.5 w-3.5" />
                </>
              )}
            </button>
          </div>

          {showSignals && (
            <div className="mt-3 grid grid-cols-1 gap-x-4 gap-y-1.5 rounded-lg border border-neutral-100 bg-neutral-50/70 p-3 font-mono text-[11px] text-neutral-700 sm:grid-cols-2">
              <div>
                Question Word Coverage: {formatMetric(item.signals.question_token_coverage, 2)}
              </div>
              <div>
                Question Spelling Similarity:{' '}
                {formatMetric(item.signals.question_char_similarity, 2)}
              </div>
              <div>
                Answer Region Match: {formatMetric(item.signals.answer_region_match, 2)}
              </div>
              <div>
                Spatial Proximity Score: {formatMetric(item.signals.qa_spatial_proximity, 2)}
              </div>
              <div>
                Evidence Entailment Probability: {formatMetric(item.signals.nli_entailment, 2)}
              </div>
              <div>
                Evidence Support Score: {formatMetric(item.signals.nli_support_margin, 2)}
              </div>
              <div>
                Text Recognition Confidence: {formatMetric(item.signals.mean_ocr_confidence, 2)}
              </div>
              <div>
                Normalized Image Sharpness: {formatMetric(item.signals.normalized_sharpness, 2)}
              </div>
              <div>
                Total Processing Time:{' '}
                {item.stage_latencies_ms.total_ms?.toFixed(0) ?? '0'} milliseconds
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
