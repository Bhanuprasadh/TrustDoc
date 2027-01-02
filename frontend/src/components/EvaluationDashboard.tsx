import * as React from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { formatMetric, formatPercent } from '@/lib/utils'
import type { ExperimentOverviewResponse } from '@/types/api'

interface EvaluationDashboardProps {
  overview: ExperimentOverviewResponse | null
  loading: boolean
}

const METHOD_NAMES: Record<string, string> = {
  '1_base_confidence': 'Uncalibrated Extraction Confidence Baseline',
  '2_temperature_scaling': 'Post-Hoc Temperature Scaling Baseline',
  '3_confidence_calibrator_only': 'Confidence-Only Error Calibrator Baseline',
  '4_verification_signals_only': 'Verification Signals Only Baseline',
  '5_trustdoc_multi_signal': 'TrustDoc Multi-Signal Reliability Estimator',
}

function asNumber(val: unknown): number | null {
  return typeof val === 'number' && Number.isFinite(val) ? val : null
}

function asString(val: unknown): string {
  return typeof val === 'string' ? val : String(val ?? '')
}

export function EvaluationDashboard({ overview, loading }: EvaluationDashboardProps) {
  const [splitTrack, setSplitTrack] = React.useState<'test' | 'validation'>('test')
  const [qaSource, setQaSource] = React.useState<'rapidocr' | 'oracle'>('rapidocr')

  if (loading || !overview) {
    return (
      <div className="flex h-full items-center justify-center p-12 text-sm text-neutral-500">
        Loading experimental evaluation artifacts...
      </div>
    )
  }

  const selectiveRows =
    splitTrack === 'test'
      ? qaSource === 'rapidocr'
        ? overview.selective_test_rapidocr
        : overview.selective_test_oracle
      : qaSource === 'rapidocr'
        ? overview.selective_validation_rapidocr
        : overview.selective_validation_oracle

  const entityRows =
    splitTrack === 'test' ? overview.entity_held_out_test : overview.entity_validation

  const curvesSource =
    qaSource === 'rapidocr'
      ? overview.risk_coverage_curves_test_rapidocr
      : overview.risk_coverage_curves_test_oracle

  const mergedCurve = (curvesSource.base_confidence ?? []).map((pt, idx) => ({
    coverage: Math.round(pt.coverage * 100),
    baseRisk: pt.selective_risk,
    trustdocRisk: curvesSource.trustdoc_multi_signal?.[idx]?.selective_risk ?? pt.selective_risk,
    trustdocUnsupp:
      curvesSource.trustdoc_multi_signal?.[idx]?.unsupported_rate ?? pt.unsupported_rate,
  }))

  const entityBarData = overview.entity_held_out_test.map((r) => ({
    name: asString(r.model),
    macroF1: asNumber(r.macro_f1) ?? 0,
    rawEce: asNumber(r.raw_ece_10_bins) ?? 0,
    scaledEce: asNumber(r.temp_scaled_ece_10_bins) ?? asNumber(r.raw_ece_10_bins) ?? 0,
  }))

  const policy3Way =
    qaSource === 'rapidocr' ? overview.policy_3way_test_rapidocr : overview.policy_3way_test_oracle

  const errorQa = (overview.error_analysis_summary.qa_rapidocr_error_categories ?? {}) as Record<
    string,
    unknown
  >
  const caughtExamples = (errorQa.caught_hallucination_examples ?? []) as Array<
    Record<string, unknown>
  >
  const falseAbstains = (errorQa.false_abstention_examples ?? []) as Array<Record<string, unknown>>

  const baseRow = selectiveRows.find((r) => r.method === '1_base_confidence')
  const trustRow = selectiveRows.find((r) => r.method === '5_trustdoc_multi_signal')

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-6 md:p-8">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-neutral-200 pb-4">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-neutral-900">
            Research Laboratory &amp; Model Evaluation
          </h2>
          <p className="text-xs text-neutral-500">
            Experimental benchmark metrics loaded from saved evaluation files ({overview.generated_from})
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Tabs value={splitTrack} onValueChange={(v) => setSplitTrack(v as 'test' | 'validation')}>
            <TabsList>
              <TabsTrigger value="test">Held-Out Test Set (50 Documents, 898 Questions)</TabsTrigger>
              <TabsTrigger value="validation">Validation Set (30 Documents, 651 Questions)</TabsTrigger>
            </TabsList>
          </Tabs>
          <Tabs value={qaSource} onValueChange={(v) => setQaSource(v as 'rapidocr' | 'oracle')}>
            <TabsList>
              <TabsTrigger value="rapidocr">Automated Text Recognition</TabsTrigger>
              <TabsTrigger value="oracle">Ground-Truth Annotations</TabsTrigger>
            </TabsList>
          </Tabs>
        </div>
      </div>

      {/* Key Metric Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Card>
          <CardContent className="p-4">
            <p className="text-xs text-neutral-500">Expected Calibration Error (10 Bins)</p>
            <div className="mt-1 flex items-baseline gap-2">
              <span className="font-mono text-2xl font-semibold text-emerald-700">
                {formatMetric(asNumber(trustRow?.reliability_ece), 4)}
              </span>
              <span className="font-mono text-xs text-neutral-400 line-through">
                {formatMetric(asNumber(baseRow?.reliability_ece), 4)}
              </span>
            </div>
            <p className="mt-1 text-[11px] text-neutral-500">
              TrustDoc calibrated score compared with raw baseline
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="p-4">
            <p className="text-xs text-neutral-500">Unanswerable Detection Area Under ROC</p>
            <div className="mt-1 flex items-baseline gap-2">
              <span className="font-mono text-2xl font-semibold text-neutral-900">
                {formatMetric(asNumber(trustRow?.answerable_detection_auroc), 4)}
              </span>
              <span className="font-mono text-xs text-neutral-400">
                Baseline: {formatMetric(asNumber(baseRow?.answerable_detection_auroc), 3)}
              </span>
            </div>
            <p className="mt-1 text-[11px] text-neutral-500">
              Separation between answerable and unanswerable queries
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="p-4">
            <p className="text-xs text-neutral-500">Unsupported Answers at 50% Coverage</p>
            <div className="mt-1 flex items-baseline gap-2">
              <span className="font-mono text-2xl font-semibold text-emerald-700">
                {formatPercent(asNumber(trustRow?.unsupported_at_cov_50), 2)}
              </span>
              <span className="font-mono text-xs text-neutral-400 line-through">
                {formatPercent(asNumber(baseRow?.unsupported_at_cov_50), 2)}
              </span>
            </div>
            <p className="mt-1 text-[11px] text-neutral-500">
              Reduction in hallucinated answers on unanswerable prompts
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="p-4">
            <p className="text-xs text-neutral-500">Area Under Risk-Coverage Curve</p>
            <div className="mt-1 flex items-baseline gap-2">
              <span className="font-mono text-2xl font-semibold text-neutral-900">
                {formatMetric(asNumber(trustRow?.selective_aurc), 4)}
              </span>
              <span className="font-mono text-xs text-neutral-400">
                Baseline: {formatMetric(asNumber(baseRow?.selective_aurc), 4)}
              </span>
            </div>
            <p className="mt-1 text-[11px] text-neutral-500">Lower values indicate safer ranking</p>
          </CardContent>
        </Card>
      </div>

      {/* Charts */}
      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>
              Held-Out Test Risk-Coverage Curve (
              {qaSource === 'rapidocr' ? 'Automated Text Recognition' : 'Ground-Truth Annotations'})
            </CardTitle>
          </CardHeader>
          <CardContent className="h-72 pt-4">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={mergedCurve} margin={{ top: 5, right: 15, bottom: 5, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                <XAxis dataKey="coverage" unit="%" tick={{ fontSize: 11, fill: '#4b5563' }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#4b5563' }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line
                  type="monotone"
                  dataKey="baseRisk"
                  name="Uncalibrated Confidence Risk"
                  stroke="#9ca3af"
                  strokeDasharray="4 4"
                  dot={false}
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="trustdocRisk"
                  name="TrustDoc Selective Risk"
                  stroke="#111827"
                  dot={false}
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="trustdocUnsupp"
                  name="TrustDoc Unsupported Rate"
                  stroke="#16a34a"
                  dot={false}
                  strokeWidth={2}
                />
              </LineChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Entity Classification &amp; Calibration (Held-Out Test)</CardTitle>
          </CardHeader>
          <CardContent className="h-72 pt-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={entityBarData} margin={{ top: 5, right: 15, bottom: 5, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#4b5563' }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#4b5563' }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="macroF1" name="Macro F1 Score" fill="#16a34a" radius={[4, 4, 0, 0]} />
                <Bar
                  dataKey="rawEce"
                  name="Uncalibrated Error"
                  fill="#d1d5db"
                  radius={[4, 4, 0, 0]}
                />
                <Bar
                  dataKey="scaledEce"
                  name="Temperature-Scaled Error"
                  fill="#374151"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>
      </div>

      {/* 3-Way Decision Breakdown + Comparison Table */}
      <div className="grid gap-6 lg:grid-cols-3">
        <Card>
          <CardHeader>
            <CardTitle>Three-Way Decision Breakdown (Held-Out Test)</CardTitle>
          </CardHeader>
          <CardContent className="space-y-2.5">
            {(['ANSWER', 'REVIEW', 'ABSTAIN'] as const).map((tier) => {
              const row = policy3Way[tier] ?? {}
              return (
                <div
                  key={tier}
                  className="flex items-center justify-between rounded-lg border border-neutral-200 bg-neutral-50/50 p-3"
                >
                  <div>
                    <Badge
                      variant={
                        tier === 'ANSWER' ? 'answer' : tier === 'REVIEW' ? 'review' : 'abstain'
                      }
                    >
                      {tier === 'ANSWER'
                        ? 'Verified Answer'
                        : tier === 'REVIEW'
                          ? 'Human Review'
                          : 'Abstained'}
                    </Badge>
                    <p className="mt-1 font-mono text-xs text-neutral-600">
                      {row.count ?? 0} questions ({formatPercent(row.fraction, 1)})
                    </p>
                  </div>
                  <div className="text-right font-mono text-xs">
                    <p className="font-semibold text-neutral-900">
                      Valid Precision: {formatPercent(row.valid_answer_precision, 1)}
                    </p>
                    <p className="text-[11px] text-neutral-500">
                      Unanswerable Share: {formatPercent(row.unanswerable_fraction_in_bucket, 2)}
                    </p>
                  </div>
                </div>
              )
            })}
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Selective Reliability Method Comparison</CardTitle>
          </CardHeader>
          <CardContent className="overflow-x-auto p-0">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-neutral-200 bg-neutral-50 text-[11px] text-neutral-500">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Method</th>
                  <th className="px-3 py-2.5 text-right font-medium">Calibration Error</th>
                  <th className="px-3 py-2.5 text-right font-medium">Brier Score</th>
                  <th className="px-3 py-2.5 text-right font-medium">Risk-Coverage Area</th>
                  <th className="px-3 py-2.5 text-right font-medium">Detection Area Under ROC</th>
                  <th className="px-3 py-2.5 text-right font-medium">
                    Unsupported Rate at 50% Coverage
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-100 font-mono">
                {selectiveRows.map((row) => {
                  const key = asString(row.method)
                  return (
                    <tr
                      key={key}
                      className={
                        key === '5_trustdoc_multi_signal' ? 'bg-emerald-50/60 font-medium' : ''
                      }
                    >
                      <td className="px-4 py-2 font-sans text-neutral-800">
                        {METHOD_NAMES[key] ?? key}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {formatMetric(asNumber(row.reliability_ece), 4)}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {formatMetric(asNumber(row.reliability_brier), 4)}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {formatMetric(asNumber(row.selective_aurc), 4)}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {formatMetric(asNumber(row.answerable_detection_auroc), 4)}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {formatPercent(asNumber(row.unsupported_at_cov_50), 2)}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </CardContent>
        </Card>
      </div>

      {/* Tabs: Entities, LoRA/Degradation, Error Analysis */}
      <Tabs defaultValue="entities" className="space-y-4">
        <TabsList>
          <TabsTrigger value="conformal_ood">
            Conformal Risk Control &amp; Out-of-Distribution Transfer
          </TabsTrigger>
          <TabsTrigger value="entities">
            Entity Classification Modalities ({splitTrack === 'test' ? 'Held-Out Test' : 'Validation'})
          </TabsTrigger>
          <TabsTrigger value="lora">
            Low-Rank Adaptation &amp; Scan Degradation
          </TabsTrigger>
          <TabsTrigger value="errors">Held-Out Test Error Case Studies</TabsTrigger>
        </TabsList>

        <TabsContent value="conformal_ood" className="grid gap-6 lg:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle>Split Conformal Risk Control Audit (Finite-Sample Hallucination Bounds)</CardTitle>
            </CardHeader>
            <CardContent className="overflow-x-auto p-0">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-neutral-200 bg-neutral-50 text-[11px] text-neutral-500">
                  <tr>
                    <th className="px-4 py-2 font-medium">Dataset &amp; Verifier</th>
                    <th className="px-3 py-2 text-right font-medium">Target Risk Alpha</th>
                    <th className="px-3 py-2 text-right font-medium">Empirical Hallucination</th>
                    <th className="px-3 py-2 text-right font-medium">Valid Precision</th>
                    <th className="px-3 py-2 text-right font-medium">Coverage</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-100 font-mono">
                  {(overview.conformal_risk_audit ?? [])
                    .filter((r) => asString(r.model) === 'lora_linear' || asString(r.alpha) === '0.03')
                    .slice(0, 12)
                    .map((row, idx) => (
                      <tr key={idx}>
                        <td className="px-4 py-2 font-sans text-neutral-800">
                          {asString(row.dataset)} ({asString(row.model)})
                        </td>
                        <td className="px-3 py-2 text-right">{formatMetric(asNumber(row.alpha), 2)}</td>
                        <td className="px-3 py-2 text-right">
                          {formatMetric(asNumber(row.uncond_hallucination_rate), 4)}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {formatPercent(asNumber(row.valid_precision), 1)}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {formatPercent(asNumber(row.coverage), 1)}
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>
                Zero-Shot Out-of-Distribution Transfer (Trained on FUNSD Only → CORD Receipts &amp; Document Visual Question Answering)
              </CardTitle>
            </CardHeader>
            <CardContent className="overflow-x-auto p-0">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-neutral-200 bg-neutral-50 text-[11px] text-neutral-500">
                  <tr>
                    <th className="px-4 py-2 font-medium">Out-of-Distribution Benchmark</th>
                    <th className="px-3 py-2 text-right font-medium">Method</th>
                    <th className="px-3 py-2 text-right font-medium">Risk-Coverage Area</th>
                    <th className="px-3 py-2 text-right font-medium">Detection Area Under ROC</th>
                    <th className="px-3 py-2 text-right font-medium">Unsupported at 30% Coverage</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-100 font-mono">
                  {[
                    ...(
                      (overview.ood_transfer_metrics?.cord_ood_rapidocr ?? []) as Array<
                        Record<string, unknown>
                      >
                    ).map(
                      (r): Record<string, unknown> => ({
                        ...r,
                        bench: 'CORD Receipts (Text Recognition)',
                      }),
                    ),
                    ...(
                      (overview.ood_transfer_metrics?.docvqa_ood_rapidocr ?? []) as Array<
                        Record<string, unknown>
                      >
                    ).map(
                      (r): Record<string, unknown> => ({
                        ...r,
                        bench: 'Document Visual Question Answering',
                      }),
                    ),
                  ].map((row, idx) => (
                    <tr key={idx}>
                      <td className="px-4 py-2 font-sans text-neutral-800">{asString(row.bench)}</td>
                      <td className="px-3 py-2 text-right font-sans">{asString(row.method)}</td>
                      <td className="px-3 py-2 text-right">{formatMetric(asNumber(row.selective_aurc), 4)}</td>
                      <td className="px-3 py-2 text-right">
                        {formatMetric(asNumber(row.answerable_detection_auroc), 4)}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {formatPercent(asNumber(row.unsupported_at_cov_30), 2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="entities">
          <Card>
            <CardContent className="overflow-x-auto p-0">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-neutral-200 bg-neutral-50 text-[11px] text-neutral-500">
                  <tr>
                    <th className="px-4 py-2.5 font-medium">Model Architecture</th>
                    <th className="px-3 py-2.5 text-right font-medium">Accuracy</th>
                    <th className="px-3 py-2.5 text-right font-medium">Macro F1 Score</th>
                    <th className="px-3 py-2.5 text-right font-medium">
                      Expected Calibration Error
                    </th>
                    <th className="px-3 py-2.5 text-right font-medium">
                      Area Under Risk-Coverage Curve
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-100 font-mono">
                  {entityRows.map((row, idx) => (
                    <tr key={idx}>
                      <td className="px-4 py-2 font-sans text-neutral-800">{asString(row.model)}</td>
                      <td className="px-3 py-2 text-right">{formatPercent(asNumber(row.accuracy), 2)}</td>
                      <td className="px-3 py-2 text-right">{formatMetric(asNumber(row.macro_f1), 4)}</td>
                      <td className="px-3 py-2 text-right">
                        {formatMetric(
                          asNumber(row.temp_scaled_ece_10_bins) ??
                            asNumber(row.raw_ece_10_bins) ??
                            asNumber(row.ece_10_bins),
                          4,
                        )}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {formatMetric(asNumber(row.raw_aurc) ?? asNumber(row.aurc), 4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="lora" className="grid gap-6 lg:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle>Parameter-Efficient Low-Rank Adaptation (Rank 8)</CardTitle>
            </CardHeader>
            <CardContent className="overflow-x-auto p-0">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-neutral-200 bg-neutral-50 text-[11px] text-neutral-500">
                  <tr>
                    <th className="px-4 py-2 font-medium">Backbone Model</th>
                    <th className="px-3 py-2 text-right font-medium">Trainable Percentage</th>
                    <th className="px-3 py-2 text-right font-medium">Macro F1 Score</th>
                    <th className="px-3 py-2 text-right font-medium">Calibration Error</th>
                    <th className="px-3 py-2 text-right font-medium">Weight Merge Difference</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-100 font-mono">
                  {overview.lora_efficiency.map((row, idx) => (
                    <tr key={idx}>
                      <td className="px-4 py-2 font-sans text-neutral-800">{asString(row.model)}</td>
                      <td className="px-3 py-2 text-right">{formatMetric(asNumber(row.trainable_percent), 2)}%</td>
                      <td className="px-3 py-2 text-right">{formatMetric(asNumber(row.macro_f1), 4)}</td>
                      <td className="px-3 py-2 text-right">{formatMetric(asNumber(row.ece_10_bins), 4)}</td>
                      <td className="px-3 py-2 text-right">{asNumber(row.max_merge_prob_diff)?.toExponential(1) ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Synthetic Scan Degradation Benchmark (10 Documents)</CardTitle>
            </CardHeader>
            <CardContent className="overflow-x-auto p-0">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-neutral-200 bg-neutral-50 text-[11px] text-neutral-500">
                  <tr>
                    <th className="px-4 py-2 font-medium">Degradation Condition</th>
                    <th className="px-3 py-2 text-right font-medium">Recognition Confidence</th>
                    <th className="px-3 py-2 text-right font-medium">Macro F1 Score</th>
                    <th className="px-3 py-2 text-right font-medium">Calibration Error</th>
                    <th className="px-3 py-2 text-right font-medium">Risk-Coverage Area</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-100 font-mono">
                  {overview.degradation_benchmark.map((row, idx) => (
                    <tr key={idx}>
                      <td className="px-4 py-2 font-sans text-neutral-800">{asString(row.condition)}</td>
                      <td className="px-3 py-2 text-right">{formatMetric(asNumber(row.mean_ocr_confidence), 3)}</td>
                      <td className="px-3 py-2 text-right">{formatMetric(asNumber(row.macro_f1), 4)}</td>
                      <td className="px-3 py-2 text-right">{formatMetric(asNumber(row.ece_10_bins), 4)}</td>
                      <td className="px-3 py-2 text-right">{formatMetric(asNumber(row.aurc), 4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="errors" className="grid gap-6 lg:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle>
                Caught High-Confidence Hallucinations ({asString(errorQa.caught_high_conf_hallucinations_count)} cases)
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2.5">
              {caughtExamples.map((ex, idx) => (
                <div key={idx} className="rounded-lg border border-neutral-200 bg-neutral-50/70 p-3 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] font-medium text-neutral-700">
                      Document {asString(ex.document_id)}
                    </span>
                    <Badge variant="abstain">Abstained</Badge>
                  </div>
                  <p className="mt-1 font-medium text-neutral-900">{asString(ex.question)}</p>
                  <p className="mt-0.5 font-mono text-[11px] text-neutral-600">
                    Rejected Candidate: &ldquo;{asString(ex.predicted_answer)}&rdquo; (Uncalibrated Confidence{' '}
                    {formatPercent(asNumber(ex.raw_confidence), 1)} → Calibrated Reliability{' '}
                    {formatPercent(asNumber(ex.reliability_score), 1)})
                  </p>
                </div>
              ))}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>
                False Abstentions on Answerable Queries ({asString(errorQa.false_abstentions_on_correct_answerable_count)} cases)
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2.5">
              {falseAbstains.map((ex, idx) => (
                <div key={idx} className="rounded-lg border border-neutral-200 bg-neutral-50/70 p-3 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] font-medium text-neutral-700">
                      Document {asString(ex.document_id)}
                    </span>
                    <Badge variant="review">
                      String Similarity: {formatMetric(asNumber(ex.anls), 2)}
                    </Badge>
                  </div>
                  <p className="mt-1 font-medium text-neutral-900">{asString(ex.question)}</p>
                  <p className="mt-0.5 font-mono text-[11px] text-neutral-600">
                    Extracted Candidate: &ldquo;{asString(ex.predicted_answer)}&rdquo; · Calibrated
                    Reliability {formatPercent(asNumber(ex.reliability_score), 1)} · Evidence Support{' '}
                    {formatMetric(asNumber(ex.nli_support_margin), 2)}
                  </p>
                </div>
              ))}
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </div>
  )
}
