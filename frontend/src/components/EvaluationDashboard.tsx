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
      <div className="flex h-full items-center justify-center p-12 text-sm text-slate-500">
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
    baseUnsupp: pt.unsupported_rate,
    trustdocUnsupp:
      curvesSource.trustdoc_multi_signal?.[idx]?.unsupported_rate ?? pt.unsupported_rate,
  }))

  const entityBarData = overview.entity_held_out_test.map((r) => ({
    name: asString(r.model_key),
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
    <div className="mx-auto max-w-7xl space-y-6 p-6">
      {/* Header Controls */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-slate-950">
            Model Calibration &amp; Benchmark Laboratory
          </h2>
          <p className="text-xs text-slate-500">
            Live metrics loaded directly from executed artifacts ({overview.generated_from})
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Tabs value={splitTrack} onValueChange={(v) => setSplitTrack(v as 'test' | 'validation')}>
            <TabsList>
              <TabsTrigger value="test">Locked Held-Out Test (50 docs / 898 QA)</TabsTrigger>
              <TabsTrigger value="validation">Validation (30 docs / 651 QA)</TabsTrigger>
            </TabsList>
          </Tabs>
          <Tabs value={qaSource} onValueChange={(v) => setQaSource(v as 'rapidocr' | 'oracle')}>
            <TabsList>
              <TabsTrigger value="rapidocr">RapidOCR Pipeline</TabsTrigger>
              <TabsTrigger value="oracle">Oracle Inputs</TabsTrigger>
            </TabsList>
          </Tabs>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Card>
          <CardContent className="p-4">
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Reliability ECE (10-bin)
            </p>
            <div className="mt-1 flex items-baseline gap-2">
              <span className="font-mono text-2xl font-bold text-emerald-700">
                {formatMetric(asNumber(trustRow?.reliability_ece), 4)}
              </span>
              <span className="font-mono text-xs text-slate-400 line-through">
                {formatMetric(asNumber(baseRow?.reliability_ece), 4)}
              </span>
            </div>
            <p className="mt-1 text-[11px] text-slate-500">TrustDoc vs uncalibrated base QA</p>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="p-4">
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Unanswerable AUROC
            </p>
            <div className="mt-1 flex items-baseline gap-2">
              <span className="font-mono text-2xl font-bold text-slate-950">
                {formatMetric(asNumber(trustRow?.answerable_detection_auroc), 4)}
              </span>
              <span className="font-mono text-xs text-slate-400">
                (base {formatMetric(asNumber(baseRow?.answerable_detection_auroc), 3)})
              </span>
            </div>
            <p className="mt-1 text-[11px] text-slate-500">Cross-document hallucination detection</p>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="p-4">
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Unsupported @ 50% Cov
            </p>
            <div className="mt-1 flex items-baseline gap-2">
              <span className="font-mono text-2xl font-bold text-indigo-700">
                {formatPercent(asNumber(trustRow?.unsupported_at_cov_50), 2)}
              </span>
              <span className="font-mono text-xs text-rose-500 line-through">
                {formatPercent(asNumber(baseRow?.unsupported_at_cov_50), 2)}
              </span>
            </div>
            <p className="mt-1 text-[11px] text-slate-500">Unanswerable error reduction</p>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="p-4">
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Selective AURC
            </p>
            <div className="mt-1 flex items-baseline gap-2">
              <span className="font-mono text-2xl font-bold text-slate-950">
                {formatMetric(asNumber(trustRow?.selective_aurc), 4)}
              </span>
              <span className="font-mono text-xs text-slate-400">
                (base {formatMetric(asNumber(baseRow?.selective_aurc), 4)})
              </span>
            </div>
            <p className="mt-1 text-[11px] text-slate-500">Area under Risk-Coverage curve</p>
          </CardContent>
        </Card>
      </div>

      {/* Charts Grid */}
      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>
              Held-Out Test Risk-Coverage Curve ({qaSource === 'rapidocr' ? 'RapidOCR' : 'Oracle'})
            </CardTitle>
          </CardHeader>
          <CardContent className="h-72 pt-4">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={mergedCurve} margin={{ top: 5, right: 15, bottom: 5, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="coverage"
                  unit="%"
                  tick={{ fontSize: 11, fill: '#475569' }}
                />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#475569' }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line
                  type="monotone"
                  dataKey="baseRisk"
                  name="Base Conf (Risk)"
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                  dot={false}
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="trustdocRisk"
                  name="TrustDoc (Risk)"
                  stroke="#0f172a"
                  dot={false}
                  strokeWidth={2.5}
                />
                <Line
                  type="monotone"
                  dataKey="trustdocUnsupp"
                  name="TrustDoc (Unsupported)"
                  stroke="#059669"
                  dot={false}
                  strokeWidth={2}
                />
              </LineChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Entity Classification Modality &amp; Calibration (Held-Out Test)</CardTitle>
          </CardHeader>
          <CardContent className="h-72 pt-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={entityBarData} margin={{ top: 5, right: 15, bottom: 5, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#475569' }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#475569' }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="macroF1" name="Macro F1" fill="#0f172a" radius={[4, 4, 0, 0]} />
                <Bar dataKey="rawEce" name="Raw ECE" fill="#e11d48" radius={[4, 4, 0, 0]} />
                <Bar dataKey="scaledEce" name="Temp-Scaled ECE" fill="#059669" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>
      </div>

      {/* 3-Way Operational Triage + Calibration Comparison Table */}
      <div className="grid gap-6 lg:grid-cols-3">
        <Card>
          <CardHeader>
            <CardTitle>3-Way Policy Triage (Held-Out Test)</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {(['ANSWER', 'REVIEW', 'ABSTAIN'] as const).map((tier) => {
              const row = policy3Way[tier] ?? {}
              return (
                <div
                  key={tier}
                  className="flex items-center justify-between rounded-lg border border-slate-100 bg-slate-50/70 p-3"
                >
                  <div>
                    <Badge
                      variant={
                        tier === 'ANSWER' ? 'answer' : tier === 'REVIEW' ? 'review' : 'abstain'
                      }
                    >
                      {tier}
                    </Badge>
                    <p className="mt-1 font-mono text-xs text-slate-600">
                      {row.count ?? 0} queries ({formatPercent(row.fraction, 1)})
                    </p>
                  </div>
                  <div className="text-right font-mono text-xs">
                    <p className="font-semibold text-slate-900">
                      Prec {formatPercent(row.valid_answer_precision, 1)}
                    </p>
                    <p className="text-[11px] text-slate-500">
                      Unans {formatPercent(row.unanswerable_fraction_in_bucket, 2)}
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
              <thead className="border-b border-slate-100 bg-slate-50 text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-2.5">Method</th>
                  <th className="px-3 py-2.5 text-right">ECE</th>
                  <th className="px-3 py-2.5 text-right">Brier</th>
                  <th className="px-3 py-2.5 text-right">AURC</th>
                  <th className="px-3 py-2.5 text-right">AUROC</th>
                  <th className="px-3 py-2.5 text-right">Unsup@50%</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {selectiveRows.map((row) => (
                  <tr
                    key={asString(row.method)}
                    className={
                      row.method === '5_trustdoc_multi_signal' ? 'bg-emerald-50/50 font-semibold' : ''
                    }
                  >
                    <td className="px-4 py-2 font-sans text-slate-800">{asString(row.method)}</td>
                    <td className="px-3 py-2 text-right">{formatMetric(asNumber(row.reliability_ece), 4)}</td>
                    <td className="px-3 py-2 text-right">{formatMetric(asNumber(row.reliability_brier), 4)}</td>
                    <td className="px-3 py-2 text-right">{formatMetric(asNumber(row.selective_aurc), 4)}</td>
                    <td className="px-3 py-2 text-right">{formatMetric(asNumber(row.answerable_detection_auroc), 4)}</td>
                    <td className="px-3 py-2 text-right">{formatPercent(asNumber(row.unsupported_at_cov_50), 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>
      </div>

      {/* Entity Comparison & LoRA / Error Analysis */}
      <Tabs defaultValue="entities" className="space-y-4">
        <TabsList>
          <TabsTrigger value="entities">Entity Modalities ({splitTrack})</TabsTrigger>
          <TabsTrigger value="lora">LoRA &amp; Scan Degradation</TabsTrigger>
          <TabsTrigger value="errors">Held-Out Error Case Studies</TabsTrigger>
        </TabsList>

        <TabsContent value="entities">
          <Card>
            <CardContent className="overflow-x-auto p-0">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-100 bg-slate-50 text-[11px] uppercase text-slate-500">
                  <tr>
                    <th className="px-4 py-2.5">Model</th>
                    <th className="px-3 py-2.5 text-right">Accuracy</th>
                    <th className="px-3 py-2.5 text-right">Macro F1</th>
                    <th className="px-3 py-2.5 text-right">ECE</th>
                    <th className="px-3 py-2.5 text-right">AURC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono">
                  {entityRows.map((row, idx) => (
                    <tr key={idx}>
                      <td className="px-4 py-2 font-sans text-slate-800">{asString(row.model)}</td>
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
              <CardTitle>Parameter-Efficient LoRA (r=8) Trade-Off</CardTitle>
            </CardHeader>
            <CardContent className="overflow-x-auto p-0">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-100 bg-slate-50 text-[11px] uppercase text-slate-500">
                  <tr>
                    <th className="px-4 py-2">Backbone</th>
                    <th className="px-3 py-2 text-right">Trainable %</th>
                    <th className="px-3 py-2 text-right">Macro F1</th>
                    <th className="px-3 py-2 text-right">ECE</th>
                    <th className="px-3 py-2 text-right">Merged Diff</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono">
                  {overview.lora_efficiency.map((row, idx) => (
                    <tr key={idx}>
                      <td className="px-4 py-2 font-sans text-slate-800">{asString(row.model)}</td>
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
              <CardTitle>Synthetic Scan Degradation Stress Test (10 Docs)</CardTitle>
            </CardHeader>
            <CardContent className="overflow-x-auto p-0">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-100 bg-slate-50 text-[11px] uppercase text-slate-500">
                  <tr>
                    <th className="px-4 py-2">Condition</th>
                    <th className="px-3 py-2 text-right">OCR Conf</th>
                    <th className="px-3 py-2 text-right">Macro F1</th>
                    <th className="px-3 py-2 text-right">ECE</th>
                    <th className="px-3 py-2 text-right">AURC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono">
                  {overview.degradation_benchmark.map((row, idx) => (
                    <tr key={idx}>
                      <td className="px-4 py-2 font-sans text-slate-800">{asString(row.condition)}</td>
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
                <div key={idx} className="rounded-lg border border-rose-100 bg-rose-50/40 p-3 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] font-semibold text-slate-700">
                      {asString(ex.example_id)}
                    </span>
                    <Badge variant="abstain">{asString(ex.decision)}</Badge>
                  </div>
                  <p className="mt-1 font-medium text-slate-900">{asString(ex.question)}</p>
                  <p className="mt-0.5 font-mono text-[11px] text-slate-600">
                    Raw Pred: &ldquo;{asString(ex.predicted_answer)}&rdquo; (Raw Conf{' '}
                    {formatPercent(asNumber(ex.raw_confidence), 2)} → TrustDoc{' '}
                    {formatPercent(asNumber(ex.reliability_score), 1)})
                  </p>
                </div>
              ))}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>
                False Abstentions on Correct Answerable ({asString(errorQa.false_abstentions_on_correct_answerable_count)} cases)
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2.5">
              {falseAbstains.map((ex, idx) => (
                <div key={idx} className="rounded-lg border border-amber-100 bg-amber-50/40 p-3 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] font-semibold text-slate-700">
                      {asString(ex.example_id)}
                    </span>
                    <Badge variant="review">ANLS {formatMetric(asNumber(ex.anls), 2)}</Badge>
                  </div>
                  <p className="mt-1 font-medium text-slate-900">{asString(ex.question)}</p>
                  <p className="mt-0.5 font-mono text-[11px] text-slate-600">
                    Predicted: &ldquo;{asString(ex.predicted_answer)}&rdquo; · TrustDoc{' '}
                    {formatPercent(asNumber(ex.reliability_score), 1)} · NLI{' '}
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
