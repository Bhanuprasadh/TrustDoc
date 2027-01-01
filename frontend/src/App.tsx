import * as React from 'react'
import {
  Activity,
  BarChart3,
  Cpu,
  FileSearch,
  Layers,
  ShieldCheck,
} from 'lucide-react'

import { trustdocApi } from '@/api/client'
import { DocumentCanvas } from '@/components/DocumentCanvas'
import { DocumentSidebar } from '@/components/DocumentSidebar'
import { EvaluationDashboard } from '@/components/EvaluationDashboard'
import { TrustInspector } from '@/components/TrustInspector'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { cn } from '@/lib/utils'
import type {
  DocumentDetailResponse,
  DocumentPageOCRResponse,
  DocumentSummary,
  ExperimentOverviewResponse,
  HealthResponse,
  QAResponse,
} from '@/types/api'

type WorkspaceView = 'workbench' | 'benchmarks' | 'architecture'

export function App() {
  const [view, setView] = React.useState<WorkspaceView>('workbench')
  const [health, setHealth] = React.useState<HealthResponse | null>(null)
  const [documents, setDocuments] = React.useState<DocumentSummary[]>([])
  const [selectedDocId, setSelectedDocId] = React.useState<string | null>(null)
  const [docDetail, setDocDetail] = React.useState<DocumentDetailResponse | null>(null)
  const [pageNumber, setPageNumber] = React.useState(1)
  const [pageOcr, setPageOcr] = React.useState<DocumentPageOCRResponse | null>(null)
  const [loadingPage, setLoadingPage] = React.useState(false)
  const [uploading, setUploading] = React.useState(false)
  const [uploadError, setUploadError] = React.useState<string | null>(null)
  const [asking, setAsking] = React.useState(false)
  const [qaError, setQaError] = React.useState<string | null>(null)
  const [activeQa, setActiveQa] = React.useState<QAResponse | null>(null)
  const [tauLow, setTauLow] = React.useState(0.35)
  const [tauHigh, setTauHigh] = React.useState(0.65)
  const [overview, setOverview] = React.useState<ExperimentOverviewResponse | null>(null)
  const [loadingOverview, setLoadingOverview] = React.useState(false)

  const refreshDocuments = React.useCallback(async () => {
    const docs = await trustdocApi.listDocuments()
    setDocuments(docs)
    setSelectedDocId((prev) => prev ?? docs[0]?.id ?? null)
  }, [])

  React.useEffect(() => {
    void trustdocApi
      .getHealth()
      .then((h) => {
        setHealth(h)
        setTauLow(h.tau_low)
        setTauHigh(h.tau_high)
      })
      .catch(() => null)
    void refreshDocuments()
  }, [refreshDocuments])

  // Poll processing documents every 1.5s until ready/failed
  React.useEffect(() => {
    const hasPending = documents.some((d) => d.status === 'pending' || d.status === 'processing')
    if (!hasPending) return
    const timer = window.setInterval(() => {
      void refreshDocuments()
    }, 1500)
    return () => window.clearInterval(timer)
  }, [documents, refreshDocuments])

  // Load selected document detail + page 1 OCR
  React.useEffect(() => {
    if (!selectedDocId) {
      setDocDetail(null)
      setPageOcr(null)
      return
    }
    const current = documents.find((d) => d.id === selectedDocId)
    if (!current || current.status !== 'ready') {
      setPageOcr(null)
      return
    }

    let cancelled = false
    setLoadingPage(true)
    setQaError(null)
    void Promise.all([
      trustdocApi.getDocumentDetail(selectedDocId),
      trustdocApi.getPageOCR(selectedDocId, pageNumber),
    ])
      .then(([detail, ocr]) => {
        if (cancelled) return
        setDocDetail(detail)
        setPageOcr(ocr)
        setActiveQa((prev) =>
          prev && prev.document_id === selectedDocId ? prev : detail.qa_history[0] ?? null,
        )
      })
      .catch(() => null)
      .finally(() => {
        if (!cancelled) setLoadingPage(false)
      })

    return () => {
      cancelled = true
    }
  }, [selectedDocId, pageNumber, documents])

  // Lazy-load evaluation overview when switching to Benchmarks tab
  React.useEffect(() => {
    if (view !== 'benchmarks' || overview !== null) return
    setLoadingOverview(true)
    void trustdocApi
      .getExperimentsOverview()
      .then(setOverview)
      .finally(() => setLoadingOverview(false))
  }, [view, overview])

  const handleSelectDoc = (docId: string) => {
    setSelectedDocId(docId)
    setPageNumber(1)
    setActiveQa(null)
    setQaError(null)
  }

  const handleUpload = async (file: File) => {
    setUploading(true)
    setUploadError(null)
    try {
      const created = await trustdocApi.uploadDocument(file)
      await refreshDocuments()
      setSelectedDocId(created.id)
      setPageNumber(1)
      setActiveQa(null)
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed')
    } finally {
      setUploading(false)
    }
  }

  const handleDelete = async (docId: string) => {
    await trustdocApi.deleteDocument(docId)
    const remaining = documents.filter((d) => d.id !== docId)
    setDocuments(remaining)
    if (selectedDocId === docId) {
      setSelectedDocId(remaining[0]?.id ?? null)
      setActiveQa(null)
      setPageOcr(null)
    }
  }

  const handleAsk = async (question: string) => {
    if (!selectedDocId) return
    setAsking(true)
    setQaError(null)
    try {
      const resp = await trustdocApi.askQuestion(selectedDocId, {
        question,
        page_number: pageNumber,
        tau_low: tauLow,
        tau_high: tauHigh,
      })
      setActiveQa(resp)
      const detail = await trustdocApi.getDocumentDetail(selectedDocId)
      setDocDetail(detail)
      await refreshDocuments()
    } catch (err) {
      setQaError(err instanceof Error ? err.message : 'Query execution failed')
    } finally {
      setAsking(false)
    }
  }

  const selectedSummary = documents.find((d) => d.id === selectedDocId) ?? null

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-slate-50 text-slate-900">
      {/* Top Navigation Header */}
      <header className="flex h-14 shrink-0 items-center justify-between border-b border-slate-200 bg-white px-5">
        <div className="flex items-center gap-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-white shadow-xs">
              <ShieldCheck className="h-4 w-4" />
            </div>
            <div>
              <span className="text-sm font-bold tracking-tight text-slate-950">TrustDoc</span>
              <span className="ml-2 hidden text-xs text-slate-500 sm:inline">
                Evidence-Grounded Document Intelligence
              </span>
            </div>
          </div>

          <nav className="flex items-center gap-1 rounded-lg bg-slate-100 p-1">
            {(
              [
                ['workbench', 'Document Workbench', FileSearch],
                ['benchmarks', 'Evaluation Lab', BarChart3],
                ['architecture', 'Pipeline & Policy', Layers],
              ] as const
            ).map(([id, label, Icon]) => (
              <button
                key={id}
                type="button"
                onClick={() => setView(id)}
                className={cn(
                  'inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-medium transition-all',
                  view === id
                    ? 'bg-white text-slate-950 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900',
                )}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            ))}
          </nav>
        </div>

        <div className="flex items-center gap-2">
          {health ? (
            <>
              <Badge variant={health.estimator_loaded ? 'answer' : 'review'} className="font-mono text-[11px]">
                <Activity className="h-3 w-3" />
                {health.estimator_loaded ? 'Calibrator Ready' : 'Calibrator Missing'}
              </Badge>
              <Badge variant="outline" className="hidden md:inline-flex font-mono text-[11px]">
                <Cpu className="h-3 w-3" />
                {health.device.toUpperCase()} · {health.database_backend}
              </Badge>
            </>
          ) : (
            <Badge variant="abstain" className="font-mono text-[11px]">
              API Offline
            </Badge>
          )}
        </div>
      </header>

      {/* Main Content Body */}
      <main className="min-h-0 flex-1 overflow-hidden">
        {view === 'workbench' && (
          <div className="grid h-full grid-cols-1 lg:grid-cols-[270px_1fr_390px]">
            <DocumentSidebar
              documents={documents}
              selectedId={selectedDocId}
              uploading={uploading}
              uploadError={uploadError}
              onSelect={handleSelectDoc}
              onUpload={(f) => void handleUpload(f)}
              onDelete={(id) => void handleDelete(id)}
            />
            <DocumentCanvas
              pageOcr={pageOcr}
              pageNumber={pageNumber}
              totalPages={selectedSummary?.page_count ?? 1}
              activeQa={activeQa}
              loading={loadingPage}
              onPageChange={(p) => setPageNumber(p)}
            />
            <TrustInspector
              docId={selectedDocId}
              docFilename={selectedSummary?.filename ?? null}
              docReady={selectedSummary?.status === 'ready'}
              pageNumber={pageNumber}
              asking={asking}
              qaError={qaError}
              activeQa={activeQa}
              history={docDetail?.qa_history ?? []}
              tauLow={tauLow}
              tauHigh={tauHigh}
              onThresholdsChange={(low, high) => {
                setTauLow(low)
                setTauHigh(high)
              }}
              onAsk={(q) => void handleAsk(q)}
              onSelectHistory={(item) => {
                setPageNumber(item.page_number)
                setActiveQa(item)
              }}
            />
          </div>
        )}

        {view === 'benchmarks' && (
          <div className="h-full overflow-y-auto">
            <EvaluationDashboard overview={overview} loading={loadingOverview} />
          </div>
        )}

        {view === 'architecture' && (
          <div className="mx-auto max-w-5xl space-y-6 overflow-y-auto p-6 h-full">
            <Card>
              <CardHeader>
                <CardTitle>Eight-Stage TrustDoc Processing &amp; Verification Pipeline</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4 text-xs text-slate-700 leading-relaxed">
                <div className="grid gap-3 md:grid-cols-4">
                  {[
                    ['1. PDF / Image Ingestion', 'pypdfium2 multi-page rendering + Laplacian/contrast quality audit'],
                    ['2. Self-Contained OCR', 'RapidOCR ONNX line polygons + per-line confidence'],
                    ['3. Multimodal DocQA', 'LayoutLM-DocQA over 2D coordinates returning span & raw confidence'],
                    ['4. Selective Triage', '14-signal logistic estimator (Grounding + DeBERTa NLI + Quality) → ANSWER / REVIEW / ABSTAIN'],
                  ].map(([title, desc]) => (
                    <div key={title} className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                      <p className="font-semibold text-slate-900">{title}</p>
                      <p className="mt-1 text-slate-600">{desc}</p>
                    </div>
                  ))}
                </div>
                <div className="rounded-xl border border-slate-200 bg-slate-900 p-4 font-mono text-[11px] text-slate-100">
                  <p>FastAPI Endpoints: GET /api/health · GET/POST /api/documents · GET /api/documents/{'{id}'}/pages/{'{p}'} · POST /api/documents/{'{id}'}/qa · GET /api/experiments/overview</p>
                  <p className="mt-1 text-slate-400">
                    Active Thresholds: τ_low = {tauLow.toFixed(2)} (ABSTAIN below) · τ_high = {tauHigh.toFixed(2)} (ANSWER above)
                  </p>
                </div>
              </CardContent>
            </Card>
          </div>
        )}
      </main>
    </div>
  )
}

export default App
