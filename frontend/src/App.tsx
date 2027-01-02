import {
  AlertCircle,
  BarChart3,
  CheckCircle2,
  FileImage,
  FileText,
  FolderOpen,
  Loader2,
  MessageSquarePlus,
  Paperclip,
  PanelRightClose,
  PanelRightOpen,
  Send,
  Settings,
  ShieldCheck,
  Trash2,
} from 'lucide-react'
import * as React from 'react'

import { trustdocApi } from '@/api/client'
import { ChatMessageCard } from '@/components/ChatMessageCard'
import { DocumentCanvas } from '@/components/DocumentCanvas'
import { EvaluationDashboard } from '@/components/EvaluationDashboard'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { cn, formatPercent } from '@/lib/utils'
import type {
  DocumentDetailResponse,
  DocumentPageOCRResponse,
  DocumentSummary,
  ExperimentOverviewResponse,
  HealthResponse,
  QAResponse,
} from '@/types/api'

type NavSection = 'chat' | 'workspace' | 'research' | 'settings'

const CURATED_PROMPTS: Record<string, string[]> = {
  'sample-83823750': [
    'Summarize this document',
    'What is the Sender Voice Number?',
    'Who is this document To?',
    'What is the Steel tips?',
  ],
  'sample-82250337_0338': [
    'Summarize this document',
    'What is the Brand?',
    'What is the Steel tips?',
    'What is the Pressure Drop?',
  ],
  'sample-87137840': ['Summarize this document', 'What is the DATE?', 'What is the Paper?'],
  'sample-82253058_3059': [
    'Summarize this document',
    'What is the DATE?',
    'What is the Name of Account?',
  ],
}

export function App() {
  const [section, setSection] = React.useState<NavSection>('chat')
  const [health, setHealth] = React.useState<HealthResponse | null>(null)
  const [documents, setDocuments] = React.useState<DocumentSummary[]>([])
  const [selectedDocId, setSelectedDocId] = React.useState<string | null>(null)
  const [docDetail, setDocDetail] = React.useState<DocumentDetailResponse | null>(null)
  const [pageNumber, setPageNumber] = React.useState(1)
  const [pageOcr, setPageOcr] = React.useState<DocumentPageOCRResponse | null>(null)
  const [loadingPage, setLoadingPage] = React.useState(false)
  const [showDrawer, setShowDrawer] = React.useState(false)
  const [activeQa, setActiveQa] = React.useState<QAResponse | null>(null)

  const [questionInput, setQuestionInput] = React.useState('')
  const [uploading, setUploading] = React.useState(false)
  const [uploadError, setUploadError] = React.useState<string | null>(null)
  const [asking, setAsking] = React.useState(false)
  const [qaError, setQaError] = React.useState<string | null>(null)

  const [tauLow, setTauLow] = React.useState(0.35)
  const [tauHigh, setTauHigh] = React.useState(0.65)
  const [defaultOcrBoxes, setDefaultOcrBoxes] = React.useState(true)
  const [searchAllPages, setSearchAllPages] = React.useState(true)

  const [overview, setOverview] = React.useState<ExperimentOverviewResponse | null>(null)
  const [loadingOverview, setLoadingOverview] = React.useState(false)

  const fileInputRef = React.useRef<HTMLInputElement | null>(null)
  const pollInFlightRef = React.useRef(false)

  const loadDocuments = React.useCallback(async () => {
    const docs = await trustdocApi.listDocuments()
    setDocuments(docs)
    setSelectedDocId((prev) => prev ?? docs[0]?.id ?? null)
  }, [])

  React.useEffect(() => {
    let active = true
    void Promise.all([
      trustdocApi.getHealth().catch(() => null),
      trustdocApi.listDocuments().catch(() => []),
    ]).then(([h, docs]) => {
      if (!active) return
      if (h) {
        setHealth(h)
        setTauLow(h.tau_low)
        setTauHigh(h.tau_high)
      }
      setDocuments(docs)
      setSelectedDocId((prev) => prev ?? docs[0]?.id ?? null)
    })
    return () => {
      active = false
    }
  }, [])

  const hasPendingDocuments = documents.some(
    (d) => d.status === 'pending' || d.status === 'processing',
  )

  React.useEffect(() => {
    if (!hasPendingDocuments) return
    let active = true
    const poll = async () => {
      if (!active || pollInFlightRef.current) return
      pollInFlightRef.current = true
      try {
        await loadDocuments()
      } catch {
        // Ignore transient polling failures and try again on the next tick
      } finally {
        pollInFlightRef.current = false
      }
    }
    const timer = window.setInterval(() => {
      void poll()
    }, 600)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [hasPendingDocuments, loadDocuments])

  const selectedDoc = documents.find((d) => d.id === selectedDocId) ?? null
  const isDocReady = selectedDoc?.status === 'ready'

  React.useEffect(() => {
    if (!selectedDocId || !isDocReady) return
    let cancelled = false
    void Promise.all([
      trustdocApi.getDocumentDetail(selectedDocId),
      trustdocApi.getPageOCR(selectedDocId, pageNumber),
    ])
      .then(([detail, ocr]) => {
        if (cancelled) return
        setDocDetail(detail)
        setPageOcr(ocr)
        setActiveQa((prev) =>
          prev && prev.document_id === selectedDocId
            ? prev
            : detail.qa_history[0] ?? null,
        )
      })
      .catch((err) => {
        if (!cancelled) {
          setQaError(err instanceof Error ? err.message : 'Failed to load document details')
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingPage(false)
      })
    return () => {
      cancelled = true
    }
  }, [selectedDocId, isDocReady, pageNumber])

  const handleSwitchSection = (next: NavSection) => {
    setSection(next)
    if (next === 'research' && overview === null && !loadingOverview) {
      setLoadingOverview(true)
      void trustdocApi
        .getExperimentsOverview()
        .then(setOverview)
        .finally(() => setLoadingOverview(false))
    }
  }

  const handleSelectDoc = (docId: string, readyOverride?: boolean) => {
    setSelectedDocId(docId)
    setPageNumber(1)
    setDocDetail(null)
    setPageOcr(null)
    setActiveQa(null)
    setQaError(null)
    const targetReady = readyOverride ?? documents.find((d) => d.id === docId)?.status === 'ready'
    setLoadingPage(targetReady)
  }

  const handleUpload = async (file: File) => {
    setUploading(true)
    setUploadError(null)
    try {
      const created = await trustdocApi.uploadDocument(file)
      setDocuments((prev) => [created, ...prev.filter((d) => d.id !== created.id)])
      handleSelectDoc(created.id, created.status === 'ready')
      setSection('chat')
      void loadDocuments().catch(() => undefined)
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Document upload failed')
    } finally {
      setUploading(false)
    }
  }

  const handleDelete = async (docId: string) => {
    await trustdocApi.deleteDocument(docId)
    const remaining = documents.filter((d) => d.id !== docId)
    setDocuments(remaining)
    if (selectedDocId === docId) {
      const nextId = remaining[0]?.id ?? null
      setSelectedDocId(nextId)
      setDocDetail(null)
      setPageOcr(null)
      setActiveQa(null)
    }
  }

  const handleAsk = async (promptText: string) => {
    const trimmed = promptText.trim()
    if (!trimmed || !selectedDocId || !isDocReady || asking) return
    setAsking(true)
    setQaError(null)
    setQuestionInput('')
    try {
      const targetPage =
        selectedDoc && selectedDoc.page_count > 1 && searchAllPages ? null : pageNumber
      const resp = await trustdocApi.askQuestion(selectedDocId, {
        question: trimmed,
        page_number: targetPage,
        tau_low: tauLow,
        tau_high: tauHigh,
      })
      const detail = await trustdocApi.getDocumentDetail(selectedDocId)
      setDocDetail(detail)
      setActiveQa(resp)
      if (resp.page_number !== pageNumber) {
        setPageNumber(resp.page_number)
      }
      await loadDocuments()
    } catch (err) {
      setQaError(err instanceof Error ? err.message : 'Failed to analyze question')
    } finally {
      setAsking(false)
    }
  }

  const handleClearChat = async () => {
    if (!selectedDocId || asking) return
    await trustdocApi.clearQaHistory(selectedDocId)
    const detail = await trustdocApi.getDocumentDetail(selectedDocId)
    setDocDetail(detail)
    setActiveQa(null)
    await loadDocuments()
  }

  const chronologicalHistory = React.useMemo(
    () => [...(docDetail?.qa_history ?? [])].reverse(),
    [docDetail],
  )
  const prompts = (selectedDocId && CURATED_PROMPTS[selectedDocId]) || [
    'Summarize this document',
    'What is the Date?',
    'What is the Total Amount?',
    'What is the Reference Number?',
  ]

  return (
    <div className="flex h-screen overflow-hidden bg-white text-neutral-900">
      {/* Left Navigation Sidebar */}
      <aside className="flex w-68 shrink-0 flex-col border-r border-neutral-200 bg-neutral-50/70">
        <div className="flex items-center justify-between px-4 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-emerald-200 bg-emerald-50 text-emerald-700">
              <ShieldCheck className="h-4 w-4" />
            </div>
            <div>
              <p className="text-sm font-semibold tracking-tight text-neutral-950">TrustDoc</p>
              <p className="text-[11px] text-neutral-500">Trustworthy Document Intelligence</p>
            </div>
          </div>
        </div>

        <div className="px-3 pb-3">
          <Button
            type="button"
            variant="secondary"
            className="w-full justify-start"
            onClick={() => {
              setSection('chat')
              fileInputRef.current?.click()
            }}
          >
            <MessageSquarePlus className="h-4 w-4 text-emerald-700" />
            Upload New Document
          </Button>
        </div>

        <nav className="space-y-0.5 border-b border-neutral-200 px-2.5 pb-3">
          {(
            [
              ['chat', 'Document Assistant', MessageSquarePlus],
              ['workspace', 'Document Preview', FolderOpen],
              ['research', 'Research Laboratory', BarChart3],
              ['settings', 'Policy Settings', Settings],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              type="button"
              onClick={() => handleSwitchSection(id)}
              className={cn(
                'flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition-colors',
                section === id
                  ? 'bg-emerald-50 text-emerald-950 ring-1 ring-emerald-200/80'
                  : 'text-neutral-600 hover:bg-neutral-100 hover:text-neutral-900',
              )}
            >
              <Icon
                className={cn('h-4 w-4', section === id ? 'text-emerald-700' : 'text-neutral-500')}
              />
              {label}
            </button>
          ))}
        </nav>

        <div className="flex items-center justify-between px-4 pt-3 pb-1.5">
          <span className="text-[11px] font-medium uppercase tracking-wider text-neutral-400">
            Recent Documents
          </span>
          <span className="font-mono text-[10px] text-neutral-400">
            {documents.length} {documents.length === 1 ? 'document' : 'documents'}
          </span>
        </div>

        <div className="flex-1 space-y-1 overflow-y-auto px-2.5 pb-4">
          {documents.map((doc) => {
            const isActive = doc.id === selectedDocId
            const pageLabel = doc.page_count === 1 ? '1 page' : `${doc.page_count} pages`
            return (
              <div
                key={doc.id}
                onClick={() => {
                  handleSelectDoc(doc.id)
                  if (section === 'research' || section === 'settings') setSection('chat')
                }}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') handleSelectDoc(doc.id)
                }}
                className={cn(
                  'group flex cursor-pointer items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-xs transition-colors',
                  isActive
                    ? 'bg-emerald-50/90 text-emerald-950 ring-1 ring-emerald-200'
                    : 'text-neutral-700 hover:bg-neutral-100',
                )}
              >
                <div className="flex min-w-0 items-center gap-2">
                  {doc.source_type === 'upload_pdf' ? (
                    <FileText className="h-3.5 w-3.5 shrink-0 text-neutral-500" />
                  ) : (
                    <FileImage className="h-3.5 w-3.5 shrink-0 text-neutral-500" />
                  )}
                  <div className="min-w-0">
                    <p className="truncate font-medium" title={doc.filename}>
                      {doc.filename}
                    </p>
                    <p className="font-mono text-[10px] text-neutral-500">
                      {pageLabel} ·{' '}
                      {doc.status === 'ready'
                        ? `${doc.ocr_line_count} text lines`
                        : doc.status === 'failed'
                          ? 'Processing Failed'
                          : 'Extracting Text...'}
                    </p>
                  </div>
                </div>

                {doc.source_type !== 'funsd_sample' && (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation()
                      void handleDelete(doc.id)
                    }}
                    className="text-neutral-400 opacity-0 hover:text-rose-600 group-hover:opacity-100"
                    title="Delete document"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            )
          })}
        </div>

        <div className="border-t border-neutral-200 px-4 py-3 text-[11px] text-neutral-500">
          {health ? (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-emerald-500" />
              Local Inference Ready ({health.database_backend})
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 text-rose-600">
              <span className="h-2 w-2 rounded-full bg-rose-500" />
              Backend Server Offline
            </span>
          )}
        </div>
      </aside>

      {/* Hidden Shared Upload Input */}
      <input
        ref={fileInputRef}
        type="file"
        accept=".pdf,.png,.jpg,.jpeg,.webp,.tif,.tiff"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) void handleUpload(f)
          e.target.value = ''
        }}
      />

      {/* Main Stage */}
      <main className="flex min-w-0 flex-1 overflow-hidden">
        {section === 'chat' && (
          <div className="flex min-w-0 flex-1 overflow-hidden">
            <div className="flex min-w-0 flex-1 flex-col bg-white">
              {/* Calm Top Document Strip */}
              <div className="flex h-13 shrink-0 items-center justify-between border-b border-neutral-200 px-5">
                <div className="flex min-w-0 items-center gap-2.5">
                  {selectedDoc ? (
                    <>
                      <span className="truncate text-sm font-medium text-neutral-900">
                        {selectedDoc.filename}
                      </span>
                      {selectedDoc.status === 'ready' ? (
                        <Badge variant="answer">
                          <CheckCircle2 className="h-3 w-3" />
                          {selectedDoc.page_count === 1
                            ? '1 page'
                            : `${selectedDoc.page_count} pages`}{' '}
                          · Text Recognition Confidence:{' '}
                          {formatPercent(selectedDoc.mean_ocr_confidence, 1)}
                        </Badge>
                      ) : selectedDoc.status === 'failed' ? (
                        <Badge variant="abstain">
                          <AlertCircle className="h-3 w-3" />
                          Processing Failed
                        </Badge>
                      ) : (
                        <Badge variant="review">
                          <Loader2 className="h-3 w-3 animate-spin" />
                          Extracting Text...
                        </Badge>
                      )}
                    </>
                  ) : (
                    <span className="text-sm text-neutral-500">
                      Select an existing document or upload a Portable Document Format (PDF) or image
                    </span>
                  )}
                </div>

                {selectedDoc && (
                  <div className="flex shrink-0 items-center gap-2">
                    {selectedDoc.page_count > 1 && (
                      <div className="hidden sm:flex items-center rounded-lg border border-neutral-200 bg-neutral-50 p-0.5 text-[11px]">
                        <button
                          type="button"
                          onClick={() => setSearchAllPages(true)}
                          className={`rounded-md px-2 py-1 font-medium transition-colors ${
                            searchAllPages
                              ? 'bg-white text-neutral-900 shadow-2xs'
                              : 'text-neutral-500 hover:text-neutral-800'
                          }`}
                        >
                          All Pages (1–{selectedDoc.page_count})
                        </button>
                        <button
                          type="button"
                          onClick={() => setSearchAllPages(false)}
                          className={`rounded-md px-2 py-1 font-medium transition-colors ${
                            !searchAllPages
                              ? 'bg-white text-neutral-900 shadow-2xs'
                              : 'text-neutral-500 hover:text-neutral-800'
                          }`}
                        >
                          Page {pageNumber} Only
                        </button>
                      </div>
                    )}

                    {chronologicalHistory.length > 0 && (
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        onClick={() => void handleClearChat()}
                        title="Clear conversation history for this document"
                      >
                        Clear Chat
                      </Button>
                    )}

                    <Button
                      type="button"
                      variant={showDrawer ? 'secondary' : 'outline'}
                      size="sm"
                      onClick={() => setShowDrawer((p) => !p)}
                    >
                      {showDrawer ? (
                        <>
                          <PanelRightClose className="h-3.5 w-3.5" />
                          Hide Preview
                        </>
                      ) : (
                        <>
                          <PanelRightOpen className="h-3.5 w-3.5" />
                          Document &amp; Evidence
                        </>
                      )}
                    </Button>
                  </div>
                )}
              </div>

              {/* Message Thread */}
              <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
                <div className="mx-auto max-w-3xl space-y-6">
                  {selectedDoc?.status === 'failed' && (
                    <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
                      Document processing failed: {selectedDoc.error_message ?? 'Unknown error'}
                    </div>
                  )}

                  {chronologicalHistory.length === 0 ? (
                    <div className="py-8">
                      <div className="mx-auto mb-4 flex h-11 w-11 items-center justify-center rounded-2xl border border-emerald-200 bg-emerald-50 text-emerald-700">
                        <ShieldCheck className="h-5 w-5" />
                      </div>
                      <h1 className="text-center text-xl font-semibold tracking-tight text-neutral-900">
                        Understand Complex &amp; Noisy Documents Safely
                      </h1>
                      <p className="mx-auto mt-2 max-w-xl text-center text-sm text-neutral-600">
                        Standard document models often guess confidently even when scanned words
                        are incomplete or requested information does not exist. TrustDoc repairs
                        broken text fragments, verifies evidence, and tells you when to trust an
                        answer.
                      </p>

                      <div className="mt-6 grid gap-3 sm:grid-cols-3">
                        <div className="rounded-xl border border-neutral-200 bg-neutral-50/50 p-3.5">
                          <p className="text-xs font-semibold text-neutral-900">
                            1. Repairs Incomplete Text
                          </p>
                          <p className="mt-1 text-xs leading-relaxed text-neutral-600">
                            Reconstructs fragmented dates, split hyphenated numbers, and noisy
                            scanned labels before reasoning.
                          </p>
                        </div>
                        <div className="rounded-xl border border-neutral-200 bg-neutral-50/50 p-3.5">
                          <p className="text-xs font-semibold text-neutral-900">
                            2. Verifies Visual Evidence
                          </p>
                          <p className="mt-1 text-xs leading-relaxed text-neutral-600">
                            Checks spatial form alignment and language entailment against nearby
                            context on the source page.
                          </p>
                        </div>
                        <div className="rounded-xl border border-neutral-200 bg-neutral-50/50 p-3.5">
                          <p className="text-xs font-semibold text-neutral-900">
                            3. Knows When to Abstain
                          </p>
                          <p className="mt-1 text-xs leading-relaxed text-neutral-600">
                            Calibrates reliability separately from raw confidence to prevent
                            hallucinations on missing fields.
                          </p>
                        </div>
                      </div>

                      {isDocReady && (
                        <div className="mt-6 text-center">
                          <p className="mb-2.5 text-xs font-medium text-neutral-500">
                            Try asking a question or testing an unanswerable field on{' '}
                            {selectedDoc?.filename}:
                          </p>
                          <div className="flex flex-wrap justify-center gap-2">
                            {prompts.map((prompt) => (
                              <button
                                key={prompt}
                                type="button"
                                onClick={() => void handleAsk(prompt)}
                                className="rounded-xl border border-neutral-200 bg-white px-3.5 py-2 text-xs font-medium text-neutral-700 transition-colors hover:border-emerald-300 hover:bg-emerald-50/60"
                              >
                                {prompt}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  ) : (
                    chronologicalHistory.map((item) => (
                      <ChatMessageCard
                        key={item.query_id}
                        item={item}
                        isSelected={activeQa?.query_id === item.query_id}
                        onInspectEvidence={(qaItem) => {
                          setPageNumber(qaItem.page_number)
                          setActiveQa(qaItem)
                          setShowDrawer(true)
                        }}
                      />
                    ))
                  )}

                  {asking && (
                    <div className="flex items-center gap-2.5 text-xs text-neutral-600">
                      <Loader2 className="h-4 w-4 animate-spin text-emerald-700" />
                      Reconstructing document text, extracting answer, and verifying supporting
                      evidence...
                    </div>
                  )}
                </div>
              </div>

              {/* Clean Input Composer */}
              <div className="shrink-0 border-t border-neutral-100 bg-white px-4 py-4 sm:px-6">
                <div className="mx-auto max-w-3xl">
                  {(uploadError || qaError) && (
                    <div className="mb-2.5 flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
                      <AlertCircle className="h-3.5 w-3.5 shrink-0" />
                      <span>{uploadError || qaError}</span>
                    </div>
                  )}

                  <form
                    onSubmit={(e) => {
                      e.preventDefault()
                      void handleAsk(questionInput)
                    }}
                    className="flex items-center gap-2 rounded-2xl border border-neutral-200 bg-white p-2 focus-within:border-emerald-500"
                  >
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      disabled={uploading}
                      onClick={() => fileInputRef.current?.click()}
                      title="Attach Portable Document Format or image file"
                    >
                      {uploading ? (
                        <Loader2 className="h-4 w-4 animate-spin text-emerald-700" />
                      ) : (
                        <Paperclip className="h-4 w-4" />
                      )}
                    </Button>

                    <input
                      type="text"
                      value={questionInput}
                      onChange={(e) => setQuestionInput(e.target.value)}
                      disabled={!isDocReady || asking}
                      placeholder={
                        isDocReady
                          ? 'Ask a question, request a document summary, or test missing information...'
                          : 'Upload a document or wait for text extraction to finish...'
                      }
                      className="flex-1 bg-transparent px-1 text-sm text-neutral-900 placeholder:text-neutral-400 focus:outline-none disabled:text-neutral-400"
                    />

                    <Button
                      type="submit"
                      size="sm"
                      disabled={!isDocReady || asking || !questionInput.trim()}
                      className="rounded-xl"
                    >
                      <Send className="h-3.5 w-3.5" />
                      Send
                    </Button>
                  </form>

                  <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 px-1 text-[11px] text-neutral-500">
                    <span>
                      Supports Portable Document Format (up to 20 pages), PNG, JPEG, and TIFF files
                      locally
                    </span>
                    <span className="font-mono">
                      Abstain below {Math.round(tauLow * 100)}% · Verified answer at{' '}
                      {Math.round(tauHigh * 100)}% or higher
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* Slide-Over / Docked Evidence & Document Preview Drawer */}
            {showDrawer && (
              <div className="fixed inset-y-0 right-0 z-40 w-full max-w-[540px] border-l border-neutral-200 bg-white shadow-xl lg:static lg:z-auto lg:w-[460px] lg:shrink-0 lg:shadow-none xl:w-[540px]">
                <DocumentCanvas
                  pageOcr={pageOcr}
                  pageNumber={pageNumber}
                  totalPages={selectedDoc?.page_count ?? 1}
                  activeQa={activeQa}
                  loading={loadingPage}
                  defaultShowBoxes={defaultOcrBoxes}
                  onPageChange={(p) => setPageNumber(p)}
                  onClose={() => setShowDrawer(false)}
                />
              </div>
            )}
          </div>
        )}

        {section === 'workspace' && (
          <div className="flex-1 overflow-hidden">
            <DocumentCanvas
              pageOcr={pageOcr}
              pageNumber={pageNumber}
              totalPages={selectedDoc?.page_count ?? 1}
              activeQa={activeQa}
              loading={loadingPage}
              defaultShowBoxes={defaultOcrBoxes}
              onPageChange={(p) => setPageNumber(p)}
            />
          </div>
        )}

        {section === 'research' && (
          <div className="flex-1 overflow-y-auto bg-white">
            <EvaluationDashboard overview={overview} loading={loadingOverview} />
          </div>
        )}

        {section === 'settings' && (
          <div className="mx-auto max-w-2xl flex-1 space-y-6 overflow-y-auto p-8">
            <div>
              <h2 className="text-lg font-semibold text-neutral-900">
                Policy Settings &amp; Reliability Thresholds
              </h2>
              <p className="text-xs text-neutral-500">
                Adjust how strictly TrustDoc separates verified answers from human verification
                and abstention.
              </p>
            </div>

            <Card>
              <CardHeader>
                <CardTitle>Three-Way Selective Answering Thresholds</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4 text-xs">
                <div className="space-y-1.5">
                  <div className="flex justify-between">
                    <span className="font-medium text-neutral-700">
                      Abstention Cutoff Threshold
                    </span>
                    <span className="font-mono font-semibold">{Math.round(tauLow * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={0.6}
                    step={0.05}
                    value={tauLow}
                    onChange={(e) => {
                      const v = Number(e.target.value)
                      setTauLow(v)
                      if (tauHigh <= v) setTauHigh(Math.min(0.95, Number((v + 0.05).toFixed(2))))
                    }}
                    className="w-full accent-emerald-700"
                  />
                  <p className="text-neutral-500">
                    Predictions with calibrated reliability below {Math.round(tauLow * 100)}%
                    automatically abstain rather than risking hallucination.
                  </p>
                </div>

                <div className="space-y-1.5 border-t border-neutral-100 pt-3">
                  <div className="flex justify-between">
                    <span className="font-medium text-neutral-700">
                      Verified Auto-Answer Threshold
                    </span>
                    <span className="font-mono font-semibold">{Math.round(tauHigh * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0.4}
                    max={0.9}
                    step={0.05}
                    value={tauHigh}
                    onChange={(e) => {
                      const v = Number(e.target.value)
                      setTauHigh(v)
                      if (tauLow >= v) setTauLow(Math.max(0.05, Number((v - 0.05).toFixed(2))))
                    }}
                    className="w-full accent-emerald-700"
                  />
                  <p className="text-neutral-500">
                    Reliability scores between {Math.round(tauLow * 100)}% and{' '}
                    {Math.round(tauHigh * 100)}% are flagged for human verification.
                  </p>
                </div>

                <div className="flex items-center justify-between border-t border-neutral-100 pt-3">
                  <span className="font-medium text-neutral-700">
                    Show recognized text region boxes by default in Document Preview
                  </span>
                  <input
                    type="checkbox"
                    checked={defaultOcrBoxes}
                    onChange={(e) => setDefaultOcrBoxes(e.target.checked)}
                    className="h-4 w-4 accent-emerald-700"
                  />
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
