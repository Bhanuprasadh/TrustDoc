import type {
  DocumentDetailResponse,
  DocumentPageOCRResponse,
  DocumentSummary,
  ExperimentOverviewResponse,
  HealthResponse,
  QARequest,
  QAResponse,
} from '@/types/api'

const API_BASE = import.meta.env.VITE_API_BASE ?? ''

interface JsonRequestOptions extends RequestInit {
  timeoutMs?: number
}

async function requestJson<T>(url: string, init?: JsonRequestOptions): Promise<T> {
  const { timeoutMs = 20_000, ...fetchInit } = init ?? {}
  const controller = new AbortController()
  const timer = window.setTimeout(() => controller.abort(), timeoutMs)

  let response: Response
  try {
    response = await fetch(`${API_BASE}${url}`, {
      ...fetchInit,
      signal: controller.signal,
    })
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error('Request timed out while waiting for the TrustDoc backend server.')
    }
    throw err
  } finally {
    window.clearTimeout(timer)
  }

  if (!response.ok) {
    let detail = `HTTP ${response.status}`
    try {
      const payload = (await response.json()) as { detail?: string }
      if (payload.detail) detail = payload.detail
    } catch {
      // Keep default status text when body is empty/non-JSON
    }
    throw new Error(detail)
  }
  if (response.status === 204) {
    return undefined as T
  }
  return (await response.json()) as T
}

export const trustdocApi = {
  getHealth: (): Promise<HealthResponse> =>
    requestJson<HealthResponse>('/api/health', { timeoutMs: 8_000 }),

  listDocuments: (): Promise<DocumentSummary[]> =>
    requestJson<DocumentSummary[]>('/api/documents', { timeoutMs: 10_000 }),

  uploadDocument: (file: File): Promise<DocumentSummary> => {
    const formData = new FormData()
    formData.append('file', file)
    return requestJson<DocumentSummary>('/api/documents/upload', {
      method: 'POST',
      body: formData,
      timeoutMs: 120_000,
    })
  },

  getDocumentDetail: (docId: string): Promise<DocumentDetailResponse> =>
    requestJson<DocumentDetailResponse>(`/api/documents/${docId}`),

  deleteDocument: (docId: string): Promise<void> =>
    requestJson<void>(`/api/documents/${docId}`, { method: 'DELETE' }),

  getPageOCR: (docId: string, pageNumber: number): Promise<DocumentPageOCRResponse> =>
    requestJson<DocumentPageOCRResponse>(`/api/documents/${docId}/pages/${pageNumber}`),

  pageImageUrl: (imageUrl: string): string => `${API_BASE}${imageUrl}`,

  askQuestion: (docId: string, payload: QARequest): Promise<QAResponse> =>
    requestJson<QAResponse>(`/api/documents/${docId}/qa`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      timeoutMs: 60_000,
    }),

  clearQaHistory: (docId: string): Promise<void> =>
    requestJson<void>(`/api/documents/${docId}/qa`, { method: 'DELETE' }),

  getExperimentsOverview: (): Promise<ExperimentOverviewResponse> =>
    requestJson<ExperimentOverviewResponse>('/api/experiments/overview'),
}
