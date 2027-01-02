export type DecisionOutcome = 'ANSWER' | 'REVIEW' | 'ABSTAIN'
export type DocumentStatus = 'pending' | 'processing' | 'ready' | 'failed'

export interface BoundingBox {
  x1: number
  y1: number
  x2: number
  y2: number
}

export interface OCRLine {
  text: string
  box: BoundingBox
  confidence: number
}

export interface DocumentQualityMetrics {
  width: number
  height: number
  laplacian_variance: number
  mean_intensity: number
  contrast_std: number
  foreground_ratio: number
  ocr_line_count: number
  mean_ocr_confidence: number
  min_ocr_confidence: number
  low_conf_ratio: number
}

export interface VerificationSignals {
  raw_confidence: number
  score_margin_sigmoid: number
  has_answer: number
  question_token_coverage: number
  question_char_similarity: number
  answer_region_match: number
  qa_spatial_proximity: number
  same_row_or_column: number
  nli_entailment: number
  nli_contradiction: number
  nli_support_margin: number
  mean_ocr_confidence: number
  low_conf_ratio: number
  normalized_sharpness: number
}

export interface HealthResponse {
  status: 'ok'
  estimator_loaded: boolean
  tau_low: number
  tau_high: number
  database_backend: string
  device: string
}

export interface DocumentPageSummary {
  page_number: number
  width: number
  height: number
  ocr_line_count: number
  mean_ocr_confidence: number
  low_conf_ratio: number
  laplacian_variance: number
  contrast_std: number
  ocr_runtime_seconds: number
  image_url: string
}

export interface DocumentSummary {
  id: string
  filename: string
  source_type: string
  content_type: string
  status: DocumentStatus
  error_message: string | null
  page_count: number
  created_at: string
  updated_at: string
  mean_ocr_confidence: number | null
  low_conf_ratio: number | null
  ocr_line_count: number
  query_count: number
}

export interface ExtractedKeyValuePair {
  key: string
  value: string
  anchor_box?: BoundingBox | null
  answer_box?: BoundingBox | null
}

export interface DocumentPageOCRResponse {
  document_id: string
  page_number: number
  width: number
  height: number
  lines: OCRLine[]
  quality: DocumentQualityMetrics
  image_url: string
  key_value_pairs?: ExtractedKeyValuePair[]
}

export interface QARequest {
  question: string
  page_number?: number | null
  tau_low?: number
  tau_high?: number
}

export interface QAResponse {
  query_id: string
  document_id: string
  page_number: number
  question: string
  predicted_answer: string
  conversational_reply?: string
  raw_confidence: number
  reliability_score: number
  decision: DecisionOutcome
  tau_low: number
  tau_high: number
  anchor_box: BoundingBox | null
  answer_box: BoundingBox | null
  evidence_premise: string
  signals: VerificationSignals
  reasons: string[]
  quality: DocumentQualityMetrics
  stage_latencies_ms: Record<string, number>
  created_at: string
}

export interface DocumentDetailResponse {
  document: DocumentSummary
  pages: DocumentPageSummary[]
  qa_history: QAResponse[]
}

export interface RiskCoveragePoint {
  coverage: number
  selective_risk: number
  unsupported_rate: number
}

export interface ExperimentOverviewResponse {
  generated_from: string
  ocr_benchmarks: Array<Record<string, unknown>>
  entity_validation: Array<Record<string, unknown>>
  entity_held_out_test: Array<Record<string, unknown>>
  qa_validation: Array<Record<string, unknown>>
  qa_held_out_test: Array<Record<string, unknown>>
  selective_validation_oracle: Array<Record<string, unknown>>
  selective_validation_rapidocr: Array<Record<string, unknown>>
  selective_test_oracle: Array<Record<string, unknown>>
  selective_test_rapidocr: Array<Record<string, unknown>>
  risk_coverage_curves_test_rapidocr: Record<string, RiskCoveragePoint[]>
  risk_coverage_curves_test_oracle: Record<string, RiskCoveragePoint[]>
  policy_3way_test_oracle: Record<string, Record<string, number>>
  policy_3way_test_rapidocr: Record<string, Record<string, number>>
  lora_efficiency: Array<Record<string, unknown>>
  degradation_benchmark: Array<Record<string, unknown>>
  error_analysis_summary: Record<string, unknown>
  conformal_risk_audit?: Array<Record<string, unknown>>
  ood_transfer_metrics?: Record<string, Array<Record<string, unknown>>>
}
