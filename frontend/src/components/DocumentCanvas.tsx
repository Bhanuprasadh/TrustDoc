import * as React from 'react'
import {
  AlignLeft,
  ChevronLeft,
  ChevronRight,
  Eye,
  EyeOff,
  ScanText,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'

import { trustdocApi } from '@/api/client'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { formatPercent } from '@/lib/utils'
import type {
  BoundingBox,
  DocumentPageOCRResponse,
  OCRLine,
  QAResponse,
} from '@/types/api'

interface DocumentCanvasProps {
  pageOcr: DocumentPageOCRResponse | null
  pageNumber: number
  totalPages: number
  activeQa: QAResponse | null
  loading: boolean
  defaultShowBoxes?: boolean
  onPageChange: (page: number) => void
  onClose?: () => void
}

function boxContains(a: BoundingBox | null | undefined, b: BoundingBox): boolean {
  if (!a) return false
  return Math.abs(a.x1 - b.x1) <= 2 && Math.abs(a.y1 - b.y1) <= 2
}

export function DocumentCanvas({
  pageOcr,
  pageNumber,
  totalPages,
  activeQa,
  loading,
  defaultShowBoxes = true,
  onPageChange,
  onClose,
}: DocumentCanvasProps) {
  const [zoom, setZoom] = React.useState(0.9)
  const [showOcrBoxes, setShowOcrBoxes] = React.useState(defaultShowBoxes)
  const [viewMode, setViewMode] = React.useState<'visual' | 'text'>('visual')
  const [hoveredLine, setHoveredLine] = React.useState<OCRLine | null>(null)

  const quality = pageOcr?.quality
  const anchorBox = activeQa?.page_number === pageNumber ? activeQa.anchor_box : null
  const answerBox = activeQa?.page_number === pageNumber ? activeQa.answer_box : null
  const keyValuePairs = pageOcr?.key_value_pairs ?? []

  const answerColor =
    activeQa?.decision === 'ANSWER'
      ? { stroke: '#15803d', fill: 'rgba(22, 163, 74, 0.14)', tagBg: '#15803d' }
      : activeQa?.decision === 'REVIEW'
        ? { stroke: '#b45309', fill: 'rgba(217, 119, 6, 0.14)', tagBg: '#b45309' }
        : { stroke: '#be123c', fill: 'rgba(225, 29, 72, 0.12)', tagBg: '#be123c' }

  return (
    <section className="flex h-full min-w-0 flex-col bg-neutral-50">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-200 bg-white px-4 py-2.5">
        <div className="flex items-center gap-2">
          <div className="flex items-center rounded-lg border border-neutral-200 bg-neutral-50 p-0.5">
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="h-7 w-7"
              disabled={pageNumber <= 1}
              onClick={() => onPageChange(pageNumber - 1)}
            >
              <ChevronLeft className="h-4 w-4" />
            </Button>
            <span className="px-2 font-mono text-xs text-neutral-700">
              Page {pageNumber} of {Math.max(1, totalPages)}
            </span>
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="h-7 w-7"
              disabled={pageNumber >= totalPages}
              onClick={() => onPageChange(pageNumber + 1)}
            >
              <ChevronRight className="h-4 w-4" />
            </Button>
          </div>

          <div className="flex items-center rounded-lg border border-neutral-200 bg-neutral-50 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setViewMode('visual')}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-1 font-medium transition-colors ${
                viewMode === 'visual'
                  ? 'bg-white text-neutral-900 shadow-2xs'
                  : 'text-neutral-500 hover:text-neutral-800'
              }`}
            >
              <Eye className="h-3.5 w-3.5" />
              Visual Page
            </button>
            <button
              type="button"
              onClick={() => setViewMode('text')}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-1 font-medium transition-colors ${
                viewMode === 'text'
                  ? 'bg-white text-neutral-900 shadow-2xs'
                  : 'text-neutral-500 hover:text-neutral-800'
              }`}
            >
              <AlignLeft className="h-3.5 w-3.5" />
              Extracted Text
            </button>
          </div>

          {viewMode === 'visual' && (
            <Button
              type="button"
              variant={showOcrBoxes ? 'secondary' : 'outline'}
              size="sm"
              onClick={() => setShowOcrBoxes((prev) => !prev)}
              className="h-8 text-xs"
            >
              {showOcrBoxes ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
              Text Region Boxes
            </Button>
          )}
        </div>

        <div className="flex items-center gap-2">
          {quality && (
            <Badge variant="outline" className="hidden sm:inline-flex font-mono text-[11px]">
              Confidence: {formatPercent(quality.mean_ocr_confidence, 1)}
            </Badge>
          )}

          {viewMode === 'visual' && (
            <div className="flex items-center rounded-lg border border-neutral-200 bg-neutral-50 p-0.5">
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="h-7 w-7"
                onClick={() => setZoom((z) => Math.max(0.45, Number((z - 0.15).toFixed(2))))}
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </Button>
              <button
                type="button"
                onClick={() => setZoom(0.9)}
                className="px-2 font-mono text-xs text-neutral-700 hover:text-neutral-950"
              >
                {Math.round(zoom * 100)}%
              </button>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="h-7 w-7"
                onClick={() => setZoom((z) => Math.min(2.0, Number((z + 0.15).toFixed(2))))}
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </Button>
            </div>
          )}

          {onClose && (
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="h-7 w-7"
              onClick={onClose}
              title="Close Document Preview"
            >
              <X className="h-4 w-4" />
            </Button>
          )}
        </div>
      </div>

      {/* Hover / Legend Strip */}
      <div className="flex min-h-8 items-center justify-between border-b border-neutral-200 bg-white px-4 py-1 text-[11px] text-neutral-600">
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs border border-neutral-400 bg-neutral-200/50" />
            Recognized Text Line
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs border-2 border-neutral-800 bg-neutral-700/10" />
            Question Anchor
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs border-2 border-emerald-700 bg-emerald-500/20" />
            Evidence Region
          </span>
        </div>

        <div className="max-w-[260px] truncate font-mono text-[11px] text-neutral-700">
          {hoveredLine
            ? `"${hoveredLine.text}" (Confidence: ${formatPercent(hoveredLine.confidence, 1)})`
            : 'Hover any region to inspect extracted text'}
        </div>
      </div>

      {/* Scrollable Page Canvas */}
      <div className="flex-1 overflow-auto p-5">
        {loading || !pageOcr ? (
          <div className="flex h-full items-center justify-center">
            <div className="flex flex-col items-center gap-2 text-center text-neutral-500">
              <ScanText className="h-7 w-7 text-neutral-400" />
              <p className="text-xs font-medium">
                {loading
                  ? 'Loading document page and text regions...'
                  : 'Select a document to preview'}
              </p>
            </div>
          </div>
        ) : viewMode === 'text' ? (
          <div className="mx-auto max-w-2xl space-y-5">
            {keyValuePairs.length > 0 && (
              <div className="rounded-xl border border-neutral-200 bg-white p-4">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-neutral-500">
                  Extracted Key-Value Fields ({keyValuePairs.length})
                </h3>
                <div className="mt-3 divide-y divide-neutral-100 text-xs">
                  {keyValuePairs.map((pair, idx) => (
                    <div key={idx} className="flex flex-col gap-0.5 py-2 sm:flex-row sm:gap-3">
                      <span className="w-44 shrink-0 font-semibold text-neutral-800">
                        {pair.key}
                      </span>
                      <span className="text-neutral-700">{pair.value}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="rounded-xl border border-neutral-200 bg-white p-4">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-neutral-500">
                Reading-Order Extracted Text ({pageOcr.lines.length} regions)
              </h3>
              <div className="mt-3 space-y-1.5">
                {pageOcr.lines.map((line, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => {
                      setHoveredLine(line)
                      setViewMode('visual')
                    }}
                    className="flex w-full items-start justify-between gap-3 rounded-lg border border-neutral-100 bg-neutral-50/60 px-3 py-2 text-left text-xs transition-colors hover:border-emerald-300 hover:bg-emerald-50/40"
                  >
                    <span className="text-neutral-800">{line.text}</span>
                    <span className="shrink-0 font-mono text-[10px] text-neutral-500">
                      {formatPercent(line.confidence, 0)}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="mx-auto flex justify-center">
            <div
              className="relative overflow-hidden rounded-lg border border-neutral-200 bg-white shadow-xs"
              style={{
                width: `${Math.round(pageOcr.width * zoom)}px`,
                height: `${Math.round(pageOcr.height * zoom)}px`,
              }}
            >
              <img
                src={trustdocApi.pageImageUrl(pageOcr.image_url)}
                alt={`Document Page ${pageNumber}`}
                className="block h-full w-full select-none object-contain"
                draggable={false}
              />

              <svg
                viewBox={`0 0 ${pageOcr.width} ${pageOcr.height}`}
                className="absolute inset-0 h-full w-full"
              >
                {showOcrBoxes &&
                  pageOcr.lines.map((line, idx) => {
                    const isLow = line.confidence < 0.7
                    const isHovered = hoveredLine === line
                    const isSpecial =
                      boxContains(anchorBox, line.box) || boxContains(answerBox, line.box)
                    if (isSpecial && !isHovered) return null
                    return (
                      <rect
                        key={`${idx}-${line.box.x1}-${line.box.y1}`}
                        x={line.box.x1}
                        y={line.box.y1}
                        width={line.box.x2 - line.box.x1}
                        height={line.box.y2 - line.box.y1}
                        fill={
                          isHovered
                            ? 'rgba(22, 163, 74, 0.14)'
                            : isLow
                              ? 'rgba(217, 119, 6, 0.10)'
                              : 'rgba(100, 116, 139, 0.04)'
                        }
                        stroke={isHovered ? '#15803d' : isLow ? '#d97706' : '#94a3b8'}
                        strokeWidth={isHovered ? 2.5 : 1}
                        strokeDasharray={isLow ? '4 2' : undefined}
                        className="cursor-pointer"
                        onMouseEnter={() => setHoveredLine(line)}
                        onMouseLeave={() => setHoveredLine(null)}
                      />
                    )
                  })}

                {anchorBox && (
                  <g>
                    <rect
                      x={anchorBox.x1}
                      y={anchorBox.y1}
                      width={anchorBox.x2 - anchorBox.x1}
                      height={anchorBox.y2 - anchorBox.y1}
                      fill="rgba(17, 24, 39, 0.08)"
                      stroke="#1f2937"
                      strokeWidth={3}
                      rx={3}
                    />
                    <rect
                      x={anchorBox.x1}
                      y={Math.max(0, anchorBox.y1 - 18)}
                      width={96}
                      height={16}
                      fill="#1f2937"
                      rx={3}
                    />
                    <text
                      x={anchorBox.x1 + 5}
                      y={Math.max(12, anchorBox.y1 - 6)}
                      fill="#ffffff"
                      fontSize={10}
                      fontWeight={600}
                    >
                      Question Anchor
                    </text>
                  </g>
                )}

                {answerBox && (
                  <g>
                    <rect
                      x={answerBox.x1}
                      y={answerBox.y1}
                      width={answerBox.x2 - answerBox.x1}
                      height={answerBox.y2 - answerBox.y1}
                      fill={answerColor.fill}
                      stroke={answerColor.stroke}
                      strokeWidth={3.5}
                      rx={3}
                    />
                    <rect
                      x={answerBox.x1}
                      y={Math.max(0, answerBox.y1 - 18)}
                      width={102}
                      height={16}
                      fill={answerColor.tagBg}
                      rx={3}
                    />
                    <text
                      x={answerBox.x1 + 5}
                      y={Math.max(12, answerBox.y1 - 6)}
                      fill="#ffffff"
                      fontSize={10}
                      fontWeight={600}
                    >
                      {activeQa?.decision === 'ABSTAIN' ? 'Rejected Region' : 'Evidence Region'}
                    </text>
                  </g>
                )}
              </svg>
            </div>
          </div>
        )}
      </div>
    </section>
  )
}
