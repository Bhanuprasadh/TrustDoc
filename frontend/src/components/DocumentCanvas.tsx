import * as React from 'react'
import {
  ChevronLeft,
  ChevronRight,
  Eye,
  EyeOff,
  ScanText,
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
  onPageChange: (page: number) => void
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
  onPageChange,
}: DocumentCanvasProps) {
  const [zoom, setZoom] = React.useState(1.0)
  const [showOcrBoxes, setShowOcrBoxes] = React.useState(true)
  const [hoveredLine, setHoveredLine] = React.useState<OCRLine | null>(null)

  const quality = pageOcr?.quality
  const anchorBox = activeQa?.page_number === pageNumber ? activeQa.anchor_box : null
  const answerBox = activeQa?.page_number === pageNumber ? activeQa.answer_box : null

  const answerColor =
    activeQa?.decision === 'ANSWER'
      ? { stroke: '#059669', fill: 'rgba(16, 185, 129, 0.16)', tagBg: '#059669' }
      : activeQa?.decision === 'REVIEW'
        ? { stroke: '#d97706', fill: 'rgba(245, 158, 11, 0.18)', tagBg: '#d97706' }
        : { stroke: '#e11d48', fill: 'rgba(244, 63, 94, 0.15)', tagBg: '#e11d48' }

  return (
    <section className="flex h-full min-w-0 flex-col bg-slate-100/70">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-white px-4 py-2.5">
        <div className="flex items-center gap-2">
          <div className="flex items-center rounded-lg border border-slate-200 bg-slate-50 p-0.5">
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
            <span className="px-2 font-mono text-xs text-slate-700">
              Page {pageNumber} / {Math.max(1, totalPages)}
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

          <Button
            type="button"
            variant={showOcrBoxes ? 'secondary' : 'outline'}
            size="sm"
            onClick={() => setShowOcrBoxes((prev) => !prev)}
            className="h-8 text-xs"
          >
            {showOcrBoxes ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            OCR Boxes
          </Button>
        </div>

        <div className="flex items-center gap-3">
          {quality && (
            <div className="hidden xl:flex items-center gap-2 font-mono text-[11px] text-slate-600">
              <Badge variant="outline" className="font-mono text-[11px]">
                OCR Conf {formatPercent(quality.mean_ocr_confidence, 1)}
              </Badge>
              <Badge
                variant={quality.low_conf_ratio > 0.12 ? 'review' : 'outline'}
                className="font-mono text-[11px]"
              >
                Low-Conf {formatPercent(quality.low_conf_ratio, 1)}
              </Badge>
              <Badge variant="outline" className="font-mono text-[11px]">
                Sharpness {quality.laplacian_variance.toFixed(0)}
              </Badge>
            </div>
          )}

          <div className="flex items-center rounded-lg border border-slate-200 bg-slate-50 p-0.5">
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="h-7 w-7"
              onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.15).toFixed(2))))}
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </Button>
            <button
              type="button"
              onClick={() => setZoom(1.0)}
              className="px-2 font-mono text-xs text-slate-700 hover:text-slate-950"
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
        </div>
      </div>

      {/* Hover / Active Legend Bar */}
      <div className="flex min-h-8 items-center justify-between border-b border-slate-200/80 bg-slate-50 px-4 py-1 text-[11px] text-slate-600">
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs border border-sky-500 bg-sky-400/20" />
            OCR Line
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs border border-dashed border-amber-500 bg-amber-400/20" />
            Low-Conf (&lt;70%)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs border-2 border-indigo-600 bg-indigo-500/20" />
            Question Anchor
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs border-2 border-emerald-600 bg-emerald-500/20" />
            Evidence Match
          </span>
        </div>

        <div className="max-w-md truncate font-mono text-[11px] text-slate-700">
          {hoveredLine ? (
            <span>
              &ldquo;{hoveredLine.text}&rdquo; ({formatPercent(hoveredLine.confidence, 1)})
            </span>
          ) : (
            <span>Hover any box to inspect OCR text &amp; confidence</span>
          )}
        </div>
      </div>

      {/* Scrollable Page Canvas */}
      <div className="flex-1 overflow-auto p-6">
        {loading || !pageOcr ? (
          <div className="flex h-full items-center justify-center">
            <div className="flex flex-col items-center gap-2 text-center text-slate-500">
              <ScanText className="h-8 w-8 text-slate-400" />
              <p className="text-sm font-medium">
                {loading ? 'Loading document page and OCR regions...' : 'Select a ready document to inspect'}
              </p>
            </div>
          </div>
        ) : (
          <div className="mx-auto flex justify-center">
            <div
              className="relative overflow-hidden rounded-lg border border-slate-300 bg-white shadow-md"
              style={{
                width: `${Math.round(pageOcr.width * zoom)}px`,
                height: `${Math.round(pageOcr.height * zoom)}px`,
              }}
            >
              <img
                src={trustdocApi.pageImageUrl(pageOcr.image_url)}
                alt={`Page ${pageNumber}`}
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
                            ? 'rgba(37, 99, 235, 0.16)'
                            : isLow
                              ? 'rgba(245, 158, 11, 0.12)'
                              : 'rgba(14, 165, 233, 0.05)'
                        }
                        stroke={isHovered ? '#2563eb' : isLow ? '#d97706' : '#0284c7'}
                        strokeWidth={isHovered ? 2.5 : 1.1}
                        strokeDasharray={isLow ? '4 2' : undefined}
                        className="cursor-pointer transition-opacity"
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
                      fill="rgba(37, 99, 235, 0.14)"
                      stroke="#2563eb"
                      strokeWidth={3}
                      rx={3}
                    />
                    <rect
                      x={anchorBox.x1}
                      y={Math.max(0, anchorBox.y1 - 18)}
                      width={86}
                      height={16}
                      fill="#2563eb"
                      rx={3}
                    />
                    <text
                      x={anchorBox.x1 + 5}
                      y={Math.max(12, anchorBox.y1 - 6)}
                      fill="#ffffff"
                      fontSize={10}
                      fontWeight={600}
                    >
                      Question Key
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
                      width={96}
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
                      {activeQa?.decision === 'ABSTAIN' ? 'Rejected Span' : 'Evidence Span'}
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
