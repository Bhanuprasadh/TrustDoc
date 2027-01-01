import * as React from 'react'
import {
  AlertCircle,
  CheckCircle2,
  FileImage,
  FileText,
  Loader2,
  Trash2,
  UploadCloud,
} from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { cn, formatPercent } from '@/lib/utils'
import type { DocumentSummary } from '@/types/api'

interface DocumentSidebarProps {
  documents: DocumentSummary[]
  selectedId: string | null
  uploading: boolean
  uploadError: string | null
  onSelect: (docId: string) => void
  onUpload: (file: File) => void
  onDelete: (docId: string) => void
}

export function DocumentSidebar({
  documents,
  selectedId,
  uploading,
  uploadError,
  onSelect,
  onUpload,
  onDelete,
}: DocumentSidebarProps) {
  const inputRef = React.useRef<HTMLInputElement | null>(null)
  const [dragActive, setDragActive] = React.useState(false)

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return
    onUpload(files[0])
  }

  return (
    <aside className="flex h-full flex-col border-r border-slate-200 bg-white">
      <div className="border-b border-slate-100 p-4">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Document Queue
          </span>
          <Badge variant="outline" className="font-mono text-[11px]">
            {documents.length} docs
          </Badge>
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault()
            setDragActive(true)
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragActive(false)
            handleFiles(e.dataTransfer.files)
          }}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click()
          }}
          className={cn(
            'group cursor-pointer rounded-xl border border-dashed p-3.5 text-center transition-all',
            dragActive
              ? 'border-indigo-500 bg-indigo-50/70'
              : 'border-slate-300 bg-slate-50/70 hover:border-slate-400 hover:bg-slate-100/70',
          )}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".pdf,.png,.jpg,.jpeg,.webp,.tif,.tiff"
            className="hidden"
            onChange={(e) => {
              handleFiles(e.target.files)
              e.target.value = ''
            }}
          />
          <div className="mx-auto mb-1.5 flex h-8 w-8 items-center justify-center rounded-lg bg-white text-slate-700 shadow-xs ring-1 ring-slate-200">
            {uploading ? (
              <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
            ) : (
              <UploadCloud className="h-4 w-4" />
            )}
          </div>
          <p className="text-xs font-medium text-slate-800">
            {uploading ? 'Uploading document...' : 'Drop PDF or scan image'}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500">
            PDF (up to 20 pages), PNG, JPG, TIFF
          </p>
        </div>

        {uploadError && (
          <div className="mt-2.5 flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-2 text-xs text-rose-700">
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>{uploadError}</span>
          </div>
        )}
      </div>

      <div className="flex-1 overflow-y-auto p-2.5 space-y-1.5">
        {documents.map((doc) => {
          const isSelected = doc.id === selectedId
          const isPdf = doc.source_type === 'upload_pdf'
          return (
            <div
              key={doc.id}
              onClick={() => onSelect(doc.id)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') onSelect(doc.id)
              }}
              className={cn(
                'group relative flex cursor-pointer flex-col gap-1.5 rounded-lg border p-2.5 transition-all',
                isSelected
                  ? 'border-slate-900 bg-slate-900/[0.03] shadow-xs'
                  : 'border-transparent hover:border-slate-200 hover:bg-slate-50',
              )}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex min-w-0 items-center gap-2">
                  <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-slate-100 text-slate-600">
                    {isPdf ? (
                      <FileText className="h-3.5 w-3.5" />
                    ) : (
                      <FileImage className="h-3.5 w-3.5" />
                    )}
                  </div>
                  <div className="min-w-0">
                    <p className="truncate text-xs font-medium text-slate-900" title={doc.filename}>
                      {doc.filename}
                    </p>
                    <p className="font-mono text-[10px] text-slate-500">
                      {doc.source_type === 'funsd_sample' ? 'FUNSD Sample' : isPdf ? 'PDF' : 'Image'}{' '}
                      · {doc.page_count}p · {doc.ocr_line_count} lines
                    </p>
                  </div>
                </div>

                {doc.source_type !== 'funsd_sample' && (
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    className="h-6 w-6 opacity-0 group-hover:opacity-100 text-slate-400 hover:text-rose-600"
                    onClick={(e) => {
                      e.stopPropagation()
                      onDelete(doc.id)
                    }}
                    title="Delete document"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </Button>
                )}
              </div>

              <div className="flex items-center justify-between text-[11px]">
                {doc.status === 'ready' ? (
                  <span className="inline-flex items-center gap-1 font-medium text-emerald-700">
                    <CheckCircle2 className="h-3 w-3" />
                    Ready
                  </span>
                ) : doc.status === 'failed' ? (
                  <span
                    className="inline-flex items-center gap-1 font-medium text-rose-700"
                    title={doc.error_message ?? 'Processing failed'}
                  >
                    <AlertCircle className="h-3 w-3" />
                    Failed
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 font-medium text-amber-700">
                    <Loader2 className="h-3 w-3 animate-spin" />
                    {doc.status === 'processing' ? 'Running OCR...' : 'Queued'}
                  </span>
                )}

                {doc.mean_ocr_confidence !== null && (
                  <span className="font-mono text-[10px] text-slate-500">
                    OCR {formatPercent(doc.mean_ocr_confidence, 1)}
                  </span>
                )}
              </div>
            </div>
          )
        })}
      </div>
    </aside>
  )
}
