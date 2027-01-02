from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse

from trustdoc.schemas.api import (
    DocumentDetailResponse,
    DocumentPageOCRResponse,
    DocumentSummary,
    ExperimentOverviewResponse,
    HealthResponse,
    QARequest,
    QAResponse,
)
from trustdoc.services import DocumentService, EvaluationService, InferenceService

router = APIRouter(prefix="/api")


def get_document_service(request: Request) -> DocumentService:
    return request.app.state.document_service


def get_inference_service(request: Request) -> InferenceService:
    return request.app.state.inference_service


def get_evaluation_service(request: Request) -> EvaluationService:
    return request.app.state.evaluation_service


DocServiceDep = Annotated[DocumentService, Depends(get_document_service)]
InferenceServiceDep = Annotated[InferenceService, Depends(get_inference_service)]
EvalServiceDep = Annotated[EvaluationService, Depends(get_evaluation_service)]


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(
    request: Request,
    inference_service: InferenceServiceDep,
) -> HealthResponse:
    tau_low, tau_high = inference_service.get_default_thresholds()
    return HealthResponse(
        status="ok",
        estimator_loaded=inference_service.is_estimator_ready(),
        tau_low=tau_low,
        tau_high=tau_high,
        database_backend=request.app.state.database_backend,
        device=inference_service.device,
    )


@router.get("/documents", response_model=list[DocumentSummary], tags=["Documents"])
def list_documents(doc_service: DocServiceDep) -> list[DocumentSummary]:
    return doc_service.list_documents()


@router.post(
    "/documents/upload",
    response_model=DocumentSummary,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Documents"],
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File(...)],
    doc_service: DocServiceDep,
) -> DocumentSummary:
    data = await file.read()
    try:
        summary = doc_service.ingest_upload(
            filename=file.filename or "upload.bin",
            content_type=file.content_type,
            data=data,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    background_tasks.add_task(doc_service.process_document, summary.id)
    return summary


@router.get("/documents/{document_id}", response_model=DocumentDetailResponse, tags=["Documents"])
def get_document_detail(
    document_id: str,
    doc_service: DocServiceDep,
) -> DocumentDetailResponse:
    try:
        return doc_service.get_document_detail(document_id)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Documents"],
)
def delete_document(
    document_id: str,
    doc_service: DocServiceDep,
) -> None:
    try:
        doc_service.delete_document(document_id)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/documents/{document_id}/pages/{page_number}",
    response_model=DocumentPageOCRResponse,
    tags=["Documents"],
)
def get_document_page_ocr(
    document_id: str,
    page_number: int,
    doc_service: DocServiceDep,
) -> DocumentPageOCRResponse:
    try:
        return doc_service.get_page_ocr(document_id, page_number)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get("/documents/{document_id}/pages/{page_number}/image", tags=["Documents"])
def get_document_page_image(
    document_id: str,
    page_number: int,
    doc_service: DocServiceDep,
) -> FileResponse:
    try:
        img_path = doc_service.get_page_image_path(document_id, page_number)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return FileResponse(path=img_path, media_type="image/png")


@router.post("/documents/{document_id}/qa", response_model=QAResponse, tags=["QA & Trust"])
def ask_document_question(
    document_id: str,
    request_body: QARequest,
    doc_service: DocServiceDep,
) -> QAResponse:
    try:
        return doc_service.ask_question(document_id, request_body)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.delete(
    "/documents/{document_id}/qa",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["QA & Trust"],
)
def clear_document_qa_history(
    document_id: str,
    doc_service: DocServiceDep,
) -> None:
    try:
        doc_service.clear_qa_history(document_id)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/experiments/overview",
    response_model=ExperimentOverviewResponse,
    tags=["Evaluation"],
)
def get_experiments_overview(
    eval_service: EvalServiceDep,
) -> ExperimentOverviewResponse:
    return eval_service.get_overview()
