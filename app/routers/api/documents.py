"""文档中心 API"""
import logging
import re
from typing import Optional
from urllib.parse import quote

from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db import get_session
from app.infra.db.models.document import Document
from app.repositories.document_repository import DocumentRepository
from app.schemas.document import (
    CreateDocumentResponse,
    DocumentContentResponse,
    DocumentDetailResponse,
    DocumentItem,
    DocumentVersionsResponse,
    ListDocumentsResponse,
    UpdateDocumentRequest,
)
from app.services.document_service import DocumentService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])

MAX_UPLOAD_SIZE = 200 * 1024 * 1024  # 200MB for zip


def _pick_default_zip_entry(html_files: list[str]) -> Optional[str]:
    """Pick a sensible entry HTML when the client did not pass entry_file."""
    if not html_files:
        return None
    if len(html_files) == 1:
        return html_files[0]
    if "index.html" in html_files:
        return "index.html"
    nested = [f for f in html_files if f.endswith("/index.html") or f.endswith("\\index.html")]
    if len(nested) == 1:
        return nested[0]
    return None


def _record_to_item(record: Document, total_versions: int = 1) -> DocumentItem:
    return DocumentItem(
        id=record.id,
        creator=record.creator,
        name=record.name,
        version=record.version,
        s3_url=record.s3_url,
        description=record.description,
        type=record.type,
        tags=record.tags,
        folder_id=record.folder_id,
        entry_file=record.entry_file,
        format=record.format,
        created_at=record.created_at,
        updated_at=record.updated_at,
        total_versions=total_versions,
    )


def _detect_format(filename: str) -> str:
    fn = filename.lower()
    if fn.endswith(".md") or fn.endswith(".markdown"):
        return "markdown"
    if fn.endswith(".pdf"):
        return "pdf"
    return "html"


FORMAT_EXT_MAP = {"markdown": ".md", "pdf": ".pdf", "html": ".html"}
DOWNLOAD_MEDIA_TYPE_MAP = {
    "markdown": "text/markdown; charset=utf-8",
    "pdf": "application/pdf",
    "html": "text/html; charset=utf-8",
}


def _content_disposition(filename: str) -> str:
    cleaned = re.sub(r'[\r\n\\/]+', "_", filename).replace('"', "'").strip()
    cleaned = cleaned or "document"
    fallback = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned).strip("._") or "document"
    return f'attachment; filename="{fallback}"; filename*=UTF-8\'\'{quote(cleaned)}'


def _download_filename(doc: Document) -> str:
    ext = ".zip" if doc.entry_file else FORMAT_EXT_MAP.get(doc.format or "html", ".html")
    return f"{doc.name}-{doc.version}{ext}"


@router.get(
    "/creators",
    summary="文档创建者列表",
    description="返回所有文档的去重创建者列表，按字母排序。",
)
async def list_creators(
    session: AsyncSession = Depends(get_session),
) -> dict:
    repo = DocumentRepository(session)
    creators = await repo.list_creators()
    return {"code": 0, "message": "success", "data": creators}


@router.get(
    "",
    response_model=ListDocumentsResponse,
    summary="文档列表",
    description="分页查询文档列表，每个文档名只展示最新版本。支持按名称/描述/标签搜索，按分类过滤，按创建者过滤，按收藏人筛选。",
)
async def list_documents(
    page: int = 1,
    page_size: int = 20,
    search: Optional[str] = None,
    category: Optional[str] = None,
    creator: Optional[str] = None,
    folder_id: Optional[str] = None,
    bookmarked_by: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
) -> ListDocumentsResponse:
    repo = DocumentRepository(session)

    bookmarked_names = None
    if bookmarked_by:
        from app.repositories.document_interaction_repository import DocumentInteractionRepository
        interaction_repo = DocumentInteractionRepository(session)
        bookmarked_names = await interaction_repo.list_bookmarked_names(bookmarked_by)

    if folder_id is None:
        resolved_folder_id = ...
    elif folder_id == "root":
        resolved_folder_id = None
    else:
        try:
            resolved_folder_id = int(folder_id)
        except ValueError:
            resolved_folder_id = ...
    if search or bookmarked_names is not None:
        resolved_folder_id = ...
    items, total = await repo.list_documents(
        page=page,
        page_size=page_size,
        search=search,
        category=category,
        creator=creator,
        folder_id=resolved_folder_id,
        bookmarked_names=bookmarked_names,
    )

    from app.repositories.document_interaction_repository import DocumentInteractionRepository
    interaction_repo = DocumentInteractionRepository(session)
    doc_names = [doc.name for doc in items]
    counts_map = await interaction_repo.batch_counts(doc_names)

    result = []
    for doc in items:
        ver_count = await repo.count_versions(doc.name)
        item = _record_to_item(doc, total_versions=ver_count)
        likes, comments, bookmarks = counts_map.get(doc.name, (0, 0, 0))
        item.like_count = likes
        item.comment_count = comments
        item.bookmark_count = bookmarks
        result.append(item)

    return ListDocumentsResponse(
        code=0, message="success", data=result, total=total, page=page, page_size=page_size,
    )


@router.get(
    "/{doc_id}",
    response_model=DocumentDetailResponse,
    summary="文档详情",
    description="根据记录 ID 获取单条文档详情。",
)
async def get_document(
    doc_id: int,
    session: AsyncSession = Depends(get_session),
) -> DocumentDetailResponse:
    repo = DocumentRepository(session)
    doc = await repo.get_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    ver_count = await repo.count_versions(doc.name)
    return DocumentDetailResponse(
        code=0, message="success", data=_record_to_item(doc, total_versions=ver_count),
    )


@router.get(
    "/name/{name}/versions",
    response_model=DocumentVersionsResponse,
    summary="文档版本列表",
    description="查询同名文档的所有版本，按创建时间倒序。",
)
async def list_document_versions(
    name: str,
    session: AsyncSession = Depends(get_session),
) -> DocumentVersionsResponse:
    repo = DocumentRepository(session)
    versions = await repo.list_versions_by_name(name)
    if not versions:
        raise HTTPException(status_code=404, detail="Document not found")
    total = len(versions)
    return DocumentVersionsResponse(
        code=0,
        message="success",
        data=[_record_to_item(v, total_versions=total) for v in versions],
    )


@router.post(
    "",
    response_model=CreateDocumentResponse,
    summary="上传文档",
    description="上传 HTML / Markdown / LaTeX 或 ZIP 文档。ZIP 会解压后整体上传至 S3，需指定入口 HTML。",
)
async def create_document(
    file: UploadFile = File(...),
    name: str = Form(...),
    version: str = Form(...),
    creator: str = Form(...),
    description: Optional[str] = Form(None),
    type: Optional[str] = Form(None),
    tags: Optional[str] = Form(None),
    folder_id: Optional[int] = Form(None),
    entry_file: Optional[str] = Form(None),
    session: AsyncSession = Depends(get_session),
) -> CreateDocumentResponse:
    filename = file.filename or ""
    fn_lower = filename.lower()
    is_zip = fn_lower.endswith(".zip")
    is_html = fn_lower.endswith((".html", ".htm"))
    is_md = fn_lower.endswith((".md", ".markdown"))
    is_pdf = fn_lower.endswith(".pdf")

    if not is_zip and not is_html and not is_md and not is_pdf:
        raise HTTPException(
            status_code=400,
            detail="Only HTML (.html, .htm), Markdown (.md), PDF (.pdf), or ZIP (.zip) files are supported",
        )

    content = await file.read()
    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=400, detail="File size must be under 200MB")

    detected_format = _detect_format(filename)
    svc = DocumentService()

    if is_zip:
        s3_url, html_files = await svc.upload_zip(
            creator=creator, name=name, version=version, zip_bytes=content,
        )
        if not html_files:
            raise HTTPException(status_code=400, detail="ZIP contains no HTML files")
        resolved_entry = entry_file or _pick_default_zip_entry(html_files)
        if not resolved_entry:
            raise HTTPException(
                status_code=400,
                detail=(
                    "ZIP contains multiple HTML files, please specify entry_file. "
                    f"Found: {html_files}"
                ),
            )
        detected_format = "html"
    else:
        ext = FORMAT_EXT_MAP.get(detected_format, ".html")
        s3_url = await svc.upload_single_file(
            creator=creator, name=name, version=version, content=content, ext=ext,
        )
        resolved_entry = None

    repo = DocumentRepository(session)
    if await repo.exists_name_version(name, version):
        raise HTTPException(
            status_code=409,
            detail=f"Document '{name}' version '{version}' already exists",
        )
    record = Document(
        creator=creator,
        name=name,
        version=version,
        s3_url=s3_url,
        description=description,
        type=type,
        tags=tags,
        folder_id=folder_id,
        entry_file=resolved_entry,
        format=detected_format,
    )
    record = await repo.create(record)
    ver_count = await repo.count_versions(name)

    logger.info(
        "Created document id=%d name=%s version=%s format=%s entry=%s",
        record.id, name, version, detected_format, resolved_entry,
    )
    return CreateDocumentResponse(
        code=0, message="success", data=_record_to_item(record, total_versions=ver_count),
    )


@router.get(
    "/{doc_id}/content",
    summary="获取文档内容",
    description="从 S3 读取文档内容并返回。HTML 返回 text/html，Markdown/LaTeX 返回 text/plain。对 ZIP 包文档，自动注入 base 标签。",
)
async def get_document_content(
    doc_id: int,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> Response:
    repo = DocumentRepository(session)
    doc = await repo.get_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    doc_format = doc.format or "html"
    svc = DocumentService()

    effective_entry = doc.entry_file
    if (
        not effective_entry
        and doc.s3_url
        and doc.s3_url.endswith("/")
        and doc_format == "html"
    ):
        try:
            html_paths = await svc.list_html_relative_paths(doc.s3_url)
            effective_entry = _pick_default_zip_entry(html_paths)
            if effective_entry:
                logger.info(
                    "Inferred ZIP entry_file for doc_id=%d name=%s: %s",
                    doc_id,
                    doc.name,
                    effective_entry,
                )
        except Exception as e:
            logger.warning("Could not infer ZIP entry_file doc_id=%d: %s", doc_id, e)

    if doc_format == "pdf":
        try:
            if doc.s3_url:
                data = await svc.download_binary_by_url(doc.s3_url)
            else:
                data = await svc.download_binary_file(doc.creator, doc.name, doc.version, ext=".pdf")
        except Exception as e:
            logger.error("Failed to download PDF id=%d: %s", doc_id, e)
            raise HTTPException(status_code=500, detail="Failed to read PDF content")
        return Response(content=data, media_type="application/pdf")

    try:
        if effective_entry and doc.s3_url:
            text = await svc.download_entry_html(doc.s3_url, effective_entry)
        elif doc.s3_url:
            text = await svc.download_text_by_url(doc.s3_url)
        else:
            ext = FORMAT_EXT_MAP.get(doc_format, ".html")
            text = await svc.download_single_file(doc.creator, doc.name, doc.version, ext=ext)
    except Exception as e:
        logger.error("Failed to download document id=%d: %s", doc_id, e)
        raise HTTPException(status_code=500, detail="Failed to read document content")

    no_store = {"Cache-Control": "no-store, max-age=0"}

    if doc_format == "markdown":
        return PlainTextResponse(content=text, headers=no_store)

    if effective_entry:
        # Path-relative base (not str(request.url)): behind TLS-terminating proxies,
        # request.url is often http:// and/or missing path prefixes, which injects
        # http absolute bases and triggers Mixed Content on HTTPS parent pages.
        # "assets/..." resolves against .../documents/{id}/content → .../documents/{id}/assets/...
        entry_dir = effective_entry.rsplit("/", 1)[0] + "/" if "/" in effective_entry else ""
        base_href = "assets/"
        if entry_dir:
            base_href += entry_dir
        # target="_self": keep navigations inside the preview iframe. A bundled
        # <base target="_parent"> (or a second <base> with that target) would
        # otherwise send href clicks to the parent window, often appearing as
        # "no click / no network" in the iframe DevTools panel.
        base_tag = f'<base href="{base_href}" target="_self">'
        if re.search(r"<head[\s>]", text, re.IGNORECASE):
            text = re.sub(r"(<head[\s>])", rf"\1{base_tag}", text, count=1, flags=re.IGNORECASE)
        else:
            text = base_tag + text

    return HTMLResponse(content=text, headers=no_store)


@router.get(
    "/{doc_id}/download",
    summary="下载文档",
    description="下载原始文档文件。ZIP 包文档会重新打包后下载。",
)
async def download_document(
    doc_id: int,
    session: AsyncSession = Depends(get_session),
) -> Response:
    repo = DocumentRepository(session)
    doc = await repo.get_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    doc_format = doc.format or "html"
    svc = DocumentService()

    try:
        if doc.entry_file:
            if not doc.s3_url:
                raise RuntimeError("Document bundle has no S3 URL")
            data = await svc.download_dir_as_zip(doc.s3_url)
            media_type = "application/zip"
        else:
            ext = FORMAT_EXT_MAP.get(doc_format, ".html")
            if doc.s3_url:
                data = await svc.download_binary_by_url(doc.s3_url)
            else:
                data = await svc.download_binary_file(doc.creator, doc.name, doc.version, ext=ext)
            media_type = DOWNLOAD_MEDIA_TYPE_MAP.get(doc_format, "application/octet-stream")
    except Exception as e:
        logger.error("Failed to download document id=%d: %s", doc_id, e)
        raise HTTPException(status_code=500, detail="Failed to download document")

    headers = {"Content-Disposition": _content_disposition(_download_filename(doc))}
    return Response(content=data, media_type=media_type, headers=headers)


@router.get(
    "/{doc_id}/assets/{asset_path:path}",
    summary="获取文档附属资源",
    description="代理读取 ZIP 包中的附属文件（xlsx、图片、js、css等），使 HTML 内的相对路径能正常加载。",
)
async def get_document_asset(
    doc_id: int,
    asset_path: str,
    session: AsyncSession = Depends(get_session),
) -> Response:
    repo = DocumentRepository(session)
    doc = await repo.get_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    if not doc.entry_file:
        raise HTTPException(status_code=400, detail="This document has no bundled assets (not a ZIP upload)")

    svc = DocumentService()
    try:
        data, content_type = await svc.download_asset(doc.s3_url, asset_path)
    except Exception as e:
        logger.warning("Asset not found doc_id=%d path=%s: %s", doc_id, asset_path, e)
        raise HTTPException(status_code=404, detail="Asset not found")

    return Response(content=data, media_type=content_type)


@router.patch(
    "/{doc_id}/move",
    response_model=DocumentDetailResponse,
    summary="移动文档到指定文件夹",
    description="将指定文档移动到目标文件夹。folder_id 为 null 表示移到根目录。",
)
async def move_document(
    doc_id: int,
    folder_id: Optional[int] = Body(None, embed=True),
    session: AsyncSession = Depends(get_session),
) -> DocumentDetailResponse:
    repo = DocumentRepository(session)
    doc = await repo.get_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    if folder_id is not None:
        from app.repositories.document_folder_repository import DocumentFolderRepository
        folder_repo = DocumentFolderRepository(session)
        folder = await folder_repo.get_by_id(folder_id)
        if not folder:
            raise HTTPException(status_code=404, detail="Target folder not found")

    doc = await repo.update_folder(doc_id, folder_id)
    ver_count = await repo.count_versions(doc.name)
    logger.info("Moved document id=%d to folder_id=%s", doc_id, folder_id)
    return DocumentDetailResponse(
        code=0, message="success", data=_record_to_item(doc, total_versions=ver_count),
    )


@router.patch(
    "/{doc_id}",
    response_model=DocumentDetailResponse,
    summary="更新文档元数据",
    description="更新文档的名称、描述、分类、标签等元数据。改名时会级联更新所有版本及互动记录。",
)
async def update_document(
    doc_id: int,
    req: UpdateDocumentRequest,
    session: AsyncSession = Depends(get_session),
) -> DocumentDetailResponse:
    repo = DocumentRepository(session)
    doc = await repo.get_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    if req.name and req.name != doc.name and await repo.exists_name(req.name):
        raise HTTPException(
            status_code=409,
            detail=f"Document name '{req.name}' is already taken by another document",
        )

    doc, old_name = await repo.update_metadata(
        doc_id,
        name=req.name,
        description=req.description,
        doc_type=req.type,
        tags=req.tags,
    )
    if old_name:
        from app.repositories.document_interaction_repository import DocumentInteractionRepository
        interaction_repo = DocumentInteractionRepository(session)
        await interaction_repo.rename_document(old_name, doc.name)
        await session.commit()
        logger.info("Cascade renamed interactions %s -> %s", old_name, doc.name)

    ver_count = await repo.count_versions(doc.name)
    logger.info("Updated document id=%d name=%s", doc_id, doc.name)
    return DocumentDetailResponse(
        code=0, message="success", data=_record_to_item(doc, total_versions=ver_count),
    )


@router.delete(
    "/by-name/{name}",
    summary="删除文档所有版本",
    description="根据文档名称删除所有版本。S3 文件同步删除。",
)
async def delete_document_by_name(
    name: str,
    session: AsyncSession = Depends(get_session),
):
    repo = DocumentRepository(session)
    versions = await repo.list_versions_by_name(name)
    if not versions:
        raise HTTPException(status_code=404, detail="Document not found")

    svc = DocumentService()
    for doc in versions:
        try:
            if doc.entry_file:
                await svc.delete_dir(doc.creator, doc.name, doc.version)
            elif doc.s3_url:
                await svc.delete_by_url(doc.s3_url)
            else:
                await svc.delete_html(doc.creator, doc.name, doc.version)
        except Exception as e:
            logger.warning("Failed to delete S3 object for doc id=%d: %s", doc.id, e)

    count = await repo.delete_by_name(name)
    logger.info("Deleted all %d versions of document name=%s", count, name)
    return {"code": 0, "message": "success", "deleted_count": count}


@router.delete(
    "/{doc_id}",
    summary="删除单条文档记录",
    description="删除指定 ID 的文档记录（单个版本）。S3 文件同步删除。",
)
async def delete_document(
    doc_id: int,
    session: AsyncSession = Depends(get_session),
):
    repo = DocumentRepository(session)
    doc = await repo.get_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    svc = DocumentService()
    try:
        if doc.entry_file:
            await svc.delete_dir(doc.creator, doc.name, doc.version)
        elif doc.s3_url:
            await svc.delete_by_url(doc.s3_url)
        else:
            await svc.delete_html(doc.creator, doc.name, doc.version)
    except Exception as e:
        logger.warning("Failed to delete S3 object for doc id=%d: %s", doc_id, e)

    await repo.delete_by_id(doc_id)
    logger.info("Deleted document id=%d", doc_id)
    return {"code": 0, "message": "success"}
