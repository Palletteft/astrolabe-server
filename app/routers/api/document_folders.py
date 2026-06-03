"""文档中心文件夹 API"""
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db import get_session
from app.infra.db.models.document_folder import DocumentFolder
from app.repositories.document_folder_repository import DocumentFolderRepository
from app.schemas.document_folder import (
    CreateFolderRequest,
    DocumentFolderItem,
    FolderDetailResponse,
    FolderPathResponse,
    ListFoldersResponse,
    RenameFolderRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/document-folders", tags=["Document Folders"])


async def _to_item(
    folder: DocumentFolder, repo: DocumentFolderRepository
) -> DocumentFolderItem:
    doc_count = await repo.count_documents(folder.id)
    sub_count = await repo.count_subfolders(folder.id)
    return DocumentFolderItem(
        id=folder.id,
        name=folder.name,
        parent_id=folder.parent_id,
        creator=folder.creator,
        description=folder.description,
        created_at=folder.created_at,
        updated_at=folder.updated_at,
        document_count=doc_count,
        subfolder_count=sub_count,
    )


@router.get(
    "",
    response_model=ListFoldersResponse,
    summary="文件夹列表",
    description="查询指定父文件夹下的子文件夹。parent_id 为空则查询根目录。可按 creator 过滤（只显示包含该 creator 文档的文件夹）。",
)
async def list_folders(
    parent_id: Optional[int] = None,
    creator: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
) -> ListFoldersResponse:
    repo = DocumentFolderRepository(session)
    folders = await repo.list_by_parent(parent_id)

    if creator:
        valid_ids = await repo.list_folder_ids_with_creator_docs(creator)
        folders = [f for f in folders if f.id in valid_ids]

    items = [await _to_item(f, repo) for f in folders]
    return ListFoldersResponse(code=0, message="success", data=items)


@router.get(
    "/{folder_id}",
    response_model=FolderDetailResponse,
    summary="文件夹详情",
)
async def get_folder(
    folder_id: int,
    session: AsyncSession = Depends(get_session),
) -> FolderDetailResponse:
    repo = DocumentFolderRepository(session)
    folder = await repo.get_by_id(folder_id)
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found")
    item = await _to_item(folder, repo)
    return FolderDetailResponse(code=0, message="success", data=item)


@router.get(
    "/{folder_id}/path",
    response_model=FolderPathResponse,
    summary="文件夹面包屑路径",
    description="返回从根到指定文件夹的完整路径。",
)
async def get_folder_path(
    folder_id: int,
    session: AsyncSession = Depends(get_session),
) -> FolderPathResponse:
    repo = DocumentFolderRepository(session)
    path = await repo.get_path(folder_id)
    if not path:
        raise HTTPException(status_code=404, detail="Folder not found")
    items = [await _to_item(f, repo) for f in path]
    return FolderPathResponse(code=0, message="success", data=items)


@router.post(
    "",
    response_model=FolderDetailResponse,
    summary="创建文件夹",
)
async def create_folder(
    req: CreateFolderRequest,
    session: AsyncSession = Depends(get_session),
) -> FolderDetailResponse:
    repo = DocumentFolderRepository(session)

    if req.parent_id is not None:
        parent = await repo.get_by_id(req.parent_id)
        if not parent:
            raise HTTPException(status_code=404, detail="Parent folder not found")

    folder = DocumentFolder(
        name=req.name,
        parent_id=req.parent_id,
        creator=req.creator,
        description=req.description,
    )
    folder = await repo.create(folder)
    logger.info("Created folder id=%d name=%s parent_id=%s", folder.id, folder.name, folder.parent_id)
    item = await _to_item(folder, repo)
    return FolderDetailResponse(code=0, message="success", data=item)


@router.put(
    "/{folder_id}",
    response_model=FolderDetailResponse,
    summary="重命名文件夹",
)
async def rename_folder(
    folder_id: int,
    req: RenameFolderRequest,
    session: AsyncSession = Depends(get_session),
) -> FolderDetailResponse:
    repo = DocumentFolderRepository(session)
    folder = await repo.update_name(folder_id, req.name)
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found")
    logger.info("Renamed folder id=%d to %s", folder_id, req.name)
    item = await _to_item(folder, repo)
    return FolderDetailResponse(code=0, message="success", data=item)


@router.delete(
    "/{folder_id}",
    summary="删除文件夹",
    description="删除文件夹及其所有子文件夹。文件夹内的文档不会被删除，而是移到根目录。",
)
async def delete_folder(
    folder_id: int,
    session: AsyncSession = Depends(get_session),
):
    repo = DocumentFolderRepository(session)
    folder = await repo.get_by_id(folder_id)
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found")

    from app.repositories.document_repository import DocumentRepository
    doc_repo = DocumentRepository(session)
    await doc_repo.move_to_root(folder_id)

    await repo.delete(folder_id)
    logger.info("Deleted folder id=%d name=%s", folder_id, folder.name)
    return {"code": 0, "message": "success"}
