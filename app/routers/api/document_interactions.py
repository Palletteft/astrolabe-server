"""文档互动 API：评论、点赞、收藏"""
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db import get_session
from app.infra.db.models.document_interaction import DocumentComment
from app.repositories.document_interaction_repository import DocumentInteractionRepository
from app.schemas.document_interaction import (
    BookmarkStatusData,
    BookmarkStatusResponse,
    CommentDetailResponse,
    CommentItem,
    CommentListResponse,
    CreateCommentRequest,
    InteractionSummaryData,
    InteractionSummaryResponse,
    LikeStatusData,
    LikeStatusResponse,
    UpdateCommentRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/documents/interactions", tags=["Document Interactions"])


def _comment_to_item(c: DocumentComment) -> CommentItem:
    return CommentItem(
        id=c.id,
        document_name=c.document_name,
        parent_id=c.parent_id,
        username=c.username,
        content=c.content,
        created_at=c.created_at,
        updated_at=c.updated_at,
    )


def _build_comment_tree(comments: list[CommentItem]) -> list[CommentItem]:
    by_id: dict[int, CommentItem] = {c.id: c for c in comments}
    roots: list[CommentItem] = []
    for c in comments:
        if c.parent_id and c.parent_id in by_id:
            by_id[c.parent_id].replies.append(c)
        else:
            roots.append(c)
    return roots


# ==================== Comments ====================

@router.get(
    "/{document_name}/comments",
    response_model=CommentListResponse,
    summary="获取文档评论列表",
)
async def list_comments(
    document_name: str,
    session: AsyncSession = Depends(get_session),
) -> CommentListResponse:
    repo = DocumentInteractionRepository(session)
    comments = await repo.list_comments(document_name)
    items = [_comment_to_item(c) for c in comments]
    tree = _build_comment_tree(items)
    total = len(items)
    return CommentListResponse(code=0, message="success", data=tree, total=total)


@router.post(
    "/{document_name}/comments",
    response_model=CommentDetailResponse,
    summary="发表评论",
)
async def create_comment(
    document_name: str,
    req: CreateCommentRequest,
    username: str = Query(..., description="评论者用户名"),
    session: AsyncSession = Depends(get_session),
) -> CommentDetailResponse:
    repo = DocumentInteractionRepository(session)

    if req.parent_id:
        parent = await repo.get_comment_by_id(req.parent_id)
        if not parent or parent.document_name != document_name:
            raise HTTPException(status_code=404, detail="Parent comment not found")

    comment = DocumentComment(
        document_name=document_name,
        parent_id=req.parent_id,
        username=username,
        content=req.content,
    )
    comment = await repo.create_comment(comment)
    logger.info("Created comment id=%d doc=%s user=%s", comment.id, document_name, username)
    return CommentDetailResponse(code=0, message="success", data=_comment_to_item(comment))


@router.put(
    "/comments/{comment_id}",
    response_model=CommentDetailResponse,
    summary="编辑评论",
)
async def update_comment(
    comment_id: int,
    req: UpdateCommentRequest,
    username: str = Query(..., description="当前用户名"),
    session: AsyncSession = Depends(get_session),
) -> CommentDetailResponse:
    repo = DocumentInteractionRepository(session)
    comment = await repo.get_comment_by_id(comment_id)
    if not comment:
        raise HTTPException(status_code=404, detail="Comment not found")
    if comment.username != username:
        raise HTTPException(status_code=403, detail="Cannot edit other user's comment")

    comment = await repo.update_comment(comment_id, req.content)
    return CommentDetailResponse(code=0, message="success", data=_comment_to_item(comment))


@router.delete(
    "/comments/{comment_id}",
    summary="删除评论",
)
async def delete_comment(
    comment_id: int,
    username: str = Query(..., description="当前用户名"),
    session: AsyncSession = Depends(get_session),
):
    repo = DocumentInteractionRepository(session)
    comment = await repo.get_comment_by_id(comment_id)
    if not comment:
        raise HTTPException(status_code=404, detail="Comment not found")
    if comment.username != username:
        raise HTTPException(status_code=403, detail="Cannot delete other user's comment")

    await repo.delete_comment(comment_id)
    logger.info("Deleted comment id=%d user=%s", comment_id, username)
    return {"code": 0, "message": "success"}


# ==================== Likes ====================

@router.get(
    "/{document_name}/like",
    response_model=LikeStatusResponse,
    summary="获取点赞状态",
)
async def get_like_status(
    document_name: str,
    username: Optional[str] = Query(None, description="当前用户名"),
    session: AsyncSession = Depends(get_session),
) -> LikeStatusResponse:
    repo = DocumentInteractionRepository(session)
    total = await repo.count_likes(document_name)
    liked = False
    if username:
        like = await repo.get_like(document_name, username)
        liked = like is not None
    return LikeStatusResponse(
        code=0, message="success", data=LikeStatusData(liked=liked, total_likes=total)
    )


@router.post(
    "/{document_name}/like",
    response_model=LikeStatusResponse,
    summary="点赞/取消点赞（toggle）",
)
async def toggle_like(
    document_name: str,
    username: str = Query(..., description="当前用户名"),
    session: AsyncSession = Depends(get_session),
) -> LikeStatusResponse:
    repo = DocumentInteractionRepository(session)
    existing = await repo.get_like(document_name, username)
    if existing:
        await repo.remove_like(document_name, username)
        liked = False
    else:
        await repo.add_like(document_name, username)
        liked = True

    total = await repo.count_likes(document_name)
    return LikeStatusResponse(
        code=0, message="success", data=LikeStatusData(liked=liked, total_likes=total)
    )


# ==================== Bookmarks ====================

@router.get(
    "/{document_name}/bookmark",
    response_model=BookmarkStatusResponse,
    summary="获取收藏状态",
)
async def get_bookmark_status(
    document_name: str,
    username: Optional[str] = Query(None, description="当前用户名"),
    session: AsyncSession = Depends(get_session),
) -> BookmarkStatusResponse:
    repo = DocumentInteractionRepository(session)
    total = await repo.count_bookmarks(document_name)
    bookmarked = False
    if username:
        bm = await repo.get_bookmark(document_name, username)
        bookmarked = bm is not None
    return BookmarkStatusResponse(
        code=0, message="success",
        data=BookmarkStatusData(bookmarked=bookmarked, total_bookmarks=total),
    )


@router.post(
    "/{document_name}/bookmark",
    response_model=BookmarkStatusResponse,
    summary="收藏/取消收藏（toggle）",
)
async def toggle_bookmark(
    document_name: str,
    username: str = Query(..., description="当前用户名"),
    session: AsyncSession = Depends(get_session),
) -> BookmarkStatusResponse:
    repo = DocumentInteractionRepository(session)
    existing = await repo.get_bookmark(document_name, username)
    if existing:
        await repo.remove_bookmark(document_name, username)
        bookmarked = False
    else:
        await repo.add_bookmark(document_name, username)
        bookmarked = True

    total = await repo.count_bookmarks(document_name)
    return BookmarkStatusResponse(
        code=0, message="success",
        data=BookmarkStatusData(bookmarked=bookmarked, total_bookmarks=total),
    )


# ==================== Summary ====================

@router.get(
    "/{document_name}/summary",
    response_model=InteractionSummaryResponse,
    summary="获取文档互动汇总（点赞、收藏、评论数）",
)
async def get_interaction_summary(
    document_name: str,
    username: Optional[str] = Query(None, description="当前用户名"),
    session: AsyncSession = Depends(get_session),
) -> InteractionSummaryResponse:
    repo = DocumentInteractionRepository(session)
    like_count = await repo.count_likes(document_name)
    bookmark_count = await repo.count_bookmarks(document_name)
    comment_count = await repo.count_comments(document_name)

    liked = False
    bookmarked = False
    if username:
        liked = (await repo.get_like(document_name, username)) is not None
        bookmarked = (await repo.get_bookmark(document_name, username)) is not None

    return InteractionSummaryResponse(
        code=0,
        message="success",
        data=InteractionSummaryData(
            like_count=like_count,
            liked=liked,
            bookmark_count=bookmark_count,
            bookmarked=bookmarked,
            comment_count=comment_count,
        ),
    )
