"""文档互动相关 Schema：评论、点赞、收藏"""
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

from app.schemas.dataset_portal import BaseResponse


# ---- Comments ----

class CommentItem(BaseModel):
    id: int
    document_name: str
    parent_id: Optional[int] = None
    username: str
    content: str
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    replies: List["CommentItem"] = Field(default_factory=list)


class CreateCommentRequest(BaseModel):
    content: str = Field(min_length=1, max_length=5000, description="评论内容")
    parent_id: Optional[int] = Field(default=None, description="父评论ID")


class UpdateCommentRequest(BaseModel):
    content: str = Field(min_length=1, max_length=5000, description="评论内容")


class CommentListResponse(BaseResponse):
    data: Optional[List[CommentItem]] = None
    total: Optional[int] = None


class CommentDetailResponse(BaseResponse):
    data: Optional[CommentItem] = None


# ---- Likes ----

class LikeStatusResponse(BaseResponse):
    data: Optional["LikeStatusData"] = None


class LikeStatusData(BaseModel):
    liked: bool = False
    total_likes: int = 0


# ---- Bookmarks ----

class BookmarkStatusResponse(BaseResponse):
    data: Optional["BookmarkStatusData"] = None


class BookmarkStatusData(BaseModel):
    bookmarked: bool = False
    total_bookmarks: int = 0


# ---- Interaction Summary ----

class InteractionSummaryData(BaseModel):
    like_count: int = 0
    liked: bool = False
    bookmark_count: int = 0
    bookmarked: bool = False
    comment_count: int = 0


class InteractionSummaryResponse(BaseResponse):
    data: Optional[InteractionSummaryData] = None
