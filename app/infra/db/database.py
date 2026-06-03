"""数据库连接和会话管理"""
import logging
from typing import AsyncGenerator

from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import sessionmaker

from app.infra.config import settings

logger = logging.getLogger(__name__)

# 创建异步数据库引擎
engine = create_async_engine(
    settings.database_url,
    echo=settings.debug,  # 开发时显示SQL语句
    future=True,
    pool_pre_ping=True,   # 使用前检测连接是否存活，自动重连
    pool_recycle=3600,    # 每小时回收空闲连接，防止 MySQL 自动断开
)

# 创建异步会话工厂
AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)

# 同步引擎 + 会话工厂（供心跳等独立线程使用，连接池独立于异步引擎）
_sync_engine = create_engine(
    settings.sync_database_url,
    pool_pre_ping=True,
    pool_recycle=3600,
    pool_size=2,
    max_overflow=0,
)
SyncSessionLocal = sessionmaker(_sync_engine, expire_on_commit=False)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """获取数据库会话（依赖注入）"""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db():
    """初始化数据库连接"""
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        logger.info("Database connection warmed up successfully")
    except Exception:
        logger.exception("Database warm-up failed during startup")
        raise


async def close_db():
    """关闭数据库连接"""
    await engine.dispose()
