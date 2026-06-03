"""
encode 指标：在 Parquet 行缺少 width/height 等时，按 ``delivery_meta`` 经 DataToolChain 拉取字节并真实解码，
得到图像/视频帧分辨率，供 ``encode_metrics_sampling`` 合成 vision token 近似统计。

逻辑与 ``datasets.compass.delivery_meta_media`` 对齐（AIS / S3 映射、``image_dir`` / ``video_dir`` / ``audio_dir`` 拼接）；
视频字节写入临时文件后，
按顺序尝试 **decord → OpenCV (cv2) → imageio** 抽前 N 帧量分辨率，全部失败则该样本无视频尺寸。

``delivery_meta.dataset_id == \"mms\"`` 时，视频经 MMS 换链 + HTTP 拉片段后，同样走上述解码链。

当 ``dataset_id`` 与 ``commit_id`` 均为 ``text`` 时**不**拉流、不解码。
YAML 中 ``using_jsonl_value`` 或空/null 的目录与 id 字段在统计解码前按行与 ``datasets.compass.delivery_meta_media.overlay_delivery_meta_from_row`` 对齐后拉流。

音频列 ``audio`` / ``audios``：经 DTC 拉字节后，标准库 ``wave`` 或可选 ``soundfile`` 估时长，再合成占位 ``(w,h)`` 参与 token 量级启发式。

依赖（可选）：``datatoolchain``、``Pillow``；视频需其一：**decord**（Linux wheel 常见）、**opencv-python-headless**、
**imageio** + **imageio-ffmpeg**；MMS 另需 ``requests``；更多音频容器格式可另装 ``soundfile``。
"""
from __future__ import annotations

import io
import json
import logging
import mimetypes
import os
import tempfile
from collections.abc import Mapping as AbstractMapping
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from app.infra.config import settings

logger = logging.getLogger(__name__)

_USING_JSONL_TOKEN = "using_jsonl_value"
_ROW_OVERLAY_KEYS = ("dataset_id", "commit_id", "image_dir", "video_dir", "audio_dir")


def _is_using_jsonl_token(val: Any) -> bool:
    return isinstance(val, str) and val.strip().lower() == _USING_JSONL_TOKEN


def _scalar_needs_row_overlay(val: Any) -> bool:
    if _is_using_jsonl_token(val):
        return True
    if val is None:
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    return False


def _dir_needs_row_overlay(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str):
        s = val.strip()
        if s == "":
            return True
        if s.lower() == _USING_JSONL_TOKEN:
            return True
    return False


def overlay_delivery_meta_from_row(
    delivery_meta: Mapping[str, Any],
    row: Mapping[str, Any],
) -> Dict[str, Any]:
    """与 ``datasets.compass.delivery_meta_media.overlay_delivery_meta_from_row`` 语义对齐（server 不依赖 datasets 包）。"""
    out = dict(delivery_meta)
    for key in _ROW_OVERLAY_KEYS:
        cur = out.get(key)
        need = (
            _scalar_needs_row_overlay(cur)
            if key in ("dataset_id", "commit_id")
            else _dir_needs_row_overlay(cur)
        )
        if need and key in row and row[key] is not None:
            out[key] = row[key]
    return out


def delivery_meta_is_text_text_schema(delivery_meta: Optional[Mapping[str, Any]]) -> bool:
    """与 ``datasets.compass.delivery_meta_media.delivery_meta_is_text_text_schema`` 对齐（仅 text/text）。"""
    if not isinstance(delivery_meta, Mapping) or not delivery_meta:
        return False
    did = str(delivery_meta.get("dataset_id", "")).strip().lower()
    cid = str(delivery_meta.get("commit_id", "")).strip().lower()
    return did == "text" and cid == "text"


DEFAULT_DATATOOLCHAIN_PROJECT_ID = 100290
PROJECT_ID_ENV = "DATATOOLCHAIN_PROJECT_ID"
AUTH_TOKEN_ENV = "DATATOOLCHAIN_AUTH_TOKEN"

# 与 datasets.compass.delivery_meta_media 保持一致
S3_SOURCE_MAPPING: List[Dict[str, Any]] = [
    {
        "prefix": "s3://sg-llm-algo-mllm/umm/perception/image/",
        "dataset_id": 5715,
        "commit_id": "f8ca08fd",
    },
    {
        "prefix": "s3://compassvl-data-perception/image/",
        "dataset_id": 5776,
        "commit_id": "779bd08f",
    },
]

S3_DEFAULT_PROXY_CACHE_POOL = "llvm_train"
_STORAGE_CACHE: Dict[Tuple[int, str, str], Any] = {}

# 与 datasets.compass.mms_video_streaming 一致
MMS_GETVIDEOINFO_URL_ENV = "MMS_GETVIDEOINFO_URL"
MMS_API_SECRET_ENV = "MMS_API_SECRET"
_DEFAULT_MMS_GETVIDEOINFO_URL = "http://inner.mms.shopee.com.br/common/api/v1/media/getvideoinfo"


def mms_get_playable_url(mms_vid: str) -> Optional[str]:
    """用 ``mms_vid`` 调 MMS getvideoinfo，返回可解码的 http(s) 直链；失败返回 ``None``。"""
    vid = str(mms_vid).strip()
    if not vid:
        return None
    url = (
        os.getenv(MMS_GETVIDEOINFO_URL_ENV, "").strip()
        or (settings.mms_getvideoinfo_url or "").strip()
        or _DEFAULT_MMS_GETVIDEOINFO_URL
    ).strip()
    secret = (os.getenv(MMS_API_SECRET_ENV, "").strip() or (settings.mms_api_secret or "").strip())
    if not secret:
        logger.warning(
            "encode_metrics_media_decode: %s 未设置（进程环境变量与 Settings.mms_api_secret 均为空），跳过 MMS getvideoinfo",
            MMS_API_SECRET_ENV,
        )
        return None
    headers = {"Content-Type": "application/json"}
    payload = {"vids": [vid], "biz": 177, "_version": 1, "_secretId": secret}
    try:
        import requests

        resp = requests.post(url, json=payload, headers=headers, timeout=(5, 10))
        resp.raise_for_status()
        data = resp.json()
        return str(data["data"][0]["format_list"][0]["url"])
    except Exception as e:
        logger.warning("encode_metrics_media_decode: MMS getvideoinfo 失败 mms_vid=%s: %s", vid[:80], e)
        return None


def _is_already_resolved_video_ref(s: str) -> bool:
    t = str(s).strip()
    if not t:
        return True
    low = t.lower()
    if low.startswith(("http://", "https://", "s3://", "hf://")):
        return True
    if t.startswith("/") or (len(t) > 2 and t[1] == ":"):
        return True
    return False


def _resolve_one_to_url(token: str) -> Optional[str]:
    t = str(token).strip()
    if not t:
        return None
    if _is_already_resolved_video_ref(t):
        return t
    return mms_get_playable_url(t)


def _download_video_url_limited(url: str, *, max_bytes: int) -> Optional[bytes]:
    u = str(url).strip()
    if not u:
        return None
    try:
        import requests

        r = requests.get(u, stream=True, timeout=(15, 120))
        r.raise_for_status()
        chunks: List[bytes] = []
        n = 0
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if not chunk:
                continue
            chunks.append(chunk)
            n += len(chunk)
            if n >= max_bytes:
                break
        return b"".join(chunks) if chunks else None
    except Exception as e:
        logger.debug("encode_metrics_media_decode: http video download failed url=%s err=%s", u[:120], e)
        return None


def _ensure_dtc_token_in_env() -> None:
    if os.environ.get(AUTH_TOKEN_ENV, "").strip():
        return
    try:
        from app.infra.config import settings

        t = (settings.datatoolchain_auth_token or "").strip()
        if t:
            os.environ[AUTH_TOKEN_ENV] = t
    except Exception:
        pass


def _import_storage():
    try:
        from datatoolchain import storage as dtc_storage
    except ImportError as e:
        raise RuntimeError(
            "DataToolChain 未安装，无法服务端解码媒体。请安装 datatoolchain（及 Pillow）。"
        ) from e
    return dtc_storage


def _get_project_id() -> int:
    raw = os.environ.get(PROJECT_ID_ENV)
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return DEFAULT_DATATOOLCHAIN_PROJECT_ID


def _get_auth_token() -> str:
    _ensure_dtc_token_in_env()
    token = os.environ.get(AUTH_TOKEN_ENV, "").strip()
    if not token:
        raise RuntimeError(f"未设置 {AUTH_TOKEN_ENV}，且 Settings 中无 datatoolchain_auth_token。")
    return token


def _get_dataset_storage(dataset_id: int, commit_id: str, proxy_cache_pool: str):
    storage = _import_storage()
    key = (dataset_id, commit_id, proxy_cache_pool)
    if key in _STORAGE_CACHE:
        return _STORAGE_CACHE[key]
    data_sto = storage.DatasetStorage.create_io_storage(
        project_id=_get_project_id(),
        dataset_id=dataset_id,
        commit_id=commit_id,
        use_auth_token=_get_auth_token(),
        proxy_cache_pool=proxy_cache_pool,
    )
    _STORAGE_CACHE[key] = data_sto
    return data_sto


def _dtc_head_content(dataset_id: int, item_key: str, commit_id: str, proxy_cache_pool: str) -> None:
    sto = _get_dataset_storage(dataset_id, commit_id, proxy_cache_pool)
    sto.head_content(item_key)


def _dtc_get_bytes(dataset_id: int, item_key: str, commit_id: str, proxy_cache_pool: str) -> bytes:
    sto = _get_dataset_storage(dataset_id, commit_id, proxy_cache_pool)
    return sto.get_content(item_key)


def _resolve_item_key_for_storage(
    item_key: str, delivery_meta: Mapping[str, Any], raw_dir: Any
) -> str:
    """与 ``datasets.compass.delivery_meta_media._resolve_item_key_for_storage`` 对齐。"""
    key = str(item_key).strip().replace("\\", "/")
    dataset_id = delivery_meta.get("dataset_id")
    if dataset_id == "s3" or str(dataset_id).lower() == "s3":
        return key
    if str(dataset_id).lower() == "mms":
        return key

    if raw_dir is None:
        return key
    idir = str(raw_dir).strip().replace("\\", "/")
    if not idir:
        return key
    if idir == "using_jsonl_value":
        return key

    if idir.startswith("remove_"):
        prefix_to_remove = idir[7:]
        if prefix_to_remove and key.startswith(prefix_to_remove):
            key = key[len(prefix_to_remove) :].lstrip("/")
        return key

    if key.startswith(idir):
        return key
    return f"{idir.rstrip('/')}/{key.lstrip('/')}"


def _base_dir_for_media(delivery_meta: Mapping[str, Any], media: str) -> Any:
    """与 ``datasets.compass.delivery_meta_media._base_dir_for_media`` 对齐。"""
    m = str(media).lower()
    if m == "image":
        return delivery_meta.get("image_dir")
    if m == "video":
        v = delivery_meta.get("video_dir")
        return delivery_meta.get("image_dir") if v is None else v
    if m == "audio":
        v = delivery_meta.get("audio_dir")
        return delivery_meta.get("image_dir") if v is None else v
    raise ValueError(f"media 须为 image/video/audio，收到 {media!r}")


def load_media_bytes_from_delivery_meta(
    item_key: str,
    delivery_meta: Mapping[str, Any],
    *,
    media: str = "image",
) -> bytes:
    """按 delivery_meta 从 DataToolChain 读取原始字节；``media`` 决定 ``image_dir``/``video_dir``/``audio_dir`` 前缀（与 datasets 对齐）。"""
    m = str(media).lower()
    if m not in ("image", "video", "audio"):
        raise ValueError(f"media 须为 image/video/audio，收到 {media!r}")
    if delivery_meta_is_text_text_schema(delivery_meta):
        raise ValueError(
            'delivery_meta 中 dataset_id 与 commit_id 均为占位符 "text"，无 DTC 存储，不能经 DataToolChain 拉取媒体'
        )
    dataset_id = delivery_meta.get("dataset_id")
    commit_id = str(delivery_meta.get("commit_id") or "")
    raw_dir = _base_dir_for_media(delivery_meta, m)
    key = _resolve_item_key_for_storage(str(item_key), delivery_meta, raw_dir)

    if str(dataset_id).lower() == "mms":
        raise NotImplementedError("dataset_id=mms 请走 MMS 专用链路，encode_metrics 服务端解码跳过")

    is_s3 = dataset_id == "s3" or str(dataset_id).lower() == "s3"
    if is_s3:
        proxy_cache_pool = S3_DEFAULT_PROXY_CACHE_POOL
        item_key_new = key
        resolved_id: Optional[int] = None
        resolved_commit = commit_id
        for source in S3_SOURCE_MAPPING:
            prefix = str(source["prefix"])
            if key.startswith(prefix):
                resolved_id = int(source["dataset_id"])
                resolved_commit = str(source["commit_id"])
                item_key_new = key[len(prefix) :]
                break
        if resolved_id is None:
            try:
                resolved_id = int(dataset_id)  # type: ignore[arg-type]
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"S3 路径未匹配已知前缀且 dataset_id 非整数: item_key={key[:120]!r}"
                ) from e
        return _dtc_get_bytes(resolved_id, item_key_new, resolved_commit, proxy_cache_pool)

    proxy_cache_pool = "llvm_train"
    did_int = int(dataset_id)  # type: ignore[arg-type]
    _dtc_head_content(did_int, key, commit_id, proxy_cache_pool)
    return _dtc_get_bytes(did_int, key, commit_id, proxy_cache_pool)


def _audio_pseudo_wh_from_bytes(data: bytes) -> Optional[Tuple[int, int]]:
    """
    无 soundfile 等硬依赖时：优先用标准库 ``wave`` 解析 WAV 时长；
    若已安装 ``soundfile`` 则尝试更多格式。返回 ``(1024, h)``，使 ``w*h/1024`` 近似按秒 ×50 的「占位视觉 token」量纲，
    供 ``_synthetic_masks_from_text_and_images`` 与视频帧尺寸列表混用（encode 指标量级用）。
    """
    if not data:
        return None
    dur_sec: Optional[float] = None
    try:
        import wave

        with wave.open(io.BytesIO(data), "rb") as wf:
            nframes = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0 and nframes > 0:
                dur_sec = nframes / float(rate)
    except Exception:
        pass
    if dur_sec is None or dur_sec <= 0:
        try:
            import soundfile as sf  # type: ignore[import-untyped]

            info = sf.info(io.BytesIO(data))
            if info.duration and info.duration > 0:
                dur_sec = float(info.duration)
        except Exception:
            return None
    if dur_sec is None or dur_sec <= 0:
        return None
    h = max(1, min(65535, int(dur_sec * 50)))
    return (1024, h)


def _pil_size_from_bytes(data: bytes) -> Optional[Tuple[int, int]]:
    try:
        import PIL.Image
    except ImportError:
        logger.warning("encode_metrics_media_decode: Pillow 未安装，跳过图片解码")
        return None
    try:
        img = PIL.Image.open(io.BytesIO(data)).convert("RGB")
        w, h = img.size
        if w > 0 and h > 0:
            return (w, h)
    except Exception as e:
        logger.debug("encode_metrics_media_decode: PIL decode failed: %s", e)
    return None


def _video_suffix_from_key(key: str) -> str:
    lower = (key or "").lower()
    for ext in (".mp4", ".webm", ".mkv", ".mov", ".avi"):
        if lower.endswith(ext):
            return ext
    return ".mp4"


def _video_frame_sizes_decord(tmp_path: str, max_frames: int) -> List[Tuple[int, int]]:
    try:
        import decord  # type: ignore
    except ImportError:
        return []
    try:
        decord.bridge.set_bridge("native")
    except Exception:
        pass
    try:
        vr = decord.VideoReader(tmp_path)
        n = min(len(vr), max(1, max_frames))
        out: List[Tuple[int, int]] = []
        for i in range(n):
            frame = vr[i]
            arr = frame.asnumpy()
            if arr is not None and arr.ndim >= 2:
                h, w = int(arr.shape[0]), int(arr.shape[1])
                if w > 0 and h > 0:
                    out.append((w, h))
        return out
    except Exception as e:
        logger.debug("encode_metrics_media_decode: decord decode failed: %s", e)
        return []


def _video_frame_sizes_cv2(tmp_path: str, max_frames: int) -> List[Tuple[int, int]]:
    try:
        import cv2
    except ImportError:
        return []
    cap = None
    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return []
        out: List[Tuple[int, int]] = []
        n = max(1, max_frames)
        for _ in range(n):
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if frame.ndim >= 2:
                h, w = int(frame.shape[0]), int(frame.shape[1])
                if w > 0 and h > 0:
                    out.append((w, h))
        return out
    except Exception as e:
        logger.debug("encode_metrics_media_decode: OpenCV decode failed: %s", e)
        return []
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def _video_frame_sizes_imageio(tmp_path: str, max_frames: int) -> List[Tuple[int, int]]:
    nmax = max(1, max_frames)
    try:
        import imageio.v3 as iio

        out: List[Tuple[int, int]] = []
        for idx, frame in enumerate(iio.imiter(tmp_path)):
            if idx >= nmax:
                break
            if frame is not None and getattr(frame, "ndim", 0) >= 2:
                h, w = int(frame.shape[0]), int(frame.shape[1])
                if w > 0 and h > 0:
                    out.append((w, h))
        if out:
            return out
    except Exception as e:
        logger.debug("encode_metrics_media_decode: imageio v3 imiter failed: %s", e)
    try:
        import imageio.v2 as iio2

        reader = iio2.get_reader(tmp_path, "ffmpeg")
        out2: List[Tuple[int, int]] = []
        try:
            for i in range(nmax):
                try:
                    frame = reader.get_data(i)
                except Exception:
                    break
                if frame is not None and getattr(frame, "ndim", 0) >= 2:
                    h, w = int(frame.shape[0]), int(frame.shape[1])
                    if w > 0 and h > 0:
                        out2.append((w, h))
        finally:
            try:
                reader.close()
            except Exception:
                pass
        return out2
    except Exception as e:
        logger.debug("encode_metrics_media_decode: imageio v2 ffmpeg failed: %s", e)
    return []


def _video_frame_sizes_from_bytes(data: bytes, *, max_frames: int, filename_hint: str = "") -> List[Tuple[int, int]]:
    if not data:
        return []
    tmp_path: Optional[str] = None
    try:
        suf = _video_suffix_from_key(filename_hint)
        with tempfile.NamedTemporaryFile(suffix=suf, delete=False) as f:
            f.write(data)
            tmp_path = f.name

        for name, fn in (
            ("decord", _video_frame_sizes_decord),
            ("opencv", _video_frame_sizes_cv2),
            ("imageio", _video_frame_sizes_imageio),
        ):
            sizes = fn(tmp_path, max_frames)
            if sizes:
                logger.debug(
                    "encode_metrics_media_decode: video frames via %s count=%s",
                    name,
                    len(sizes),
                )
                return sizes

        logger.debug(
            "encode_metrics_media_decode: no video backend produced frames (decord/opencv/imageio)"
        )
        return []
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _media_path_from_item(x: Any) -> Optional[str]:
    """从 HF Video / Energon struct 或纯字符串取出存储相对路径或 URL。"""
    if x is None:
        return None
    if isinstance(x, AbstractMapping):
        p = x.get("path") or x.get("url") or x.get("key") or x.get("file")
        if p is None:
            return None
        s = str(p).strip()
        return s or None
    if isinstance(x, bytes):
        s = x.decode("utf-8", errors="replace").strip()
        return s or None
    if isinstance(x, str):
        s = x.strip()
        return s or None
    return None


def _normalize_str_list(v: Any) -> List[str]:
    """统一 Parquet/pyarrow 行内 images/videos 列。

    常见形态：SIMS-VSI / Energon 等 **list[str]**（相对 AIS 存储键，如 ``train/001252/xxx.mp4``）；
    或 HF **list[struct]**（``path`` / ``file`` 等字段）；单 struct、JSON 字符串、numpy 亦兼容。
    """
    if v is None:
        return []
    if hasattr(v, "tolist") and not isinstance(v, (str, bytes)):
        try:
            v = v.tolist()
        except Exception:
            pass
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return []
        if s.startswith(("[", "{")):
            try:
                parsed = json.loads(s)
            except json.JSONDecodeError:
                return [s]
            return _normalize_str_list(parsed)
        return [s]
    if isinstance(v, AbstractMapping):
        p = _media_path_from_item(v)
        return [p] if p else []
    if isinstance(v, (list, tuple)):
        out: List[str] = []
        for x in v:
            p = _media_path_from_item(x)
            if p:
                out.append(p)
                continue
            if x is not None and not isinstance(x, AbstractMapping):
                t = str(x).strip()
                if t:
                    out.append(t)
        if not out and v:
            logger.debug(
                "encode_metrics_media_decode: _normalize_str_list got %s items but no path "
                "(first type=%s first=%r)",
                len(v),
                type(v[0]).__name__,
                v[0],
            )
        return out
    return []


STUDIO_PREVIEW_MAX_BYTES_DEFAULT = 35 * 1024 * 1024


def studio_preview_max_bytes() -> int:
    raw = os.environ.get("STUDIO_PREVIEW_MEDIA_MAX_BYTES", "").strip()
    if raw:
        try:
            return max(1024 * 1024, min(int(raw), 128 * 1024 * 1024))
        except ValueError:
            pass
    return STUDIO_PREVIEW_MAX_BYTES_DEFAULT


def infer_studio_media_mode_for_field(
    field: str, record_profile: Optional[str] = None
) -> Optional[str]:
    """Data Studio：根据列名（及可选 record_profile）推断 image / video / audio；无法推断则 None。"""
    f = str(field or "").strip().lower()
    if f in ("images", "image", "image_path", "img_path", "exact_path"):
        return "image"
    if f in ("videos", "video", "vid", "mms_vid"):
        return "video"
    if f in ("audio", "audios"):
        return "audio"
    rp = str(record_profile or "").strip().lower()
    if rp == "multimodal":
        if f.endswith("_image") or f.endswith("_img") or "image" in f:
            return "image"
        if "video" in f or f.endswith("_vid"):
            return "video"
        if "audio" in f:
            return "audio"
    return None


def fetch_studio_preview_media(
    row: Mapping[str, Any],
    field: str,
    delivery_meta: Mapping[str, Any],
    *,
    media: str,
    array_index: int = 0,
    max_bytes: Optional[int] = None,
) -> Tuple[bytes, str]:
    """
    Data Studio 懒加载：按行 + delivery_meta（含 overlay）拉取单路媒体字节。

    Raises:
        ValueError: 业务错误，由路由映射为 4xx（code 见 ``args[0]`` 或消息关键词）。
    """
    cap = max_bytes if max_bytes is not None else studio_preview_max_bytes()
    m = str(media).lower().strip()
    if m not in ("image", "video", "audio"):
        raise ValueError("invalid_media")

    fk = str(field or "").strip()
    if not fk:
        raise ValueError("invalid_field")
    if fk not in row:
        raise ValueError("field_missing")

    raw_cell = row[fk]
    keys = _normalize_str_list(raw_cell)
    if not keys:
        raise ValueError("empty_media_keys")

    if array_index < 0 or array_index >= len(keys):
        raise ValueError("array_index_out_of_range")

    item_key = str(keys[array_index]).strip()
    if not item_key:
        raise ValueError("empty_item_key")

    dm_eff = overlay_delivery_meta_from_row(delivery_meta, row)
    if delivery_meta_is_text_text_schema(dm_eff):
        raise ValueError("text_text_schema")

    dtc_ok = delivery_meta_supports_dtc_fetch(dm_eff)
    mms_ok = delivery_meta_supports_mms_fetch(dm_eff)

    data: Optional[bytes] = None

    if m == "image":
        if not dtc_ok:
            raise ValueError("image_requires_dtc")
        try:
            data = load_media_bytes_from_delivery_meta(item_key, dm_eff, media="image")
        except NotImplementedError as e:
            raise ValueError("mms_image_not_supported") from e
    elif m == "video":
        if mms_ok:
            play_url = _resolve_one_to_url(item_key)
            if not play_url:
                raise ValueError("mms_resolve_url_failed")
            data = _download_video_url_limited(play_url, max_bytes=cap)
            if not data:
                raise ValueError("mms_download_failed")
        elif dtc_ok:
            try:
                data = load_media_bytes_from_delivery_meta(item_key, dm_eff, media="video")
            except NotImplementedError as e:
                raise ValueError("video_backend_error") from e
        else:
            raise ValueError("video_no_backend")
    else:
        if not dtc_ok:
            raise ValueError("audio_requires_dtc")
        data = load_media_bytes_from_delivery_meta(item_key, dm_eff, media="audio")

    if not data:
        raise ValueError("empty_payload")
    if len(data) > cap:
        raise ValueError("payload_too_large")

    path_hint = item_key.split("?")[0]
    ct, _ = mimetypes.guess_type(path_hint)
    if not ct:
        if m == "image":
            ct = "image/jpeg"
        elif m == "video":
            ct = "video/mp4"
        else:
            ct = "audio/wav"
    return data, ct


def delivery_meta_supports_dtc_fetch(dm: Mapping[str, Any]) -> bool:
    if not dm:
        return False
    if delivery_meta_is_text_text_schema(dm):
        return False
    did = dm.get("dataset_id")
    cid = dm.get("commit_id")
    if str(did).lower() == "mms":
        return False
    if did == "s3" or str(did).lower() == "s3":
        return bool(cid) or True
    if _is_using_jsonl_token(did) or _is_using_jsonl_token(cid):
        return True
    try:
        int(did)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return bool(str(cid or "").strip())


def delivery_meta_supports_mms_fetch(dm: Mapping[str, Any]) -> bool:
    """MMS 数据集：用 ``mms_vid`` 等换直链后 HTTP 拉流，不经过 DataToolChain。"""
    if not dm:
        return False
    return str(dm.get("dataset_id") or "").lower() == "mms"


def decode_row_media_sizes(
    row: Mapping[str, Any],
    delivery_meta: Mapping[str, Any],
    task_type: str,
    *,
    max_images_per_row: int = 4,
    max_video_frames: int = 32,
    max_video_download_bytes: int = 32 * 1024 * 1024,
) -> List[Tuple[int, int]]:
    """
    从行内路径或 ``mms_vid`` 拉取媒体并解码，返回 (width, height) 列表。
    AIS/S3 经 DataToolChain；``dataset_id=mms`` 时视频经 MMS 换链 + HTTP 拉流。失败返回 []。
    配置级 ``text``/``text`` 直接返回 []；``using_jsonl_value`` 与空目录/id 先与 ``row`` 合并再解码。
    """
    if delivery_meta_is_text_text_schema(delivery_meta):
        return []
    dm_eff = overlay_delivery_meta_from_row(delivery_meta, row)
    if delivery_meta_is_text_text_schema(dm_eff):
        return []
    dtc_ok = delivery_meta_supports_dtc_fetch(dm_eff)
    mms_ok = delivery_meta_supports_mms_fetch(dm_eff)
    if not dtc_ok and not mms_ok:
        return []
    tt = str(task_type or "").lower()
    is_video_task = "video" in tt

    sizes: List[Tuple[int, int]] = []

    # 图片仅走 DataToolChain（dataset_id=mms 时不在此拉图）
    if dtc_ok:
        for col in ("images", "image", "image_path", "img_path", "exact_path"):
            for key in _normalize_str_list(row.get(col)):
                if len(sizes) >= max_images_per_row:
                    break
                try:
                    raw = load_media_bytes_from_delivery_meta(key, dm_eff, media="image")
                except Exception as e:
                    logger.debug("encode_metrics_media_decode: fetch image key=%s err=%s", key[:80], e)
                    continue
                wh = _pil_size_from_bytes(raw)
                if wh:
                    sizes.append(wh)
            if sizes:
                break

    video_keys: List[str] = []
    for col in ("videos", "video", "vid"):
        video_keys.extend(_normalize_str_list(row.get(col)))

    # MMS 视频：优先 mms_vid，与 mms_video_streaming._pick_mms_source_column 一致
    if mms_ok:
        for col in ("mms_vid", "videos", "video", "vid"):
            tokens = _normalize_str_list(row.get(col))
            if not tokens:
                continue
            for token in tokens[:1]:
                play_url = _resolve_one_to_url(token)
                if not play_url:
                    continue
                raw = _download_video_url_limited(play_url, max_bytes=max_video_download_bytes)
                if raw:
                    sizes.extend(
                        _video_frame_sizes_from_bytes(
                            raw,
                            max_frames=max_video_frames,
                            filename_hint=str(play_url)[:256],
                        )
                    )
                    return sizes

    if dtc_ok and (is_video_task or video_keys):
        for vk in video_keys[:1]:
            try:
                raw = load_media_bytes_from_delivery_meta(vk, dm_eff, media="video")
            except Exception as e:
                logger.debug("encode_metrics_media_decode: fetch video key=%s err=%s", vk[:80], e)
                continue
            v_sizes = _video_frame_sizes_from_bytes(
                raw, max_frames=max_video_frames, filename_hint=vk
            )
            sizes.extend(v_sizes)
            break

    is_audio_task = "audio" in tt
    audio_keys: List[str] = []
    for col in ("audio", "audios"):
        audio_keys.extend(_normalize_str_list(row.get(col)))
    if dtc_ok and (is_audio_task or audio_keys):
        for ak in audio_keys[:1]:
            try:
                raw_a = load_media_bytes_from_delivery_meta(ak, dm_eff, media="audio")
            except Exception as e:
                logger.debug("encode_metrics_media_decode: fetch audio key=%s err=%s", ak[:80], e)
                continue
            awh = _audio_pseudo_wh_from_bytes(raw_a)
            if awh:
                sizes.append(awh)
            break

    return sizes


def resolve_media_decode_max_rows(
    metadata_json: Optional[Mapping[str, Any]],
    parquet_sample_count: int,
) -> int:
    """
    媒体解码行数上限。默认与本次 Parquet reservoir 抽样数 ``parquet_sample_count`` 一致（上限 2048），
    使「需要解码才能出图侧统计」的样本在聚合时与抽样集合对齐，避免混入行级无图启发式带来的偏差。

    环境变量 ``ENCODE_METRICS_MEDIA_DECODE_MAX_ROWS``、``metadata_json.encode_metrics_media_decode_max_rows``
    仍可显式压低以控成本（此时聚合仅代表「已解码子集 + 其余行启发式」的混合，图相关均值/直方图可能偏）。
    """
    cap = 2048
    k = max(0, min(int(parquet_sample_count), cap))
    env = os.environ.get("ENCODE_METRICS_MEDIA_DECODE_MAX_ROWS", "").strip()
    if env:
        try:
            return max(0, min(int(env), cap))
        except ValueError:
            pass
    meta = metadata_json or {}
    if "encode_metrics_media_decode_max_rows" in meta:
        try:
            n = int(meta["encode_metrics_media_decode_max_rows"])
        except (TypeError, ValueError):
            n = k
    else:
        n = k
    return max(0, min(n, cap))


def media_decode_enabled(metadata_json: Optional[Mapping[str, Any]]) -> bool:
    env = os.environ.get("ENCODE_METRICS_MEDIA_DECODE", "").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    if env in ("1", "true", "yes", "on"):
        return True
    meta = metadata_json or {}
    v = meta.get("encode_metrics_media_decode")
    if v is False:
        return False
    if v is True:
        return True
    return True
