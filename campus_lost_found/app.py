
import os
import re
import sys
import unicodedata
import campus_service as service
import secrets
import hashlib
import hmac
import math
import base64
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from io import BytesIO
from threading import Lock, Timer
from collections import OrderedDict
from time import sleep, time, perf_counter

import requests

from flask import (
    Flask, g, has_request_context,
    abort,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session,
    jsonify,
    Response,
    send_file,
)

from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import check_password_hash
from werkzeug.utils import secure_filename

from publish_assistant import publish_suggestions


# ============================================================
# 1. 本地环境配置
# ============================================================

def load_local_env():
    """读取项目外部的 .env，不覆盖系统中已有的环境变量。

    优先使用 LOST_FOUND_ENV_FILE，其次使用用户主目录下的
    .campus_lost_found.env。密钥不随项目目录打包。
    """
    candidates = [
        (os.environ.get("LOST_FOUND_ENV_FILE") or "").strip(),
        os.path.join(os.path.expanduser("~"), ".campus_lost_found.env"),
    ]
    env_path = next(
        (path for path in candidates if path and os.path.isfile(path)),
        None,
    )

    if not env_path:
        return

    try:
        with open(env_path, "r", encoding="utf-8-sig") as f:
            for raw_line in f:
                line = raw_line.strip()

                if not line or line.startswith("#"):
                    continue

                if line.startswith("export "):
                    line = line[7:].strip()

                if "=" not in line:
                    continue

                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()

                if (
                    len(value) >= 2
                    and value[0] == value[-1]
                    and value[0] in ("'", '"')
                ):
                    value = value[1:-1]

                if key and key not in os.environ:
                    os.environ[key] = value

    except OSError as exc:
        print("读取环境配置文件失败：", exc)


load_local_env()

SUPABASE_URL = (
    os.environ.get("SUPABASE_URL") or ""
).strip().rstrip("/")

SUPABASE_KEY = (
    os.environ.get("SUPABASE_KEY") or ""
).strip()

SUPABASE_BUCKET = (
    os.environ.get("SUPABASE_BUCKET") or "uploads"
).strip()

ADMIN_USERNAME = (os.environ.get("ADMIN_USERNAME") or "").strip()
ADMIN_PASSWORD = (os.environ.get("ADMIN_PASSWORD") or "").strip()
ADMIN_PASSWORD_HASH = (os.environ.get("ADMIN_PASSWORD_HASH") or "").strip()

SESSION_COOKIE_SECURE = (os.environ.get("SESSION_COOKIE_SECURE") or "").strip().lower() in {
    "1", "true", "yes", "on",
}
if not os.environ.get("SESSION_COOKIE_SECURE"):
    SESSION_COOKIE_SECURE = bool(
        os.environ.get("RENDER") or os.environ.get("RENDER_SERVICE_ID")
    )

SECRET_KEY = (os.environ.get("SECRET_KEY") or "").strip()
if not SECRET_KEY:
    if os.environ.get("PORT") or os.environ.get("RENDER") or os.environ.get("RENDER_SERVICE_ID"):
        raise RuntimeError(
            "SECRET_KEY 未配置：请在部署环境变量中设置强随机 SECRET_KEY。"
        )
    SECRET_KEY = secrets.token_hex(32)

FEATURE_TICKET_SECRET = (
    os.environ.get("FEATURE_TICKET_SECRET") or ""
).strip() or SECRET_KEY

# 阶段一：动态特征缓存 / 双通道检索 / 站内通知（不改变原业务表结构）
FEATURE_TABLE = "item_features"
NOTIFICATION_TABLE = "notifications"
FEATURE_MODEL_VERSION = "dinov2-small+minilm-l12+letterbox224+v1"
FEATURE_VECTOR_DIM = 384
FEATURE_BATCH_LIMIT = 8
FEATURE_TICKET_TTL = 900
FEATURE_TEXT_LOW = 0.55
FEATURE_TEXT_HIGH = 0.95
FEATURE_VISION_LOW = 0.20
FEATURE_VISION_HIGH = 0.85
# 第三轮 B* 可选路径：标准裁剪（shortest 256 → center crop 224）的 DINOv2 全局 CLS。
# 旧补边特征与旧向量字段保持不变；新字段独立写入，默认排序仍为 v4。
FEATURE_STD_VERSION = "dinov2-small-std256c224+v1"
# 第五轮：H = MiniLM 全池召回 + 预计算 M3E 512 维重排（Render 免费实例只读预计算向量，不加载 torch）。
FEATURE_M3E_TABLE = "item_text_m3e"
FEATURE_M3E_MODEL = "moka-ai/m3e-small"
FEATURE_M3E_REVISION = (os.environ.get("M3E_MODEL_REVISION") or "phase4-cache-20261219").strip()
FEATURE_M3E_PREP = "m3e-small:meanpool:prefix=物品名称：/物品描述：:L2:v1"
FEATURE_M3E_VERSION = f"{FEATURE_M3E_MODEL}@{FEATURE_M3E_REVISION}+{FEATURE_M3E_PREP}"
M3E_TEXT_LOW = 0.75
M3E_TEXT_HIGH = 0.97
M3E_VECTOR_DIM = 512
H_B_LAMBDA = 0.5
H_B_CONST = 13.0572
MATCH_RANK_MODES = {"v4", "bstar", "h"}
B_STAR_LAMBDA = 0.5
B_STAR_B = 10.2168956
ENABLE_H = (os.environ.get("ENABLE_H") or "0").strip().lower() in {"1", "true", "on", "yes"}
H_FALLBACK = (os.environ.get("H_FALLBACK") or "bstar").strip().lower()
if H_FALLBACK not in {"bstar", "v4"}:
    H_FALLBACK = "bstar"
# 第五轮实验结论：新版动态加权未通过验证门槛，服务端保持固定权重；此变量保留为显式回退标识，
# 任何非 fixed 值都强制回退 fixed（避免部署环境误设后出现未验证的排序行为）。
MATCH_WEIGHT_MODE = (os.environ.get("MATCH_WEIGHT_MODE") or "fixed").strip().lower()
if MATCH_WEIGHT_MODE != "fixed":
    MATCH_WEIGHT_MODE = "fixed"
# 第四轮（6.2.1）服务端策略配置表：页面默认、API 默认、特征补齐后重算、自动通知共用同一份配置。
# 页面 / API 上个人携带的 rank= 临时参数只影响该浏览者本次请求，不改变通知策略，并在界面标注“实验模式”。
MATCH_POLICY_VERSION = "policy5-v1"
DEFAULT_RANK_MODE = (os.environ.get("MATCH_RANK_MODE") or "v4").strip().lower()
if DEFAULT_RANK_MODE not in MATCH_RANK_MODES:
    DEFAULT_RANK_MODE = "v4"
RANK_POLICIES = {
    "v4": {
        "rank_mode": "v4",
        "name": "V4 旧版：补边视觉 + MiniLM 文本 + 地点 L0",
        "recall_text": "minilm",
        "rerank_text": "minilm",
        "text_model_version": "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
        "text_thresholds": (FEATURE_TEXT_LOW, FEATURE_TEXT_HIGH),
        "vision_view": "letterbox",
        "vision_preprocess": "letterbox224",
        "vision_thresholds": (FEATURE_VISION_LOW, FEATURE_VISION_HIGH),
        "location_policy": "L0",
        "mapping": "linear",
        "m2": False,
        "m2_lambda": 0.0,
        "m2_b": 0.0,
    },
    "bstar": {
        "rank_mode": "bstar",
        "name": "B* 第四轮：标准裁剪视觉 + MiniLM 文本 + 地点 L4 + M2",
        "recall_text": "minilm",
        "rerank_text": "minilm",
        "text_model_version": "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
        "text_thresholds": (FEATURE_TEXT_LOW, FEATURE_TEXT_HIGH),
        "vision_view": "std",
        "vision_preprocess": FEATURE_STD_VERSION,
        "vision_thresholds": (FEATURE_VISION_LOW, FEATURE_VISION_HIGH),
        "location_policy": "L4",
        "mapping": "linear",
        "m2": True,
        "m2_lambda": B_STAR_LAMBDA,
        "m2_b": B_STAR_B,
    },
    "h": {
        "rank_mode": "h",
        "name": "H 第五轮：标准裁剪视觉 + MiniLM 召回 + M3E 重排 + 地点 L4 + M2",
        "recall_text": "minilm",
        "rerank_text": "m3e",
        "text_model_version": FEATURE_M3E_MODEL,
        "text_thresholds": (M3E_TEXT_LOW, M3E_TEXT_HIGH),
        "vision_view": "std",
        "vision_preprocess": FEATURE_STD_VERSION,
        "vision_thresholds": (FEATURE_VISION_LOW, FEATURE_VISION_HIGH),
        "location_policy": "L4",
        "mapping": "linear",
        "m2": True,
        "m2_lambda": H_B_LAMBDA,
        "m2_b": H_B_CONST,
    },
}
# C* 需要 M3E 同时承担全池召回，仍属研究分支；请求 cstar 时回退 B*。
RESEARCH_RANK_FALLBACK = {"cstar": "bstar"}
H_ALIASES = {"h", "hstar"}


def get_rank_policy(requested=None, *, for_notification=False):
    """解析生效策略。通知/后台重算永远用服务端默认；前台 URL 的 rank 参数仅本次生效。

    第五轮：h/hstar 归一到 h；ENABLE_H=0 时整次回退到 H_FALLBACK（默认 bstar）并记录原因。
    """
    raw = "" if requested is None else str(requested).strip().lower()
    req = raw
    fallback = None
    if for_notification:
        mode = DEFAULT_RANK_MODE
        req = ""
        raw = ""
    else:
        if req in H_ALIASES:
            req = "h"
        if req in RESEARCH_RANK_FALLBACK:
            fallback = "research_model_unavailable:" + req
            req = RESEARCH_RANK_FALLBACK[req]
        if req in RANK_POLICIES:
            mode = req
        else:
            if req:
                fallback = fallback or "unknown_rank_mode"
            mode = DEFAULT_RANK_MODE
            req = ""
    if mode == "h" and not ENABLE_H:
        fallback = fallback or "h_disabled"
        mode = H_FALLBACK
    policy = dict(RANK_POLICIES[mode])
    policy["requested_rank"] = raw or None
    policy["requested_mode"] = (raw if (raw and raw not in ("hstar",)) else ("h" if raw in H_ALIASES else raw)) or mode
    policy["experiment"] = bool(raw and raw != DEFAULT_RANK_MODE)
    policy["fallback"] = fallback
    policy["server_default"] = DEFAULT_RANK_MODE
    policy["policy_version"] = MATCH_POLICY_VERSION
    return policy


def _policy_signature(mode):
    """缓存键用的策略签名：文本模型/阈值/视觉预处理/地点策略/M2 参数/策略版本。"""
    p = RANK_POLICIES.get(mode) or RANK_POLICIES["v4"]
    return (p["rank_mode"], p["recall_text"], p["rerank_text"], p["text_model_version"],
            p["text_thresholds"], p["vision_preprocess"], p["location_policy"], p["mapping"],
            p["m2"], p["m2_lambda"], p["m2_b"], MATCH_POLICY_VERSION,
            FEATURE_M3E_VERSION if p["rerank_text"] == "m3e" else None,
            VISUAL_RECALL_K if mode in ("bstar","h") else 0,
            H_MINI_SHARE if mode == "h" else 0)


def _uses_std_vision(mode):
    return mode in ("bstar", "h")


def _policy_fused(attribute, text, visual, penalty, query_has_image, policy):
    """后端唯一融合入口：API、网页(同公式)、通知/后台重算共用。"""
    if policy.get("m2"):
        mw = _m2_missing_weight(attribute, text, visual, query_has_image)
        fused, base = _fused_score(
            attribute, text, visual, penalty, m2=True, missing_weight=mw,
            m2_lambda=float(policy.get("m2_lambda", B_STAR_LAMBDA)),
            m2_b=float(policy.get("m2_b", B_STAR_B)),
        )
        return fused, base, mw
    fused, base = _fused_score(attribute, text, visual, penalty)
    return fused, base, 0.0
CONFIDENCE_MIN_SCORE = 70.0
CONFIDENCE_MIN_GAP = 10.0
CONFIDENCE_VISUAL_MIN = 70.0
CONFIDENCE_TEXT_MIN = 70.0
CONFIDENCE_ATTRIBUTE_MIN = 80.0
CONFIDENCE_SUPPORT_MIN = 35.0
CONFIDENCE_STRONG_TEXT_MIN = 85.0
NOTIFY_RECENT_HOURS = 48
FEATURE_SELECT_BASE = (
    "item_kind,item_id,source_hash,feature_status,model_version,"
    "text_model,text_dim,name_embedding,description_embedding,vision_dim"
)
FEATURE_SELECT_WITH_IMAGE = (
    FEATURE_SELECT_BASE + ",vision_model,image_embedding"
)
FEATURE_SELECT_BASE_STD = FEATURE_SELECT_BASE + ",std_model_version"
FEATURE_SELECT_WITH_IMAGE_STD = (
    FEATURE_SELECT_WITH_IMAGE + ",image_embedding_std,std_model_version"
)

# Only embeddings are reusable. Read live item status, permissions and source hashes every time.
FEATURE_SELECT_IMAGE = (
    "item_kind,item_id,source_hash,feature_status,model_version,"
    "vision_model,vision_dim,image_embedding"
)
FEATURE_SELECT_IMAGE_STD = (
    "item_kind,item_id,source_hash,feature_status,model_version,"
    "vision_model,vision_dim,image_embedding,image_embedding_std,std_model_version"
)
_match_reads = ThreadPoolExecutor(max_workers=4, thread_name_prefix="match-read")
_notify_jobs = ThreadPoolExecutor(max_workers=1, thread_name_prefix="match-notify")
_cache_lock = Lock()
_pool_generation = {"lost": 0, "found": 0}
_pool_text = {}
_pool_images = OrderedDict()
FEATURE_POOL_SECONDS = 60
IMAGE_CACHE_LIMIT = 128

ALLOWED_EXTENSIONS = {
    "png", "jpg", "jpeg", "gif", "webp"
}

app = Flask(__name__)

app.config.update(
    SECRET_KEY=SECRET_KEY,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=SESSION_COOKIE_SECURE,
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
    MAX_CONTENT_LENGTH=10 * 1024 * 1024,
)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)

Image.MAX_IMAGE_PIXELS = 20_000_000

CATEGORIES = [
    "证件卡类",
    "电子产品",
    "书本文具",
    "日用品",
    "衣物配饰",
    "钥匙门禁",
    "其他",
]

LOST_STATUSES = {"未找回", "匹配中", "已找回"}
FOUND_STATUSES = {"待认领", "匹配中", "已认领"}

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self' blob: 'unsafe-inline' 'wasm-unsafe-eval' https://unpkg.com https://cdn.jsdelivr.net; "
    "worker-src 'self' blob:; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob: https:; "
    "font-src 'self' data:; "
    "connect-src 'self' data: blob: https://*.supabase.co https://unpkg.com https://cdn.jsdelivr.net https://hf-mirror.com; "
    "object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'"
)

last_submit_time = {}
_rate_buckets = {}
_login_failures = {}
_rate_lock = Lock()


def rate_limit(key, limit, window):
    """内存滑动窗口限流；返回 False 表示已超限。"""
    current = time()

    with _rate_lock:
        bucket = _rate_buckets.setdefault(key, [])
        bucket[:] = [stamp for stamp in bucket if current - stamp < window]

        if len(bucket) >= limit:
            return False

        bucket.append(current)

        if len(_rate_buckets) > 2000:
            for stale_key in list(_rate_buckets):
                stamps = _rate_buckets[stale_key]
                if not stamps or current - stamps[-1] > 3600:
                    _rate_buckets.pop(stale_key, None)

    return True


def login_is_locked(ip, limit=5, window=600):
    current = time()

    with _rate_lock:
        stamps = _login_failures.get(ip, [])
        stamps[:] = [stamp for stamp in stamps if current - stamp < window]
        _login_failures[ip] = stamps
        return len(stamps) >= limit


def record_login_failure(ip, window=600):
    current = time()

    with _rate_lock:
        stamps = _login_failures.setdefault(ip, [])
        stamps[:] = [stamp for stamp in stamps if current - stamp < window]
        stamps.append(current)

        if len(_login_failures) > 500:
            for stale_ip in list(_login_failures):
                if not _login_failures[stale_ip]:
                    _login_failures.pop(stale_ip, None)


def clear_login_failures(ip):
    with _rate_lock:
        _login_failures.pop(ip, None)


def csrf_token():
    token = session.get("csrf_token")

    if not token:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token

    return token


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def csrf_protect():
    if request.method != "POST":
        return None

    # Reject large/non-JSON draft requests before Flask parses multipart forms.
    if request.endpoint == "ai_publish":
        if not request.is_json:
            return jsonify(error="请从发布页使用智能填写。"), 415
        if not request.content_length or request.content_length > 450 * 1024:
            return jsonify(error="请缩小图片或精简文字后重试。"), 413

    expected = session.get("csrf_token")
    supplied = (
        request.form.get("csrf_token")
        or request.headers.get("X-CSRF-Token")
        or ""
    )

    if (
        not expected
        or not supplied
        or not supplied.isascii()
        or not hmac.compare_digest(str(expected), str(supplied))
    ):
        if request.path.startswith("/api/"):
            return jsonify({"error": "CSRF validation failed"}), 400

        flash("请求校验失败，请刷新页面后重试。", "error")
        return redirect(url_for("index"))

    return None


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Permissions-Policy",
        "camera=(), microphone=(), geolocation=()",
    )
    response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)

    if request.is_secure:
        response.headers.setdefault(
            "Strict-Transport-Security",
            "max-age=31536000; includeSubDomains",
        )

    if request.path.startswith(("/admin", "/manage", "/detail/", "/api/", "/publish/", "/claims/")):
        response.headers["Cache-Control"] = "no-store"

    return response


@app.errorhandler(413)
def request_too_large(_error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Request body too large"}), 413

    flash("上传内容过大（图片请控制在 10MB 以内）。", "error")
    return redirect(url_for("index"))



# ============================================================
# 2. AI 模型文件代理
#
# 浏览器访问：
# /model-proxy/Xenova/dinov2-small/resolve/main/...
#
# Flask 从上游获取模型文件，下载到临时磁盘后再返回。
# 只允许指定的两个公开模型仓库。
# ============================================================

MODEL_PROXY_UPSTREAM = (
    os.environ.get("MODEL_PROXY_UPSTREAM")
    or "https://hf-mirror.com"
).strip().rstrip("/")

ALLOWED_MODEL_REPOS = (
    "Xenova/dinov2-small",
    "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
)

MODEL_FILE_MAX_BYTES = 250 * 1024 * 1024


def get_model_cache_dir():
    """返回临时模型缓存目录。"""
    cache_dir = os.path.join(
        tempfile.gettempdir(),
        "campus-lost-found-model-cache",
    )
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def get_model_cache_path(model_path):
    """根据模型相对路径生成安全的缓存文件名。"""
    digest = hashlib.sha256(
        model_path.encode("utf-8")
    ).hexdigest()

    extension = os.path.splitext(model_path)[1] or ".bin"

    return os.path.join(
        get_model_cache_dir(),
        digest + extension,
    )


def is_allowed_model_path(model_path):
    """仅允许访问指定仓库的 resolve 路径。"""
    if (
        ".." in model_path.split("/")
        or "\\" in model_path
        or "\x00" in model_path
    ):
        return False

    return any(
        model_path.startswith(repo + "/resolve/")
        for repo in ALLOWED_MODEL_REPOS
    )


def send_cached_model_file(cache_path):
    """从磁盘返回完整文件，由 Flask 正确计算响应长度。"""
    response = send_file(
        cache_path,
        conditional=True,
        max_age=86400,
    )

    response.headers["Cache-Control"] = (
        "public, max-age=86400"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"

    return response


@app.route(
    "/model-proxy/<path:model_path>",
    methods=["GET", "HEAD"],
)
def model_asset_proxy(model_path):
    """下载并缓存允许的模型文件，再返回给浏览器。"""

    if not is_allowed_model_path(model_path):
        return jsonify({
            "error": "Model path not allowed",
        }), 404

    upstream_url = (
        f"{MODEL_PROXY_UPSTREAM}/{model_path}"
    )

    cache_path = get_model_cache_path(model_path)

    # 已缓存且非空的文件直接返回。
    if (
        os.path.isfile(cache_path)
        and os.path.getsize(cache_path) > 0
    ):
        return send_cached_model_file(cache_path)

    # 未缓存时，HEAD 请求只查询上游。
    if request.method == "HEAD":
        try:
            upstream = requests.head(
                upstream_url,
                timeout=(10, 30),
                allow_redirects=True,
                headers={
                    "User-Agent": "campus-lost-found/1.0",
                },
            )

            status = upstream.status_code
            headers = {}

            for name in (
                "Content-Type",
                "Content-Length",
                "Accept-Ranges",
                "ETag",
                "Last-Modified",
            ):
                value = upstream.headers.get(name)
                if value:
                    headers[name] = value

            upstream.close()

            if status >= 400:
                return jsonify({
                    "error": "Model upstream HEAD failed",
                    "upstream_status": status,
                }), 502

            return Response(status=status, headers=headers)

        except requests.RequestException:
            app.logger.exception(
                "模型代理 HEAD 请求失败：%s",
                model_path,
            )

            return jsonify({
                "error": "Model upstream unavailable",
            }), 502

    # 下载到独立临时文件，完成后才替换缓存文件。
    # 这样避免把未下载完整的模型交给浏览器。
    temp_path = (
        cache_path + "." + secrets.token_hex(6) + ".part"
    )

    upstream = None

    try:
        upstream = requests.get(
            upstream_url,
            stream=True,
            allow_redirects=True,
            timeout=(15, 180),
            headers={
                "User-Agent": "campus-lost-found/1.0",
                "Accept-Encoding": "identity",
            },
        )

        if upstream.status_code != 200:
            status = upstream.status_code

            app.logger.warning(
                "模型上游返回 HTTP %s：%s",
                status,
                model_path,
            )

            return jsonify({
                "error": "Model download failed",
                "upstream_status": status,
            }), 502

        # 提前检查文件大小。
        content_length = upstream.headers.get("Content-Length")

        if content_length:
            try:
                if int(content_length) > MODEL_FILE_MAX_BYTES:
                    return jsonify({
                        "error": "Model file exceeds size limit",
                    }), 413
            except ValueError:
                pass

        total_bytes = 0

        with open(temp_path, "wb") as output:
            for chunk in upstream.iter_content(
                chunk_size=64 * 1024,
            ):
                if not chunk:
                    continue

                total_bytes += len(chunk)

                if total_bytes > MODEL_FILE_MAX_BYTES:
                    raise ValueError(
                        "Model file exceeds 250 MiB"
                    )

                output.write(chunk)

        if total_bytes == 0:
            raise ValueError("Upstream returned an empty file")

        # 只有下载完整后才写入正式缓存。
        os.replace(temp_path, cache_path)

        app.logger.info(
            "模型文件已缓存：%s，大小 %s bytes",
            model_path,
            total_bytes,
        )

        return send_cached_model_file(cache_path)

    except ValueError as exc:
        app.logger.warning("模型文件被拒绝：%s", exc)

        return jsonify({
            "error": str(exc),
        }), 413

    except requests.RequestException:
        app.logger.exception(
            "模型下载失败：%s",
            model_path,
        )

        return jsonify({
            "error": "Could not download model from upstream",
        }), 502

    except OSError:
        app.logger.exception("模型缓存磁盘操作失败")

        return jsonify({
            "error": "Could not cache model file",
        }), 500

    finally:
        if upstream is not None:
            upstream.close()

        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


# ============================================================
# 3. 通用工具函数
# ============================================================

def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def require_admin():
    return session.get("is_admin") is True


def generate_manage_code():
    return secrets.token_hex(8).upper()


def manage_code_digest(kind, item_id, manage_code):
    raw = f"{kind}:{item_id}:{manage_code}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def remember_owned_item(kind, item_id, manage_code):
    """在签名会话中只保存管理码摘要，不保存管理码明文。"""
    digest = manage_code_digest(kind, item_id, manage_code)
    owned = list(session.get("owned_items") or [])

    if digest not in owned:
        owned.append(digest)

    session["owned_items"] = owned[-20:]

    # 仅存“类型:ID”用于读取“我的发布”与站内通知；管理权限仍以摘要为准。
    refs = [
        ref for ref in (session.get("owned_refs") or [])
        if isinstance(ref, str)
    ]
    ref = f"{kind}:{int(item_id)}"
    if ref not in refs:
        refs.append(ref)
    session["owned_refs"] = refs[-20:]


def owns_item(kind, item_id, manage_code):
    if not manage_code:
        return False

    digest = manage_code_digest(kind, item_id, manage_code)
    return digest in (session.get("owned_items") or [])


def owned_item_refs():
    """返回当前会话已确认管理权限的 (kind, item_id) 列表。"""
    result = []
    for ref in (session.get("owned_refs") or [])[-20:]:
        if not isinstance(ref, str) or ":" not in ref:
            continue
        kind, raw_id = ref.split(":", 1)
        if kind in {"lost", "found"} and raw_id.isdigit():
            result.append((kind, int(raw_id)))
    return result


def get_owned_items():
    """“我的发布”：只读取当前会话确认过的记录（不暴露联系方式给模板之外）。"""
    items = []
    refs = owned_item_refs()
    for kind in ("lost","found"):
        ids = [str(i) for k,i in refs if k==kind]
        if not ids:
            continue
        rows = sb_select(get_table_name(kind),{"id":"in.("+",".join(ids)+")","order":"id.desc"})
        for item in rows:
            if not owns_item(kind,item["id"],item.get("manage_code")):
                continue
            view = dict(item)
            view.pop("manage_code",None)
            items.append({"kind":kind,"item":view})
    return items


def get_inbox(posts):
    """读取当前会话“我的发布”对应的站内通知，并挂接候选物品摘要。"""
    rows_by_id = {}
    for kind in ("lost","found"):
        ids=[str(r["item"]["id"]) for r in posts if r["kind"]==kind and service.active(r["item"])]
        if not ids:
            continue
        found=sb_select_safe(NOTIFICATION_TABLE,{
            "recipient_kind":"eq."+kind,"recipient_item_id":"in.("+",".join(ids)+")",
            "order":"id.desc","limit":"80"})
        if found is None:
            g.inbox_unavailable=True
        for row in found or []:
            rows_by_id[row["id"]]=row
    rows = sorted(
        rows_by_id.values(),
        key=lambda row: (str(row.get("created_at") or ""), row.get("id") or 0),
        reverse=True,
    )[:80]
    if not rows:
        return []

    wanted = {"lost": set(), "found": set()}
    for row in rows:
        kind = row.get("candidate_kind")
        raw_id = row.get("candidate_id")
        if kind in wanted and str(raw_id).isdigit():
            wanted[kind].add(int(raw_id))

    candidates = {}
    for kind, ids in wanted.items():
        if not ids:
            continue
        found = sb_select(
            get_table_name(kind),
            {
                "select": "id,item_name,status,location,category,event_date,image_url",
                "id": f"in.({','.join(str(i) for i in sorted(ids))})",
            },
        )
        for item in found:
            candidates[f"{kind}:{item.get('id')}"] = item

    for row in rows:
        key = f"{row.get('candidate_kind')}:{row.get('candidate_id')}"
        row["candidate"] = candidates.get(key)
        row["is_unread"] = not row.get("read_at")
        row["recipient"] = f"{row.get('recipient_kind')}:{row.get('recipient_item_id')}"
    return [row for row in rows if service.active(row.get("candidate"))]


def manage_context(**extra):
    """“我的发布”页面统一上下文（保留已有变量，附加我的发布与收件箱）。"""
    posts = verified_posts()
    # Recover recent posts after a service restart without a cron process or a page held open.
    for post in posts:
        if service.active(post["item"]) and _is_recent_item(post["item"]):
            queue_new_item_notifications(post["kind"], post["item"]["id"], recovery=True)
    context = {
        "owned_items": posts,
        "notifications": get_inbox(posts),
        "inbox_unavailable":getattr(g,"inbox_unavailable",False),
        **service_context(posts),
    }
    context.update(extra)
    return context


def admin_credentials_configured():
    return bool(
        ADMIN_USERNAME
        and (ADMIN_PASSWORD or ADMIN_PASSWORD_HASH)
    )


def verify_admin(username, password):
    if not admin_credentials_configured():
        return False

    if not hmac.compare_digest(
        str(username or ""),
        str(ADMIN_USERNAME),
    ):
        return False

    if ADMIN_PASSWORD_HASH:
        try:
            return check_password_hash(ADMIN_PASSWORD_HASH, password)
        except ValueError:
            return False

    return hmac.compare_digest(
        str(password or ""),
        str(ADMIN_PASSWORD),
    )


def get_table_name(kind):
    return "lost_items" if kind == "lost" else "found_items"


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def get_client_ip():
    # ProxyFix 已按可信代理数改写 remote_addr，避免直接信任客户端可伪造的 XFF。
    return request.remote_addr or "unknown"


def is_duplicate_submit(ip, interval=5):
    current = time()

    if len(last_submit_time) > 2000:
        for stale_ip in list(last_submit_time):
            if current - last_submit_time[stale_ip] > 300:
                last_submit_time.pop(stale_ip, None)

    if (
        ip in last_submit_time
        and current - last_submit_time[ip] < interval
    ):
        return True

    last_submit_time[ip] = current
    return False


# ============================================================
# 4. Supabase 数据库操作
# ============================================================

def check_supabase_config():
    return bool(
        SUPABASE_URL
        and SUPABASE_KEY
        and SUPABASE_URL.startswith(("https://", "http://"))
    )


def get_headers(content_type="application/json"):
    return {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": content_type,
    }


def handle_response(response):
    if response.status_code >= 400:
        app.logger.warning(
            "Supabase request failed with HTTP %s",
            response.status_code,
        )
        return None

    if not response.text:
        return None

    try:
        return response.json()
    except ValueError:
        return None


def sb_select(table, params=None, attempts=1, timeout=10):
    # A failed read must not look like a missing item or an empty inbox.
    for _ in range(attempts):
        rows = sb_select_safe(table,params,timeout=timeout)
        if rows is not None:
            return rows
    if has_request_context():
        abort(503)
    return []


def sb_insert(table, data):
    if not check_supabase_config():
        print("Supabase config missing.")
        return None

    url = f"{SUPABASE_URL}/rest/v1/{table}"

    headers = get_headers()
    headers["Prefer"] = "return=representation"

    try:
        response = requests.post(
            url,
            headers=headers,
            json=data,
            timeout=15,
        )
    except requests.RequestException as exc:
        print("Supabase insert request failed:", exc)
        return None

    result = handle_response(response)

    if isinstance(result, list) and result:
        return result[0]

    return None


def sb_update(table, item_id, data):
    if not check_supabase_config():
        print("Supabase config missing.")
        return False

    url = f"{SUPABASE_URL}/rest/v1/{table}"
    params = {"id": f"eq.{item_id}"}

    try:
        response = requests.patch(
            url,
            headers=get_headers(),
            params=params,
            json=data,
            timeout=15,
        )
    except requests.RequestException as exc:
        print("Supabase update request failed:", exc)
        return False

    if response.status_code >= 400:
        print(
            "Supabase update error:",
            response.status_code,
            response.text,
        )
        return False

    return True


def sb_delete(table, item_id):
    if not check_supabase_config():
        print("Supabase config missing.")
        return False

    url = f"{SUPABASE_URL}/rest/v1/{table}"
    params = {"id": f"eq.{item_id}"}

    try:
        response = requests.delete(
            url,
            headers=get_headers(),
            params=params,
            timeout=15,
        )
    except requests.RequestException as exc:
        print("Supabase delete request failed:", exc)
        return False

    if response.status_code >= 400:
        print(
            "Supabase delete error:",
            response.status_code,
            response.text,
        )
        return False

    return True


def sb_select_safe(table, params=None, timeout=6):
    """同 sb_select，但区分“表不存在/请求失败”(None) 与“无记录”([])。"""
    if not check_supabase_config():
        return None

    url = f"{SUPABASE_URL}/rest/v1/{table}"
    query = {"select": "*"}
    if params:
        query.update(params)

    try:
        response = requests.get(
            url,
            headers=get_headers(),
            params=query,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        print("Supabase safe select request failed:", exc)
        return None

    if response.status_code >= 400:
        return None

    try:
        result = response.json()
    except ValueError:
        return None

    return result if isinstance(result, list) else None


def sb_upsert(table, rows, on_conflict=None, timeout=25):
    """幂等 UPSERT；表不存在或失败时返回 False。"""
    if not check_supabase_config():
        return False

    url = f"{SUPABASE_URL}/rest/v1/{table}"
    headers = get_headers()
    headers["Prefer"] = "resolution=merge-duplicates,return=minimal"
    params = {"on_conflict": on_conflict} if on_conflict else None

    try:
        response = requests.post(
            url,
            headers=headers,
            params=params,
            json=rows,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        print("Supabase upsert request failed:", exc)
        return False

    if response.status_code >= 400:
        print(
            "Supabase upsert error:",
            response.status_code,
            response.text[:300],
        )
        return False
    return True


def sb_insert_ignore(table, data, timeout=15):
    """INSERT ... ON CONFLICT DO NOTHING；用于通知防重。"""
    if not check_supabase_config():
        return False

    url = f"{SUPABASE_URL}/rest/v1/{table}"
    headers = get_headers()
    headers["Prefer"] = "resolution=ignore-duplicates,return=minimal"

    try:
        response = requests.post(
            url,
            headers=headers,
            params={"on_conflict":"dedupe_key"} if table==NOTIFICATION_TABLE else None,
            json=data,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        print("Supabase ignore-insert request failed:", exc)
        return False

    return response.status_code < 400


def sb_update_where(table, params, data, timeout=15):
    """按条件批量更新；用于标记已读。"""
    if not check_supabase_config():
        return False

    url = f"{SUPABASE_URL}/rest/v1/{table}"
    try:
        response = requests.patch(
            url,
            headers={**get_headers(),"Prefer":"return=representation"},
            params=params,
            json=data,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        print("Supabase conditional update failed:", exc)
        return False
    if response.status_code >= 400:
        return False
    # "Read all" also succeeds when there are no remaining unread rows.
    return table == NOTIFICATION_TABLE or bool(handle_response(response))


def sb_delete_where(table, params, timeout=15):
    """按条件删除；表不存在时静默失败。"""
    if not check_supabase_config():
        return False
    url = f"{SUPABASE_URL}/rest/v1/{table}"
    try:
        response = requests.delete(
            url,
            headers=get_headers(),
            params=params,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        print("Supabase conditional delete failed:", exc)
        return False
    return response.status_code < 400


def get_item_by_id(table, item_id):
    rows = sb_select(
        table,
        {
            "id": f"eq.{item_id}",
            "limit": "1",
        },
    )

    return rows[0] if rows else None


def get_comments(kind, item_id):
    return sb_select(
        "comments",
        {
            "item_kind": f"eq.{kind}",
            "item_id": f"eq.{item_id}",
            "order": "id.desc",
        },
    )


def find_existing_record(
    table,
    item_name,
    category,
    event_date,
    location,
    contact,
):
    rows = sb_select(
        table,
        {
            "item_name": f"eq.{item_name}",
            "category": f"eq.{category}",
            "event_date": f"eq.{event_date}",
            "location": f"eq.{location}",
            "contact": f"eq.{contact}",
            "limit": "1",
        },
    )

    return rows[0] if rows else None


# ============================================================
# 5. 图片压缩与 Supabase Storage
# ============================================================

def compress_image(
    file_storage,
    max_size=(900, 900),
    quality=78,
):
    image = Image.open(file_storage)
    if image.format not in ("JPEG","PNG","GIF","WEBP") or image.width * image.height > 16000000:
        raise ValueError("invalid or oversized photo")
    if image.format=="JPEG":
        image.draft("RGB",max_size)
    image = ImageOps.exif_transpose(image)

    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    elif image.mode == "L":
        image = image.convert("RGB")

    image.thumbnail(max_size)

    output = BytesIO()

    image.save(
        output,
        format="JPEG",
        quality=quality,
        optimize=True,
    )

    output.seek(0)

    return output


def upload_image_to_supabase(file_storage):
    if not check_supabase_config():
        print("Supabase config missing.")
        return ""

    if not file_storage or file_storage.filename == "":
        return ""

    if not allowed_file(file_storage.filename):
        return ""

    storage_path = "items/sw2_" + secrets.token_hex(16) + ".jpg"

    try:
        compressed_file = compress_image(file_storage)
    except Exception as exc:
        print("Image compress error:", exc)
        return ""

    upload_url = (
        f"{SUPABASE_URL}/storage/v1/object/"
        f"{SUPABASE_BUCKET}/{storage_path}"
    )

    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "image/jpeg",
        "x-upsert": "false",
    }

    try:
        response = requests.post(
            upload_url,
            headers=headers,
            data=compressed_file.read(),
            timeout=30,
        )
    except requests.RequestException as exc:
        print("Storage upload request failed:", exc)
        return ""

    if response.status_code >= 400:
        app.logger.warning(
            "Storage upload failed with HTTP %s",
            response.status_code,
        )
        return ""

    public = f"{SUPABASE_URL}/storage/v1/object/public/{SUPABASE_BUCKET}/"
    try:
        small = compress_image(BytesIO(compressed_file.getvalue()),(360,360),72)
        result = requests.post(upload_url[:-4]+"_sm.jpg",headers=headers,data=small.getvalue(),timeout=6)
        if result.status_code>=400:
            app.logger.warning("Thumbnail unavailable, falling back to original")
    except (requests.RequestException,OSError,ValueError):
        app.logger.warning("Thumbnail unavailable, falling back to original")
    return public + storage_path


# ============================================================
# 6. 原有匹配算法
# ============================================================

def similarity(a, b):
    a = (a or "").strip().lower()
    b = (b or "").strip().lower()

    if not a or not b:
        return 0.0

    return SequenceMatcher(None, a, b).ratio()


MOCK_LOCATION_PREFIXES = ("模拟·", "模拟-", "模拟:", "模拟/")


def comparable_location(value):
    """去掉模拟数据的地点前缀，避免“模拟·”让任意两个地点都被判为相近。"""
    text = str(value or "").strip()

    for prefix in MOCK_LOCATION_PREFIXES:
        if text.startswith(prefix):
            return text[len(prefix):].strip()

    return text


def _known_match_value(value):
    value = str(value or "").strip().lower()

    return value not in {
        "",
        "unknown",
        "unknown_object",
        "待确认",
        "未知",
        "不详",
        "未填写",
        "none",
        "null",
        "n/a",
        "na",
        "其他",
        "other",
    }


# ------------------------------------------------------------
# 第四轮：地点证据（纯函数 location_evidence，L0–L4 策略）
#
# L0 旧逻辑：comparable_location 后文本相似度 >= 0.20 加 15 分（生产默认）。
# L1 不使用地点：0 分（分母仍为 60）。
# L2 只认规范化后的完全一致：15 分。
# L3 分级：同楼同房间/同地点 15；同楼同层不同区域 10；同楼但楼层不明 6；
#          同楼不同层 3；不同建筑/仅泛词相同/未知/跨校区 0。
# L4 来源受控：模拟标记（“模拟·”等前缀）不参与；其余按 L3。
# calc_match_score 与 ai_attribute_score 共用本函数的解析结果；
# 规则分仅用于召回，属性分仅用于融合，互不重复计分。
# ------------------------------------------------------------

LOCATION_POLICIES = ("L0", "L1", "L2", "L3", "L4")
LOCATION_POLICY_DEFAULT = "L0"

_LOCATION_GENERIC = frozenset({
    "", "未知", "待确认", "不详", "未填写", "其他", "其他地点", "无", "暂无",
    "unknown", "unknown_object", "none", "null", "n/a", "na", "other",
    "校园内", "校内", "学校", "全校", "校园", "附近", "附近地点",
})

_LOCATION_CAMPUS = (
    "东校区", "西校区", "南校区", "北校区", "主校区", "新校区", "老校区",
    "东区", "西区", "南区", "北区",
)

# 只使用通用区域词（不是逐栋楼的别名表）
_LOCATION_AREA_SUFFIXES = (
    "楼梯口", "自习区", "大厅", "走廊", "门口", "看台", "操场", "入口",
    "出口", "广场", "教室", "侧门", "后门", "前门", "附近", "楼上", "楼下",
)
# 整个地点只有区域词（没有建筑）时视为泛化地点，不加分
_LOCATION_AREA_ONLY = frozenset({
    "楼梯口", "自习区", "大厅", "走廊", "门口", "看台", "入口",
    "出口", "广场", "教室", "侧门", "后门", "前门", "附近", "楼上", "楼下",
})

_CN_DIGIT = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _location_cn_int(token):
    token = str(token or "").strip()
    if not token:
        return None
    if token.isdigit():
        return int(token)
    if token == "十":
        return 10
    if "十" in token:
        head, _, tail = token.partition("十")
        tens = _CN_DIGIT.get(head, 1) if head else 1
        ones = _CN_DIGIT.get(tail, 0) if tail else 0
        return tens * 10 + ones
    if len(token) == 1 and token in _CN_DIGIT:
        return _CN_DIGIT[token]
    return None


def _location_same_building(left, right):
    """同一建筑判定：完全一致，或仅相差通用后缀“楼/馆”（如 科技 ↔ 科技楼）。"""
    a = str(left or "").strip().lower()
    b = str(right or "").strip().lower()
    if not a or not b:
        return False
    if a == b:
        return True

    def base(value):
        if len(value) >= 3 and value[-1] in ("楼", "馆"):
            return value[:-1]
        return value

    return base(a) == base(b)


def _location_room_floor(room):
    digits = re.sub(r"\D", "", str(room or ""))
    if len(digits) >= 3:
        floor = int(digits[:-2])
        if 1 <= floor <= 20:
            return floor
    return None


def _parse_location(value):
    """标准化单侧地点。只做通用规则（Unicode、全半角、空白、楼层、房间），不逐楼调参。"""
    raw = "" if value is None else str(value)
    text = unicodedata.normalize("NFKC", raw).strip()

    simulated = False
    for prefix in MOCK_LOCATION_PREFIXES:
        if text.startswith(prefix):
            simulated = True
            text = text[len(prefix):].strip()
            break

    t = text.lower()
    t = re.sub(r"[\s\u3000]+", "", t)
    t = re.sub(r"[()\[\]【】{}<>《》]", "", t)
    t = re.sub(r"[,，、;；。.·•\-—_/\\|]", "", t)

    campus = ""
    for name in _LOCATION_CAMPUS:
        if t.startswith(name):
            campus = name
            t = t[len(name):]
            break
    if not campus:
        match = re.search(r"(东校区|西校区|南校区|北校区|主校区|新校区|老校区)", t)
        if match:
            campus = match.group(1)
            t = t[:match.start()] + t[match.end():]
    if campus in ("东区", "西区", "南区", "北区"):
        campus = campus[0] + "校区"

    floor = None
    match = re.search(r"([0-9]{1,2}|[一二两三四五六七八九十零]{1,3})(?:楼|层)", t)
    if match:
        parsed = _location_cn_int(match.group(1))
        if parsed is not None:
            floor = parsed
            t = t[:match.start()] + t[match.end():]
    if floor is None:
        match = re.search(r"(?:^|地下)f([0-9]{1,2})|(?:^|[^0-9])([0-9]{1,2})f(?![a-z])", t)
        if match:
            parsed = int(match.group(1) or match.group(2))
            floor = parsed if "地下" not in (match.group(0) or "") else -parsed
            t = t[:match.start()] + t[match.end():]

    room = ""
    match = re.search(r"([a-z]?[0-9]{1,4}号?)$", t)
    if match and match.start() > 0:
        room = match.group(1)
        t = t[:match.start()]

    area = ""
    building = t
    hits = [(t.find(suffix), suffix) for suffix in _LOCATION_AREA_SUFFIXES
            if t.find(suffix) > 0]
    if hits:
        idx, _suffix = min(hits)
        building, area = t[:idx], t[idx:]
    if not building:
        building, area = t, ""

    informative = (
        bool(building)
        and building not in _LOCATION_GENERIC
        and building not in _LOCATION_AREA_ONLY
        and t not in _LOCATION_GENERIC
    )
    if not t:
        informative = False

    source = "simulated" if simulated else ("empty" if not text else
             ("unknown" if (building in _LOCATION_GENERIC or not building) else "user"))
    canonical = "|".join([
        campus,
        building,
        "" if floor is None else str(floor),
        area,
        room,
    ])
    return {
        "raw": raw,
        "text": text,
        "normalized": t,
        "canonical": canonical,
        "campus": campus,
        "building": building,
        "floor": floor,
        "area": area,
        "room": room,
        "simulated": simulated,
        "informative": bool(informative),
        "source": source,
    }


def _location_grade(a, b):
    """L3/L4 共用的分级评分（0–15），按最具体且可靠的一级取值，不累计。"""
    if not a["informative"] or not b["informative"]:
        return 0, "not_informative", "地点未知或信息不足"
    if a["campus"] and b["campus"] and a["campus"] != b["campus"]:
        return 0, "campus_conflict", "跨校区冲突"
    if not _location_same_building(a["building"], b["building"]):
        return 0, "different_building", "不同建筑"

    floor_a, floor_b = a["floor"], b["floor"]
    if floor_a is None and a["room"]:
        floor_a = _location_room_floor(a["room"])
    if floor_b is None and b["room"]:
        floor_b = _location_room_floor(b["room"])

    if a["room"] and b["room"] and a["room"] == b["room"]:
        return 15, "same_room", "同楼同房间"

    if floor_a is not None and floor_b is not None:
        if floor_a != floor_b:
            return 3, "same_building_diff_floor", "同楼不同楼层"
        if a["area"] and b["area"]:
            if a["area"] == b["area"]:
                return 15, "same_building_same_floor_same_area", "同楼同层同区域"
            return 10, "same_building_same_floor_diff_area", "同楼同层不同区域"
        if a["canonical"] == b["canonical"]:
            return 15, "same_explicit_location", "同一明确地点"
        if a["room"] or b["room"]:
            return 10, "same_building_same_floor", "同楼同层（房间不同）"
        return 15, "same_building_same_floor", "同楼同层同一地点"

    if floor_a is not None or floor_b is not None:
        return 6, "same_building_floor_unknown", "同楼但楼层不明"

    if a["canonical"] == b["canonical"]:
        return 15, "same_explicit_location", "同一明确地点"
    return 6, "same_building_floor_unknown", "同楼但楼层/区域不明"


def _resolve_location_policy(policy=None):
    value = policy if policy is not None else os.environ.get(
        "MATCH_LOCATION_POLICY", LOCATION_POLICY_DEFAULT
    )
    value = str(value or "").strip().upper()
    return value if value in LOCATION_POLICIES else LOCATION_POLICY_DEFAULT


def location_evidence(left, right, policy=None):
    """纯函数：比较两个地点字符串，返回标准化字段、0–15 分值、依据与可用状态。

    对称（left/right 互换结果一致）；不修改入参；不读数据库/网络。
    """
    pol = _resolve_location_policy(policy)
    raw_left = "" if left is None else str(left)
    raw_right = "" if right is None else str(right)
    a = _parse_location(raw_left)
    b = _parse_location(raw_right)

    left_avail = _known_match_value(comparable_location(raw_left))
    right_avail = _known_match_value(comparable_location(raw_right))
    usable = bool(left_avail and right_avail)
    sim = None

    if pol == "L0":
        sim = similarity(comparable_location(raw_left), comparable_location(raw_right))
        if sim >= 0.2:
            points, basis, reason = 15, "legacy_text_similarity", "地点文字相近（旧规则）"
        else:
            points, basis, reason = 0, "legacy_text_difference", "地点文字差异（旧规则）"
    elif pol == "L1":
        points, basis, reason = 0, "disabled", "不使用地点"
    elif pol == "L2":
        if a["informative"] and b["informative"] and a["canonical"] == b["canonical"]:
            points, basis, reason = 15, "exact_normalized", "规范化后地点完全一致"
        else:
            points, basis, reason = 0, "not_exact", "规范化地点不完全一致"
    elif pol == "L3":
        points, basis, reason = _location_grade(a, b)
    else:  # L4
        if a["simulated"] or b["simulated"]:
            points, basis, reason = 0, "simulated_source_excluded", "模拟地点不参与"
        else:
            points, basis, reason = _location_grade(a, b)

    return {
        "policy": pol,
        "score": int(points),
        "usable": usable,
        "basis": basis,
        "reason": reason,
        "similarity": sim,
        "left": a,
        "right": b,
    }


def _normalize_item_type(value):
    value = (
        str(value or "")
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    aliases = {
        "wireless_earbuds_case": "earbuds_case",
        "wireless_earphone_case": "earbuds_case",
        "earphone_case": "earbuds_case",
        "earbuds_charging_case": "earbuds_case",
        "powerbank": "power_bank",
        "portable_charger": "power_bank",
        "usb": "usb_drive",
        "flash_drive": "usb_drive",
        "tissues": "tissue",
        "stuffed_toy": "plush_toy",
        "soft_toy": "plush_toy",
    }

    return aliases.get(value, value)


def infer_item_type(item):
    explicit_type = str(item.get("item_type") or "").strip()

    if _known_match_value(explicit_type):
        return _normalize_item_type(explicit_type)

    name = str(item.get("item_name") or "").strip().lower()

    if not name:
        return ""

    rules = [
        ("power_bank", (
            "充电宝", "移动电源", "power bank", "powerbank"
        )),
        ("charger", (
            "充电器", "充电头", "快充设备", "电源适配器",
            "charger", "adapter"
        )),
        ("earbuds_case", (
            "耳机盒", "耳机仓", "充电仓", "耳机充电盒",
            "airpods case", "earbuds case", "earphone case"
        )),
        ("usb_drive", (
            "u盘", "优盘", "usb drive", "flash drive"
        )),
        ("earphones", (
            "耳机", "airpods", "earbuds", "earphones", "headphones"
        )),
        ("tissue", (
            "纸巾", "餐巾纸", "抽纸", "tissue", "napkin"
        )),
        ("ring", (
            "戒指", "指环", "ring"
        )),
        ("plush_toy", (
            "毛绒玩具", "毛绒公仔", "玩偶", "公仔",
            "plush toy", "stuffed toy"
        )),
        ("wallet", (
            "钱包", "wallet"
        )),
        ("keys", (
            "钥匙", "钥匙扣", "keychain", "keys"
        )),
        ("id_card", (
            "身份证", "学生证", "校园卡", "银行卡",
            "证件卡", "id card", "student card"
        )),
        ("phone", (
            "手机", "iphone", "smartphone", "cell phone"
        )),
        ("laptop", (
            "笔记本电脑", "laptop", "notebook computer"
        )),
        ("bag", (
            "书包", "背包", "手提包", "双肩包",
            "backpack", "handbag"
        )),
        ("glasses", (
            "眼镜", "glasses", "eyeglasses"
        )),
        ("umbrella", (
            "雨伞", "折叠伞", "umbrella"
        )),
        ("water_bottle", (
            "水杯", "保温杯", "水壶", "water bottle"
        )),
    ]

    for item_type, keywords in rules:
        if any(keyword in name for keyword in keywords):
            return item_type

    return ""


def infer_brand(item):
    explicit_brand = str(item.get("brand") or "").strip()

    if _known_match_value(explicit_brand):
        return explicit_brand.lower()

    name = str(item.get("item_name") or "").strip().lower()

    brand_rules = [
        ("xiaomi", ("小米", "xiaomi", "redmi", "红米")),
        ("vivo", ("vivo",)),
        ("oppo", ("oppo",)),
        ("huawei", ("华为", "huawei")),
        ("apple", (
            "airpods", "iphone", "苹果手机", "apple"
        )),
        ("samsung", ("三星", "samsung")),
        ("lenovo", ("联想", "lenovo")),
        ("sony", ("索尼", "sony")),
        ("jbl", ("jbl",)),
        ("anker", ("安克", "anker")),
        ("baseus", ("倍思", "baseus")),
        ("oneplus", ("一加", "oneplus")),
    ]

    for brand, keywords in brand_rules:
        if any(keyword in name for keyword in keywords):
            return brand

    return ""


def _color_family(value):
    value = (
        str(value or "")
        .strip()
        .lower()
        .replace(" ", "")
    )

    if not _known_match_value(value):
        return ""

    color_rules = {
        "white": (
            "白", "白色", "米白", "米白色", "奶白", "奶白色", "象牙白"
        ),
        "black": ("黑", "黑色"),
        "gray": ("灰", "灰色", "银灰", "银灰色", "银色"),
        "red": ("红", "红色"),
        "pink": ("粉", "粉色", "玫红"),
        "blue": ("蓝", "蓝色", "深蓝", "浅蓝"),
        "green": ("绿", "绿色"),
        "yellow": ("黄", "黄色", "金色"),
        "orange": ("橙", "橙色"),
        "brown": ("棕", "棕色", "咖啡色"),
        "purple": ("紫", "紫色"),
    }

    for family, variants in color_rules.items():
        if value in variants:
            return family

    english = {
        "white": "white",
        "black": "black",
        "gray": "gray",
        "grey": "gray",
        "silver": "gray",
        "red": "red",
        "pink": "pink",
        "blue": "blue",
        "green": "green",
        "yellow": "yellow",
        "gold": "yellow",
        "orange": "orange",
        "brown": "brown",
        "purple": "purple",
    }

    return english.get(value, "")


def calc_match_score(lost, found, location_policy=None):
    score = 0
    reasons = []

    if lost.get("category") == found.get("category"):
        score += 35
        reasons.append("类别一致")

    if similarity(
        lost.get("item_name"),
        found.get("item_name"),
    ) >= 0.45:
        score += 25
        reasons.append("物品名称相似")

    if (
        lost.get("color")
        and similarity(
            lost.get("color"),
            found.get("color"),
        ) >= 0.8
    ):
        score += 10
        reasons.append("颜色接近")

    # 第四轮：规则召回与属性分共用 location_evidence（L0 时与旧逻辑逐字等价）
    location = location_evidence(
        lost.get("location"), found.get("location"), location_policy
    )

    if location["score"] > 0:
        score += int(location["score"])
        if location["policy"] == "L0":
            reasons.append("地点相近")
        else:
            reasons.append(
                f"地点相近（{location['policy']}：{location['reason']}，+{location['score']}）"
            )

    if similarity(
        lost.get("description"),
        found.get("description"),
    ) >= 0.2:
        score += 15
        reasons.append("描述相似")

    penalties = 0

    lost_type = infer_item_type(lost)
    found_type = infer_item_type(found)

    if lost_type and found_type and lost_type != found_type:
        penalties += 30
        reasons.append(
            f"具体类型冲突（{lost_type} / {found_type}，-30分）"
        )

    lost_brand = infer_brand(lost)
    found_brand = infer_brand(found)

    if lost_brand and found_brand and lost_brand != found_brand:
        penalties += 10
        reasons.append(
            f"品牌冲突（{lost_brand} / {found_brand}，-10分）"
        )

    lost_color = _color_family(lost.get("color"))
    found_color = _color_family(found.get("color"))

    if lost_color and found_color and lost_color != found_color:
        penalties += 8
        reasons.append("颜色明显冲突（-8分）")

    score = max(0, min(100, score - penalties))

    if penalties:
        reasons.append(f"冲突惩罚合计 -{penalties}分")

    return score, reasons


# ============================================================
# 7. 后台筛选工具
# ============================================================

def filter_admin_items(items, keyword):
    keyword = (keyword or "").strip().lower()

    if not keyword:
        return items

    result = []

    for item in items:
        text = " ".join([
            str(item.get("id") or ""),
            item.get("item_name") or "",
            item.get("category") or "",
            item.get("color") or "",
            item.get("event_date") or "",
            item.get("location") or "",
            item.get("contact") or "",
            item.get("status") or "",
            item.get("description") or "",
            item.get("manage_code") or "",
        ]).lower()

        if keyword in text:
            result.append(item)

    return result


def filter_admin_comments(comments, keyword):
    keyword = (keyword or "").strip().lower()

    if not keyword:
        return comments

    result = []

    for comment in comments:
        text = " ".join([
            str(comment.get("id") or ""),
            comment.get("item_kind") or "",
            str(comment.get("item_id") or ""),
            comment.get("nickname") or "",
            comment.get("contact") or "",
            comment.get("message") or "",
            comment.get("created_at") or "",
        ]).lower()

        if keyword in text:
            result.append(comment)

    return result


# ============================================================
# 8. AI 匹配数据接口
# ============================================================

AI_CANDIDATE_LIMIT = 30
SEMANTIC_EXTRA_LIMIT = 10
# Opt in after measuring the extra database transfer on the deployed service.
VISUAL_RECALL_K = {"5":5, "10":10, "15":15}.get(os.getenv("VISUAL_RECALL_K","0"),0)
H_MINI_SHARE = {"0.10":.1, "0.1":.1, "0.25":.25, "0.5":.5, "0.75":.75}.get(
    os.getenv("H_MINI_SHARE","0"),0.0)


def ai_attribute_score(lost, found, location_policy=None):
    """计算类别、颜色、地点的轻量级属性分（地点走 location_evidence，分母仍为 60）。"""
    earned = 0.0
    available = False
    reasons = []

    lost_category = str(lost.get("category") or "").strip()
    found_category = str(found.get("category") or "").strip()

    if (
        _known_match_value(lost_category)
        and _known_match_value(found_category)
    ):
        available = True

        if lost_category == found_category:
            earned += 35
            reasons.append("类别一致")
        else:
            reasons.append("类别不一致")

    lost_color = str(lost.get("color") or "").strip()
    found_color = str(found.get("color") or "").strip()

    if (
        _known_match_value(lost_color)
        and _known_match_value(found_color)
    ):
        available = True

        family_a = _color_family(lost_color)
        family_b = _color_family(found_color)

        if (
            (family_a and family_a == family_b)
            or similarity(lost_color, found_color) >= 0.8
        ):
            earned += 10
            reasons.append("颜色相近")
        else:
            reasons.append("颜色不一致")

    location = location_evidence(
        lost.get("location"), found.get("location"), location_policy
    )

    if location["usable"]:
        available = True

        if location["score"] > 0:
            earned += location["score"]
            if location["policy"] == "L0":
                reasons.append("地点相近")
            else:
                reasons.append(
                    f"地点相近（{location['policy']}：{location['reason']}，+{location['score']}）"
                )
        else:
            if location["policy"] == "L0":
                reasons.append("地点文字差异")
            else:
                reasons.append(
                    f"地点未加分（{location['policy']}：{location['reason']}）"
                )

    if not available:
        return None, reasons

    return round(earned / 60.0 * 100.0, 4), reasons


def ai_conflict_penalties(lost, found):
    penalty = 0.0
    reasons = []

    lost_type = infer_item_type(lost)
    found_type = infer_item_type(found)

    if lost_type and found_type and lost_type != found_type:
        penalty += 30
        reasons.append(
            f"具体类型冲突 -30 ({lost_type} / {found_type})"
        )

    lost_brand = infer_brand(lost)
    found_brand = infer_brand(found)

    if lost_brand and found_brand and lost_brand != found_brand:
        penalty += 10
        reasons.append(
            f"品牌冲突 -10 ({lost_brand} / {found_brand})"
        )

    lost_color = _color_family(lost.get("color"))
    found_color = _color_family(found.get("color"))

    if lost_color and found_color and lost_color != found_color:
        penalty += 8
        reasons.append("明确颜色冲突 -8")

    return penalty, reasons


def ai_item_payload(item, kind):
    return {
        "id": str(item.get("id") or ""),
        "item_name": item.get("item_name") or "",
        "category": item.get("category") or "",
        "item_type": infer_item_type(item),
        "brand": infer_brand(item),
        "color": item.get("color") or "",
        "description": item.get("description") or "",
        "location": item.get("location") or "",
        "event_date": item.get("event_date") or "",
        "image_url": item.get("image_url") or "",
        "detail_url": url_for(
            "detail",
            kind=kind,
            item_id=item.get("id"),
        ),
    }


def is_visible_item(item, real=False):
    """real=True 时过滤模拟数据；供匹配接口与页面共用。"""
    if not real:
        return True
    return not (
        str(item.get("location") or "").startswith("模拟·")
        or "/items/pods-cn-" in str(item.get("image_url") or "")
    )


# ------------------------------------------------------------
# 8.1 特征表：票据、向量校验、读写
# ------------------------------------------------------------

def _item_key(kind, item_id):
    return f"{kind}:{int(item_id)}"


def _source_hash(item):
    fields = (
        "item_name",
        "category",
        "color",
        "event_date",
        "location",
        "description",
        "image_url",
    )
    # Same canonical representation as the phase-one backfill script.
    raw = "\x1f".join(str(item.get(field) or "").strip() for field in (*fields, "image_filename"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _issue_feature_ticket(kind, item_id, source_hash, ttl=FEATURE_TICKET_TTL):
    expires = int(time()) + ttl
    message = f"{kind}:{int(item_id)}:{source_hash}:{expires}"
    signature = hmac.new(
        FEATURE_TICKET_SECRET.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"{expires}.{signature}"


def _verify_feature_ticket(kind, item_id, source_hash, ticket):
    try:
        expires_raw, signature = str(ticket or "").split(".", 1)
        expires = int(expires_raw)
    except (TypeError, ValueError):
        return False
    if expires < int(time()):
        return False
    message = f"{kind}:{int(item_id)}:{source_hash}:{expires}"
    expected = hmac.new(
        FEATURE_TICKET_SECRET.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, signature)


def _clean_vector(value, expected=FEATURE_VECTOR_DIM):
    if not isinstance(value, list) or len(value) != expected:
        return None
    cleaned = []
    total = 0.0
    for raw in value:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        number = float(raw)
        if not math.isfinite(number) or abs(number) > 1e4:
            return None
        cleaned.append(number)
        total += number * number
    if total <= 1e-12:
        return None
    norm = math.sqrt(total)
    return [round(number / norm, 6) for number in cleaned]


def _clean_color_features(value):
    if not isinstance(value, dict):
        return None
    # SQL 设计稿统一使用 bins；同时兼容旧的 histogram 字段名。
    histogram = value.get("bins")
    if histogram is None:
        histogram = value.get("histogram")
    chroma = value.get("chroma_fraction")
    if not isinstance(histogram, list) or len(histogram) != 12:
        return None
    bins = []
    for raw in histogram:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        number = float(raw)
        if not math.isfinite(number) or number < 0 or number > 1:
            return None
        bins.append(round(number, 6))
    if isinstance(chroma, bool) or not isinstance(chroma, (int, float)):
        return None
    chroma = float(chroma)
    if not math.isfinite(chroma) or chroma < 0 or chroma > 1:
        return None
    return {"bins": bins, "chroma_fraction": round(chroma, 6)}


def _feature_attributes(item):
    return {
        "item_name": (item.get("item_name") or "")[:80],
        "category": (item.get("category") or "")[:40],
        "color": (item.get("color") or "")[:30],
        "color_family": _color_family(item.get("color")),
        "item_type": infer_item_type(item),
        "brand": infer_brand(item),
        "location_norm": comparable_location(item.get("location")),
        "event_date": item.get("event_date") or "",
    }


def _feature_row_from_payload(raw, item):
    """校验浏览器回传特征并生成 item_features 行；不信任客户端属性/哈希。"""
    if not isinstance(raw, dict):
        return None, "invalid_payload"
    kind = raw.get("item_kind")
    raw_id = raw.get("item_id")
    if kind not in {"lost", "found"} or not str(raw_id).isdigit():
        return None, "invalid_identity"
    if raw.get("model_version") not in (None, FEATURE_MODEL_VERSION):
        return None, "model_version_mismatch"

    source_hash = _source_hash(item)
    if raw.get("source_hash") not in (None, source_hash):
        return None, "stale_source"
    if not _verify_feature_ticket(
        kind, int(raw_id), source_hash, raw.get("feature_ticket")
    ):
        return None, "invalid_ticket"

    image_embedding = _clean_vector(raw.get("image_embedding"))
    image_embedding_std = _clean_vector(raw.get("image_embedding_std"))
    name_embedding = _clean_vector(raw.get("name_embedding"))
    description_embedding = _clean_vector(raw.get("description_embedding"))
    color_features = _clean_color_features(raw.get("color_features"))
    raw_std_version = raw.get("std_model_version")
    if raw_std_version not in (None, FEATURE_STD_VERSION):
        return None, "std_model_version_mismatch"
    if not (
        image_embedding
        or image_embedding_std
        or name_embedding
        or description_embedding
        or color_features
    ):
        return None, "no_features"

    has_text = bool(name_embedding or description_embedding)
    has_visual = bool(image_embedding or image_embedding_std)
    now = now_str()
    row = {
        "item_kind": kind,
        "item_id": int(raw_id),
        "source_hash": source_hash,
        "feature_status": "ready" if has_text and has_visual else "partial",
        "model_version": FEATURE_MODEL_VERSION,
        "vision_model": "Xenova/dinov2-small" if has_visual else None,
        "vision_dim": FEATURE_VECTOR_DIM if has_visual else None,
        "image_embedding": image_embedding,
        "text_model": (
            "Xenova/paraphrase-multilingual-MiniLM-L12-v2"
            if has_text else None
        ),
        "text_dim": FEATURE_VECTOR_DIM if has_text else None,
        "name_embedding": name_embedding,
        "description_embedding": description_embedding,
        "color_features": color_features or {},
        "attributes": _feature_attributes(item),
        "ocr_text": None,
        "error": None,
        "last_attempt_at": now,
        "updated_at": now,
    }
    # Keep legacy /api/features writes compatible with a database that has
    # not yet received the additive B* columns. Only send the new columns when
    # this request actually carries a std vector (or explicitly targets it).
    if image_embedding_std or raw_std_version:
        row["image_embedding_std"] = image_embedding_std
        row["std_model_version"] = FEATURE_STD_VERSION if image_embedding_std else None
    return row, None


def _expire_feature_pool(kind):
    with _cache_lock:
        _pool_generation[kind] += 1
        for key in list(_pool_text):
            if key[0] == kind:
                del _pool_text[key]
        for key in list(_pool_images):
            if key[0] == kind:
                del _pool_images[key]


def _feature_rows(kind, mode="v4"):
    # Shared snapshots are read-only. Never cache a failed or empty read.
    # 6.2.4：缓存键至少区分 kind / mode（模型版本、视图、策略签名）。
    cache_key = (kind, mode, _policy_signature(mode))
    with _cache_lock:
        generation = _pool_generation[kind]
        snapshot = _pool_text.get(cache_key)
        if snapshot and snapshot[0] > perf_counter():
            return snapshot[1]
    select = FEATURE_SELECT_BASE_STD if _uses_std_vision(mode) else FEATURE_SELECT_BASE
    with_visual = VISUAL_RECALL_K and _uses_std_vision(mode)
    rows = sb_select_safe(FEATURE_TABLE, {
        "item_kind": "eq." + kind,
        "select": select + (",image_embedding_std" if with_visual else ""),
        "order": "item_id.asc"
    }, timeout=10)
    if rows is None and with_visual:
        # A failed enlarged read must not disable the original text-only shortlist.
        return sb_select_safe(FEATURE_TABLE, {
            "item_kind":"eq."+kind,"select":select,"order":"item_id.asc"
        }, timeout=10)
    if rows:
        with _cache_lock:
            if generation == _pool_generation[kind]:
                _pool_text[cache_key] = (perf_counter() + FEATURE_POOL_SECONDS, rows)
    return rows


def _query_features(kind, item_id, mode="v4"):
    select = FEATURE_SELECT_WITH_IMAGE_STD if _uses_std_vision(mode) else FEATURE_SELECT_WITH_IMAGE
    return sb_select_safe(FEATURE_TABLE, {
        "item_kind": "eq." + kind, "item_id": "eq." + str(item_id),
        "select": select, "limit": "1",
    }, timeout=10)


def _feature_usable(feature):
    return bool(
        feature
        and feature.get("model_version") == FEATURE_MODEL_VERSION
        and feature.get("feature_status") in {"ready", "partial"}
    )


def _std_usable(feature):
    """B* 标准裁剪向量独立校验：模型/预处理版本 + 384 维有限值。"""
    if not _feature_usable(feature):
        return False
    if feature.get("std_model_version") != FEATURE_STD_VERSION:
        return False
    vector = feature.get("image_embedding_std")
    return bool(
        isinstance(vector, (list, tuple))
        and len(vector) == FEATURE_VECTOR_DIM
        and all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in vector)
    )


def _current_feature(item, row):
    if item and _feature_usable(row) and row.get("source_hash") == _source_hash(item):
        return row
    return None


def _text_complete(item, row):
    return bool(row and all(
        not item.get(field) or len(row.get(column) or []) == FEATURE_VECTOR_DIM
        for field, column in (("item_name", "name_embedding"), ("description", "description_embedding"))
    ))


def _cache_flags(item, row, full=False):
    # 6.2.2：补边向量有效（vision_dim==384）与标准向量有效分开判断。
    # 标准向量只取决于 std_model_version 标记（轻量列表初筛）；入围后由 _std_usable 校验完整数组。
    # 旧库没有 std 列时 row.get("std_model_version") 为 None → False，旧模式行为不变。
    has_dim = bool(row and row.get("vision_dim") == FEATURE_VECTOR_DIM)
    return {
        "feature_cached": bool(row),
        "text_cached": _text_complete(item, row),
        # Candidate rows intentionally omit the 384-d vectors; the image pool
        # is the authority. Full query rows can verify the actual vector.
        "image_cached": has_dim,
        "image_std_cached": (
            _std_usable(row) if full
            else bool(row and row.get("std_model_version") == FEATURE_STD_VERSION)
        ),
    }


def _batch_sources(items):
    """Fetch at most eight objects per request, grouping reads by table."""
    sources = {}
    for kind in ("lost", "found"):
        ids = {str(x.get("item_id")) for x in items if isinstance(x, dict)
               and x.get("item_kind") == kind and str(x.get("item_id")).isascii()
               and str(x.get("item_id")).isdigit() and len(str(x.get("item_id"))) <= 18}
        if not ids:
            continue
        params = {"id": "in.(" + ",".join(sorted(ids)) + ")"}
        for item in sb_select(get_table_name(kind), params):
            sources[_item_key(kind, item["id"])] = item
    return sources


def _retain_cached_fields(rows):
    # An image-only refresh must not erase the text embeddings, or vice versa.
    for kind in ("lost", "found"):
        partial = {r["item_id"]: r for r in rows if r["item_kind"] == kind and
                   not ((r["image_embedding"] or r.get("image_embedding_std"))
                        and r["name_embedding"] and r["description_embedding"])}
        if not partial:
            continue
        use_std = any(r.get("image_embedding_std") or r.get("std_model_version") for r in rows)
        existing_select = (FEATURE_SELECT_WITH_IMAGE_STD if use_std else FEATURE_SELECT_WITH_IMAGE)
        existing = sb_select_safe(FEATURE_TABLE, {
            "item_kind": "eq." + kind,
            "item_id": "in.(" + ",".join(map(str, partial)) + ")",
            "select": existing_select + ",color_features,ocr_text",
        })
        if existing is None:
            return False
        for old in existing:
            current = partial.get(int(old["item_id"]))
            if not current or not _feature_usable(old) or old.get("source_hash") != current["source_hash"]:
                continue
            for key in ("name_embedding","description_embedding","image_embedding",
                        "image_embedding_std","std_model_version","vision_model",
                        "text_model","text_dim","vision_dim","color_features","ocr_text"):
                if not current.get(key) and old.get(key):
                    current[key] = old[key]
            if (current["image_embedding"] or current.get("image_embedding_std")) and current["name_embedding"]:
                current["feature_status"] = "ready"
    return True


@app.route("/api/features", methods=["POST"])
def save_features():
    """浏览器端计算完成后回写特征；只保存特征，不保存匹配结果。"""
    if not rate_limit(f"features:{get_client_ip()}", 180, 60):
        return jsonify({"error": "Too many requests."}), 429
    if not check_supabase_config():
        return jsonify({"error": "Supabase configuration is missing."}), 503

    body = request.get_json(silent=True) or {}
    items = body.get("items") if isinstance(body,dict) else None
    if not isinstance(items, list) or not items or len(items) > FEATURE_BATCH_LIMIT:
        return jsonify({"error": "Invalid feature batch."}), 400

    rows = []
    rejected = []
    sources = _batch_sources(items)
    for raw in items:
        if not isinstance(raw, dict):
            rejected.append("invalid_payload")
            continue
        kind = raw.get("item_kind")
        raw_id = raw.get("item_id")
        if kind not in ("lost", "found") or not str(raw_id).isascii() or not str(raw_id).isdigit() or len(str(raw_id))>18:
            rejected.append("invalid_identity")
            continue
        item = sources.get(_item_key(kind, raw_id))
        if not item:
            rejected.append("item_missing")
            continue
        row, reason = _feature_row_from_payload(raw, item)
        if row is None:
            rejected.append(reason)
            continue
        rows.append(row)

    if not rows:
        return jsonify({"saved": 0, "rejected": rejected}), 200

    saved = _retain_cached_fields(rows) and sb_upsert(FEATURE_TABLE, rows, on_conflict="item_kind,item_id")
    if not saved:
        return jsonify({
            "error": "Feature store is unavailable.",
            "saved": 0,
            "rejected": rejected,
        }), 503
    for kind in {row["item_kind"] for row in rows}:
        _expire_feature_pool(kind)
    # 新发布物品在发布时还没有自身特征；特征回写成功后，用缓存特征重放一次
    # 双向通知计算，仍由 dedupe_key 防重，不保存匹配结果。
    for row in rows:
        item = sources.get(_item_key(row["item_kind"], row["item_id"]))
        if item and _is_recent_item(item):
            queue_new_item_notifications(
                row["item_kind"], int(row["item_id"])
            )
    return jsonify({"saved": len(rows), "rejected": rejected}), 200


# ------------------------------------------------------------
# 8.2 服务端轻量打分：属性 + 缓存文本 + 缓存全局视觉
# ------------------------------------------------------------

def _scale_similarity(value, low, high):
    if high <= low:
        return 0.0
    return max(0.0, min(1.0, (value - low) / (high - low))) * 100.0


def _cosine(left, right, expected_dim=FEATURE_VECTOR_DIM):
    if (
        not isinstance(left, list)
        or not isinstance(right, list)
        or len(left) != expected_dim
        or len(right) != expected_dim
    ):
        return None
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        if isinstance(a, bool) or isinstance(b, bool):
            return None
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return None
        fa = float(a)
        fb = float(b)
        if not math.isfinite(fa) or not math.isfinite(fb):
            return None
        dot += fa * fb
        left_norm += fa * fa
        right_norm += fb * fb
    if left_norm <= 1e-12 or right_norm <= 1e-12:
        return None
    return max(-1.0, min(1.0, dot / math.sqrt(left_norm * right_norm)))


def _text_similarity(query_feature, candidate_feature, low=None, high=None,
                    name_key="name_embedding", desc_key="description_embedding",
                    expected_dim=FEATURE_VECTOR_DIM):
    """名称 0.65 / 描述 0.35，缺描述只用名称；MiniLM(0.55–0.95) 与 M3E(0.75–0.97) 共用。"""
    if not (_feature_usable(query_feature) and _feature_usable(candidate_feature)):
        return None
    lo = FEATURE_TEXT_LOW if low is None else float(low)
    hi = FEATURE_TEXT_HIGH if high is None else float(high)
    parts = []
    for key, weight in (
        (name_key, 0.65),
        (desc_key, 0.35),
    ):
        raw = _cosine(query_feature.get(key), candidate_feature.get(key), expected_dim=expected_dim)
        if raw is not None:
            parts.append((
                weight,
                _scale_similarity(raw, lo, hi),
            ))
    if not parts:
        return None
    return sum(weight * value for weight, value in parts) / sum(
        weight for weight, _ in parts
    )


def _text_source_hash(item):
    """M3E 文本哈希协议：仅 item_name + description，NFC、首尾去空白、连续空白归一，不含图片/地点。"""
    def norm(value):
        text = unicodedata.normalize("NFC", str(value or ""))
        text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
        return " ".join(text.split()).strip()
    raw = "\x1f".join((norm(item.get("item_name")), norm(item.get("description"))))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _decode_m3e_vector(value):
    """把数据库/测试返回的 M3E 向量转成 512 维 float 列表；bytea 为小端 float32。"""
    if isinstance(value, (list, tuple)):
        if len(value) != M3E_VECTOR_DIM:
            return None
        out = []
        for x in value:
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                return None
            fx = float(x)
            if not math.isfinite(fx):
                return None
            out.append(fx)
        return out
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
    elif isinstance(value, str):
        text = value.strip()
        try:
            if text.startswith("\\x"):
                raw = bytes.fromhex(text[2:])
            elif text.startswith("0x"):
                raw = bytes.fromhex(text[2:])
            else:
                raw = base64.b64decode(text, validate=True)
        except Exception:
            return None
    else:
        return None
    if len(raw) != M3E_VECTOR_DIM * 4:
        return None
    nums = struct.unpack("<" + "f" * M3E_VECTOR_DIM, raw)
    if not all(math.isfinite(x) for x in nums):
        return None
    if sum(x * x for x in nums) <= 1e-12:
        return None
    return list(nums)


def _m3e_row_valid(row, item):
    """M3E 行是否可信且对应当前正文：模型/预处理版本、状态、正文哈希与向量完整性。"""
    if not isinstance(row, dict):
        return False
    if str(row.get("status") or "") != "ready":
        return False
    model = str(row.get("model_version") or "")
    prep = str(row.get("prep_version") or "")
    if not (model == FEATURE_M3E_VERSION or
            (model == FEATURE_M3E_MODEL and prep == FEATURE_M3E_PREP
             and row.get("model_revision", FEATURE_M3E_REVISION) == FEATURE_M3E_REVISION)):
        return False
    if str(row.get("source_hash") or "") != _text_source_hash(item):
        return False
    name_vec = _decode_m3e_vector(row.get("name_vec"))
    desc_vec_raw = row.get("desc_vec")
    desc_text = str(item.get("description") or "").strip()
    name_text = str(item.get("item_name") or "").strip()
    if name_text and name_vec is None:
        return False
    if not name_text and name_vec is not None and len(name_vec) != M3E_VECTOR_DIM:
        return False
    if desc_text:
        desc_vec = _decode_m3e_vector(desc_vec_raw)
        if desc_vec is None:
            return False
    else:
        if desc_vec_raw not in (None, "", b"", [], ()):
            desc_vec = _decode_m3e_vector(desc_vec_raw)
            if desc_vec is None:
                return False
    return True


def _m3e_feature(row, item):
    """把 item_text_m3e 行转成 _text_similarity 可用的伪 feature（通过版本/状态校验）。"""
    if not _m3e_row_valid(row, item):
        return None
    desc_text = str(item.get("description") or "").strip()
    return {
        "model_version": FEATURE_MODEL_VERSION,
        "feature_status": "ready",
        "name_embedding": _decode_m3e_vector(row.get("name_vec")),
        "description_embedding": _decode_m3e_vector(row.get("desc_vec")) if desc_text else None,
        "source_hash": row.get("source_hash"),
        "m3e": True,
    }


def _m3e_text_similarity(query_feature, candidate_feature):
    if not (query_feature and candidate_feature and query_feature.get("m3e") and candidate_feature.get("m3e")):
        return None
    return _text_similarity(
        query_feature, candidate_feature,
        low=M3E_TEXT_LOW, high=M3E_TEXT_HIGH,
        name_key="name_embedding", desc_key="description_embedding",
        expected_dim=M3E_VECTOR_DIM,
    )


def _vision_similarity(query_feature, candidate_feature):
    if not (_feature_usable(query_feature) and _feature_usable(candidate_feature)):
        return None
    raw = _cosine(
        query_feature.get("image_embedding"),
        candidate_feature.get("image_embedding"),
    )
    if raw is None:
        return None
    return _scale_similarity(raw, FEATURE_VISION_LOW, FEATURE_VISION_HIGH)


def _vision_similarity_std(query_feature, candidate_feature):
    """B* 标准裁剪 DINOv2 全局 CLS 相似度；版本/维度不匹配即视为不可用。"""
    if not (_std_usable(query_feature) and _std_usable(candidate_feature)):
        return None
    raw = _cosine(
        query_feature.get("image_embedding_std"),
        candidate_feature.get("image_embedding_std"),
    )
    if raw is None:
        return None
    return _scale_similarity(raw, FEATURE_VISION_LOW, FEATURE_VISION_HIGH)


def _match_score(query, candidate, query_feature, candidate_feature, location_policy=None):
    """规则/结构化分兜底；有缓存文本或全局视觉时用 V4 融合（缺失通道归一化）。"""
    rule_score, rule_reasons = calc_match_score(query, candidate, location_policy=location_policy)
    attribute, attribute_reasons = ai_attribute_score(query, candidate, location_policy=location_policy)
    penalty, penalty_reasons = ai_conflict_penalties(query, candidate)
    text = _text_similarity(query_feature, candidate_feature)
    visual = _vision_similarity(query_feature, candidate_feature)

    if text is None and visual is None:
        return float(rule_score), rule_reasons

    channels = []
    if attribute is not None:
        channels.append((0.40, attribute))
    if text is not None:
        channels.append((0.30, text))
    if visual is not None:
        channels.append((0.30, visual))
    if not channels:
        return float(rule_score), rule_reasons
    base = sum(weight * value for weight, value in channels) / sum(
        weight for weight, _ in channels
    )
    score = max(0.0, min(100.0, base - penalty))
    return round(score, 2), attribute_reasons + penalty_reasons


# ------------------------------------------------------------
# 8.3 保留规则前 30，另加语义前 10 中未被规则选中的物品。
# ------------------------------------------------------------

def _has_type_conflict(reasons):
    return any("类型冲突" in str(reason) for reason in (reasons or []))


def _fused_score(attribute, text, visual, penalty, *, m2=False, missing_weight=0.0,
                 m2_lambda=None, m2_b=None):
    """V4 融合（属性 40 / 文本 30 / 视觉 30）；m2=True 时叠加缺失收缩（参数由策略给出）。"""
    channels = []
    if attribute is not None:
        channels.append((0.40, float(attribute)))
    if text is not None:
        channels.append((0.30, float(text)))
    if visual is not None:
        channels.append((0.30, float(visual)))
    if not channels:
        return None, None
    total = sum(weight for weight, _ in channels)
    base = sum(weight * value for weight, value in channels) / total
    if m2 and missing_weight > 0.0:
        lam = B_STAR_LAMBDA if m2_lambda is None else float(m2_lambda)
        b = B_STAR_B if m2_b is None else float(m2_b)
        base = base - lam * missing_weight * max(0.0, base - b)
    return round(max(0.0, min(100.0, base - float(penalty or 0.0))), 2), round(base, 4)


def _m2_missing_weight(attribute, text, visual, query_has_image):
    """B* M2：query 侧可比较但候选缺少的通道权重（按 query 可用通道归一化）。"""
    total = 0.40 + 0.30 + (0.30 if query_has_image else 0.0)
    missing = 0.0
    if attribute is None:
        missing += 0.40
    if text is None:
        missing += 0.30
    if visual is None and query_has_image:
        missing += 0.30
    return missing / total if total else 0.0


def _match_details(lost_item, found_item, query_feature, candidate_feature, location_policy=None):
    """一次算出规则/属性/冲突/文本/视觉/融合分，供通知与置信度使用。"""
    rule_score, rule_reasons = calc_match_score(lost_item, found_item, location_policy=location_policy)
    attribute, attribute_reasons = ai_attribute_score(lost_item, found_item, location_policy=location_policy)
    penalty, penalty_reasons = ai_conflict_penalties(lost_item, found_item)
    text = _text_similarity(query_feature, candidate_feature)
    visual = _vision_similarity(query_feature, candidate_feature)
    fused, _ = _fused_score(attribute, text, visual, penalty)
    return {
        "rule_score": rule_score,
        "rule_reasons": rule_reasons,
        "attribute_score": attribute,
        "attribute_reasons": attribute_reasons,
        "conflict_penalty": penalty,
        "penalty_reasons": penalty_reasons,
        "text_score": round(text, 2) if text is not None else None,
        "visual_score": round(visual, 2) if visual is not None else None,
        "fused_score": fused,
        "text_used": text is not None,
        "visual_used": visual is not None,
        "type_conflict": _has_type_conflict(penalty_reasons),
    }


def _confidence_for_ranked(ranked):
    """低置信度门控：只作“建议核对”，不是同一物品的概率；阈值由验证集校准。"""
    empty = {
        "top1": None,
        "top2": None,
        "gap": None,
        "visual_ok": False,
        "text_ok": False,
        "type_conflict": False,
    }
    if not ranked:
        return {
            **empty,
            "level": "none",
            "label": "暂无可用候选",
            "reason": "当前没有符合条件且未被认领/找回的候选物品。",
        }
    top1 = ranked[0]
    top2 = ranked[1] if len(ranked) > 1 else None
    score1 = float(top1.get("fused_score") or 0.0)
    score2 = float(top2.get("fused_score") or 0.0) if top2 is not None else None
    gap = round(score1 - score2, 2) if score2 is not None else None
    visual_ok = (
        bool(top1.get("visual_used"))
        and top1.get("visual_score") is not None
        and float(top1["visual_score"]) >= CONFIDENCE_VISUAL_MIN
    )
    text_ok = (
        top1.get("text_score") is not None
        and float(top1["text_score"]) >= CONFIDENCE_TEXT_MIN
    )
    attr_ok = (
        top1.get("attribute_score") is not None
        and float(top1["attribute_score"]) >= CONFIDENCE_ATTRIBUTE_MIN
    )
    type_conflict = _has_type_conflict(top1.get("penalty_reasons"))
    # A failed or incomplete image comparison must never turn into a strong text-only match.
    clean = not type_conflict and not top1.get("conflict_penalty") and not top1.get("penalty_reasons")
    # Attributes already account for 40% of ranking. An exact location is not required
    # when independent text and visual evidence agree.
    text = float(top1.get("text_score") or 0)
    visual = float(top1.get("visual_score") or 0)
    corroborated = (
        (visual_ok and text >= CONFIDENCE_SUPPORT_MIN)
        or (top1.get("visual_used") and visual >= CONFIDENCE_SUPPORT_MIN
            and text >= CONFIDENCE_STRONG_TEXT_MIN)
    ) or (
        top1.get("visual_mode") == "missing_image"
        and float(top1.get("text_score") or 0) >= 90
        and float(top1.get("attribute_score") or 0) >= 90
    )
    if (gap is not None and gap >= CONFIDENCE_MIN_GAP
            and score1 >= CONFIDENCE_MIN_SCORE and clean and corroborated):
        level, label = "high", "较可信的候选"
        reason = "多项证据一致，且第一名明显领先。请继续核对物品细节。"
    elif score1 >= 45.0 and not type_conflict and (visual_ok or text_ok or attr_ok):
        level, label = "medium", "供核对的候选"
        reason = "有一定证据，但分数或领先幅度有限，建议核对图片与描述后再联系。"
    else:
        level, label = "low", "证据不足，仅供参考"
        reason = "候选分数偏低、证据不足或存在类型冲突，暂不建议直接认定。"
    if top2 is None:
        reason = "只有一个候选，无法比较领先幅度。请核对细节后再联系。"
    return {
        **empty,
        "level": level,
        "label": label,
        "reason": reason,
        "top1": {
            "id": top1.get("id"),
            "item_name": top1.get("item_name"),
            "fused_score": round(score1, 2),
        },
        "top2": (
            {
                "id": top2.get("id"),
                "item_name": top2.get("item_name"),
                "fused_score": round(score2, 2),
            }
            if top2 is not None
            else None
        ),
        "gap": gap,
        "visual_ok": visual_ok,
        "text_ok": text_ok,
        "type_conflict": type_conflict,
    }


def _pending_confidence():
    return {
        "level": "pending",
        "label": "待浏览器补算",
        "reason": "查询项或候选尚未缓存完整特征，浏览器补算后会给出置信度。",
        "top1": None,
        "top2": None,
        "gap": None,
        "visual_ok": False,
        "text_ok": False,
        "type_conflict": False,
    }


def _cached_ranked_payload(chosen, query, *, bound_missing=False, policy=None):
    """只用服务端缓存通道计算融合分；存在浏览器补算通道时返回 None。

    6.2.5：通知/后台重算与 API 共用 _policy_fused（同一公式、同一 M2 参数、同地点策略算出的属性分）。
    """
    policy = policy or get_rank_policy(requested=None, for_notification=True)
    ranked = []
    query_has_text = bool(query.get("item_name") or query.get("description"))
    query_has_image = bool(str(query.get("image_url") or "").strip())
    for entry in chosen:
        payload = entry["payload"]
        candidate = entry["candidate"]
        visual_mode = payload.get("visual_mode")
        text = payload.get("cached_text_score")
        need_text = text is None and query_has_text and bool(
            candidate.get("item_name") or candidate.get("description")
        )
        need_image = visual_mode == "needs_image"
        incomplete = need_image or need_text
        if incomplete and not bound_missing:
            return None
        # For notifications only, a partial rival can block a lead, never win a notification.
        # Its upper bound lets a distant, incomplete candidate coexist with a clear winner.
        if need_text:
            text = 100.0
        visual = 100.0 if need_image else payload.get("cached_visual_score")
        fused, _, _mw = _policy_fused(
            payload.get("attribute_score"),
            text,
            visual,
            payload.get("conflict_penalty"),
            query_has_image,
            policy,
        )
        if fused is None:
            return None
        merged = dict(payload, incomplete=incomplete)
        merged.update({
            "fused_score": fused,
            "text_score": round(text, 2) if text is not None else None,
            "visual_score": round(visual, 2) if visual is not None else None,
            "text_used": text is not None,
            "visual_used": visual is not None,
        })
        ranked.append(merged)
    ranked.sort(
        key=lambda item: (
            -item["fused_score"],
            -float(item.get("rule_score") or 0.0),
            str(item.get("id")),
        )
    )
    return ranked


def _is_recent_item(item, hours=None):
    raw = str((item or {}).get("created_at") or "").strip()
    if not raw:
        return False
    try:
        normalized = raw.replace("Z", "+00:00")
        if "T" not in normalized:
            normalized = normalized.replace(" ", "T", 1)
        created = datetime.fromisoformat(normalized)
    except ValueError:
        try:
            created = datetime.strptime(raw[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return False
    if created.tzinfo is not None:
        created = created.astimezone().replace(tzinfo=None)
    age = (datetime.now() - created).total_seconds()
    return -300 <= age <= (hours or NOTIFY_RECENT_HOURS) * 3600


def _feature_map_with_images(kind, items, mode="v4"):
    """Batch just the shortlisted images. The keys include the entire source fingerprint."""
    by_id = {int(i["id"]): i for i in items}
    keys = {
        i: (kind, i, _source_hash(row), FEATURE_MODEL_VERSION, FEATURE_STD_VERSION, mode, _policy_signature(mode))
        for i, row in by_id.items()
    }
    result = {}
    with _cache_lock:
        generation = _pool_generation[kind]
        for i, key in keys.items():
            hit = _pool_images.get(key)
            if hit and hit[0] > perf_counter():
                result[i] = hit[1]
                _pool_images.move_to_end(key)
    missing = sorted(set(by_id) - set(result))
    if not missing:
        return result, 0
    select = FEATURE_SELECT_IMAGE_STD if _uses_std_vision(mode) else FEATURE_SELECT_IMAGE
    rows = sb_select_safe(FEATURE_TABLE, {
        "item_kind": "eq." + kind,
        "item_id": "in.(" + ",".join(map(str, missing)) + ")",
        "select": select,
    }, timeout=10)
    if rows is None:
        return None, len(missing)
    fresh = {}
    for row in rows:
        i = int(row["item_id"])
        if _current_feature(by_id.get(i), row) and (
            row.get("image_embedding") or row.get("image_embedding_std")
        ):
            fresh[i] = row
    with _cache_lock:
        if generation == _pool_generation[kind]:
            for i, row in fresh.items():
                _pool_images[keys[i]] = (perf_counter() + FEATURE_POOL_SECONDS, row)
            while len(_pool_images) > IMAGE_CACHE_LIMIT:
                _pool_images.popitem(last=False)
    result.update(fresh)
    return result, len(missing)


def _backend_confidence(chosen, query, feature_store_available, policy=None):
    if not chosen:
        return _confidence_for_ranked([])
    if not feature_store_available:
        return _pending_confidence()
    policy = policy or get_rank_policy(requested=None, for_notification=True)
    ranked = _cached_ranked_payload(chosen, query, policy=policy)
    if ranked is None:
        return _pending_confidence()
    return _confidence_for_ranked(ranked)


def _resolved_status(kind):
    return "已找回" if kind == "lost" else "已认领"


class MatchReadFailure(RuntimeError):
    """A required read failed. Empty lists are reserved for successful reads."""


@app.errorhandler(MatchReadFailure)
def match_read_error(error):
    message = "物品数据暂时读取失败，请稍后重试。"
    if request.path.startswith("/api/"):
        if error.args == (FEATURE_TABLE,):
            return jsonify(error="AI 特征读取暂时失败，请稍后重试。", code="feature_read_failed", retryable=True), 503
        return jsonify(error=message, code="match_read_failed", retryable=True), 503
    return render_template("match.html", read_error=message), 503


def _required_items(table, params):
    rows = sb_select_safe(table, params, timeout=10)
    if rows is None:
        raise MatchReadFailure(table)
    return rows


def _query_item(table, item_id):
    rows = _required_items(table, {"id": f"eq.{item_id}", "limit": "1"})
    return rows[0] if rows else None


def _visual_recall(scored, feature_map, query_feature, limit):
    """Rank only current, visible candidates using raw CLS cosine, before clipping."""
    if not limit or not _std_usable(query_feature):
        return [], 0
    ranked = []
    for entry in scored:
        row = feature_map.get(entry["key"])
        if not entry["candidate"].get("image_url") or not _std_usable(row):
            continue
        raw = _cosine(query_feature["image_embedding_std"],row["image_embedding_std"])
        if raw is not None:
            ranked.append((raw, entry))
    ranked.sort(key=lambda x: (-x[0], str(x[1]["candidate"]["id"])))
    return [entry for _,entry in ranked[:limit]],len(ranked)


def build_match_payload(kind, item_id, real=False, rank_mode=None, *, for_notification=False):
    started = perf_counter()
    # 6.2.1：页面默认 / API 默认 / 后台重算 / 通知全部经 get_rank_policy。
    # for_notification=True 时忽略请求参数，永远使用服务端默认策略（DEFAULT_RANK_MODE）。
    policy = get_rank_policy(requested=rank_mode, for_notification=for_notification)
    mode = policy["rank_mode"]
    query_table = get_table_name(kind)
    candidate_kind = "found" if kind == "lost" else "lost"
    candidate_table = get_table_name(candidate_kind)
    def timed_run(fn, *args):
        t0 = perf_counter()
        result = fn(*args)
        return result, round((perf_counter() - t0) * 1000, 1)

    # Worker threads have no Flask request context. Propagate failures explicitly.
    query_future = _match_reads.submit(timed_run, _query_item, query_table, item_id)
    candidates_future = _match_reads.submit(
        timed_run, _required_items, candidate_table, {"order": "id.desc"}
    )
    query_feature_future = _match_reads.submit(timed_run, _query_features, kind, item_id, mode)
    candidate_rows_future = _match_reads.submit(timed_run, _feature_rows, candidate_kind, mode)
    query, query_db_ms = query_future.result()
    candidates, candidates_db_ms = candidates_future.result()
    query_rows, query_feature_db_ms = query_feature_future.result()
    candidate_rows, candidate_feature_db_ms = candidate_rows_future.result()
    query_feature_row = query_rows[0] if query_rows else None
    if not service.active(query):
        return None
    if real and not is_visible_item(query, True):
        return None
    t_query = perf_counter()

    candidates = [
        candidate for candidate in candidates
        if service.active(candidate)
        and is_visible_item(candidate, real)
        and (not for_notification or is_visible_item(candidate, True) == is_visible_item(query, True))
    ]
    t_candidates = perf_counter()

    query_feature = _current_feature(query, query_feature_row)
    current_items = {int(c["id"]): c for c in candidates}
    feature_map = {}
    for row in (candidate_rows or []):
        if _current_feature(current_items.get(int(row["item_id"])), row):
            feature_map[_item_key(candidate_kind, row.get("item_id"))] = row
    feature_store_available = candidate_rows is not None and query_rows is not None
    t_features = perf_counter()

    scored = []
    for candidate in candidates:
        key = _item_key(candidate_kind, candidate.get("id"))
        lost_item, found_item = (
            (query, candidate) if kind == "lost" else (candidate, query)
        )
        rule_score, rule_reasons = calc_match_score(
            lost_item, found_item, location_policy=policy["location_policy"]
        )
        # Defer building URLs, signing tickets and detailed scoring until after retrieval.
        payload = _cache_flags(candidate, feature_map.get(key))
        payload["retrieval_source"] = "rule"
        scored.append({
            "payload": payload,
            "rule_reasons": rule_reasons,
            "rule_score": rule_score,
            "key": key,
            "candidate": candidate,
        })

    scored.sort(
        key=lambda entry: (
            -entry["rule_score"],
            str(entry["candidate"].get("id")),
        )
    )

    rule_top = scored[:AI_CANDIDATE_LIMIT]
    rule_keys = {entry["key"] for entry in rule_top}
    chosen = list(rule_top)
    chosen_keys = set(rule_keys)
    semantic_keys = set()
    semantic_added = 0

    if (
        feature_store_available
        and _feature_usable(query_feature)
        and feature_map
    ):
        semantic = []
        for entry in scored:
            candidate_feature = feature_map.get(entry["key"])
            if not candidate_feature:
                continue
            text_score = _text_similarity(query_feature, candidate_feature)
            if text_score is not None:
                semantic.append((text_score, entry))
                if _text_complete(query, query_feature) and entry["payload"]["text_cached"]:
                    entry["payload"]["cached_text_score"] = text_score
        semantic.sort(
            key=lambda pair: (
                -pair[0],
                -float(pair[1]["rule_score"]),
                str(pair[1]["candidate"].get("id")),
            )
        )
        for _text_score, entry in semantic[:SEMANTIC_EXTRA_LIMIT]:
            semantic_keys.add(entry["key"])
            if entry["key"] not in chosen_keys:
                chosen.append(entry)
                chosen_keys.add(entry["key"])
                semantic_added += 1

    for entry in chosen:
        in_rule = entry["key"] in rule_keys
        in_semantic = entry["key"] in semantic_keys
        if in_rule and in_semantic:
            entry["payload"]["retrieval_source"] = "rule+semantic"
        elif in_semantic:
            entry["payload"]["retrieval_source"] = "semantic"

    visual_limit = VISUAL_RECALL_K if _uses_std_vision(mode) and query.get("image_url") else 0
    visual_top, visual_scanned = _visual_recall(scored, feature_map, query_feature, visual_limit)
    visual_added = 0
    for entry in visual_top:
        if entry["key"] in chosen_keys:
            entry["payload"]["retrieval_source"] += "+visual"
        else:
            entry["payload"]["retrieval_source"] = "visual"
            chosen_keys.add(entry["key"])
            chosen.append(entry)
            visual_added += 1

    m3e_query_feature = None
    m3e_feature_map = {}
    if mode == "h":
        # 路径 A：只读取预计算 M3E 向量（item_text_m3e），不在 Render 进程内加载 torch。
        # 任一当前查询/召回候选缺失、过期或版本不符 → 整次请求回退 H_FALLBACK（默认 B*）。
        fallback_reason = None
        try:
            query_m3e_rows = sb_select_safe(FEATURE_M3E_TABLE, {
                "item_kind": f"eq.{kind}",
                "item_id": f"eq.{int(item_id)}",
                "status": "eq.ready",
                "limit": "1",
            }, timeout=10)
            chosen_ids = sorted({int(entry["candidate"]["id"]) for entry in chosen})
            candidate_m3e_rows = []
            if chosen_ids and query_m3e_rows is not None:
                candidate_m3e_rows = sb_select_safe(FEATURE_M3E_TABLE, {
                    "item_kind": f"eq.{candidate_kind}",
                    "item_id": "in.(" + ",".join(str(i) for i in chosen_ids) + ")",
                    "status": "eq.ready",
                }, timeout=10)
        except Exception:
            query_m3e_rows = None
            candidate_m3e_rows = None
        if query_m3e_rows is None or candidate_m3e_rows is None:
            fallback_reason = "m3e_read_failed"
        else:
            query_row = next((r for r in query_m3e_rows if _m3e_row_valid(r, query)), None)
            m3e_query_feature = _m3e_feature(query_row, query) if query_row else None
            if m3e_query_feature is None:
                fallback_reason = "m3e_missing_query"
            else:
                by_cid = {}
                for r in candidate_m3e_rows:
                    try:
                        by_cid.setdefault(int(r.get("item_id")), []).append(r)
                    except Exception:
                        continue
                for entry in chosen:
                    candidate = entry["candidate"]
                    rows_c = by_cid.get(int(candidate["id"]), [])
                    row_valid = next((r for r in rows_c if _m3e_row_valid(r, candidate)), None)
                    feat = _m3e_feature(row_valid, candidate) if row_valid else None
                    if feat is None:
                        fallback_reason = f"m3e_missing_candidate:{candidate_kind}:{candidate['id']}"
                        break
                    m3e_feature_map[entry["key"]] = feat
        if fallback_reason is not None:
            old_policy = policy
            fb_mode = H_FALLBACK if H_FALLBACK in RANK_POLICIES else "bstar"
            policy = dict(RANK_POLICIES[fb_mode])
            policy.update({
                "requested_rank": old_policy["requested_rank"],
                "requested_mode": old_policy["requested_mode"],
                "experiment": old_policy["experiment"],
                "fallback": fallback_reason,
                "server_default": old_policy["server_default"],
                "policy_version": old_policy["policy_version"],
            })
            mode = policy["rank_mode"]
            m3e_query_feature = None
            m3e_feature_map = {}

    t_score = perf_counter()
    query_has_image = bool(str(query.get("image_url") or "").strip())
    if _uses_std_vision(mode):
        query_has_visual = bool(query_feature and _std_usable(query_feature))
        image_items = [
            e["candidate"] for e in chosen
            if e["candidate"].get("image_url") and e["payload"]["image_std_cached"]
        ] if query_has_image and query_has_visual else []
    else:
        query_has_visual = bool(query_feature and query_feature.get("image_embedding"))
        image_items = [
            e["candidate"] for e in chosen
            if e["candidate"].get("image_url") and e["payload"]["image_cached"]
        ] if query_has_image and query_has_visual else []
    reused = {}
    if visual_limit and _uses_std_vision(mode):
        for item in image_items:
            row = feature_map.get(_item_key(candidate_kind,item["id"]))
            if _std_usable(row):
                reused[int(item["id"])] = row
    images, image_reads = _feature_map_with_images(
        candidate_kind,[it for it in image_items if int(it["id"]) not in reused],mode)
    if images is None:
        feature_store_available = False
        images = {}
    images.update(reused)
    # Do not mix incompatible text scales in a partially cached result list.
    share = H_MINI_SHARE if mode=="h" and chosen and all(
        e["payload"].get("cached_text_score") is not None for e in chosen) else 0.0
    t_images = perf_counter()
    visual_cached = 0
    visual_needs = 0
    visual_missing = 0
    for entry in chosen:
        candidate = entry["candidate"]
        item_payload = entry["payload"]
        lost, found = (query, candidate) if kind == "lost" else (candidate, query)
        attribute, reasons = ai_attribute_score(lost, found, location_policy=policy["location_policy"])
        penalty, penalties = ai_conflict_penalties(lost, found)
        item_payload.update({
            "id": str(candidate["id"]), "item_name": candidate.get("item_name"),
            "rule_score": entry["rule_score"], "rule_reasons": entry["rule_reasons"],
            "attribute_score": attribute, "attribute_reasons": reasons,
            "conflict_penalty": penalty, "penalty_reasons": penalties,
        })
        if not for_notification:
            item_payload.update(ai_item_payload(candidate, candidate_kind))
            item_payload["feature_ticket"] = _issue_feature_ticket(
                candidate_kind, candidate["id"], _source_hash(candidate)
            )
        candidate_has_image = bool(
            str(candidate.get("image_url") or "").strip()
        )
        visual_view = "std" if _uses_std_vision(mode) else "letterbox"
        if not (query_has_image and candidate_has_image):
            item_payload["visual_mode"] = "missing_image"
            item_payload["visual_view"] = visual_view
            visual_missing += 1
        else:
            raw_visual = None
            image_feature = images.get(int(candidate["id"]))
            if query_feature and image_feature is not None:
                if _uses_std_vision(mode):
                    raw_visual = _cosine(
                        query_feature.get("image_embedding_std"),
                        image_feature.get("image_embedding_std"),
                    )
                else:
                    raw_visual = _cosine(
                        query_feature.get("image_embedding"),
                        image_feature.get("image_embedding"),
                    )
            if raw_visual is not None:
                cached_visual = _scale_similarity(
                    raw_visual, FEATURE_VISION_LOW, FEATURE_VISION_HIGH
                )
                item_payload["cached_visual_score"] = round(
                    float(cached_visual), 2
                )
                item_payload["cached_visual_raw"] = round(float(raw_visual), 6)
                item_payload["visual_mode"] = "cached"
                item_payload["visual_view"] = visual_view
                visual_cached += 1
            else:
                # 双方都有图片，但缓存缺失/过期；由浏览器补算并回写。
                item_payload["visual_mode"] = "needs_image"
                item_payload["visual_view"] = visual_view
                visual_needs += 1
        if mode in ("bstar", "h"):
            text_for_fused = item_payload.get("cached_text_score")
            if mode == "h":
                # H：文本通道换 M3E（0.75–0.97，512 维）；语义召回仍用 MiniLM。
                m3e_candidate = m3e_feature_map.get(entry["key"])
                text_for_fused = _m3e_text_similarity(m3e_query_feature, m3e_candidate)
                if text_for_fused is not None:
                    if share:
                        mini = item_payload["cached_text_score"]
                        item_payload.update(minilm_score=mini,m3e_score=text_for_fused)
                        text_for_fused = (1-share)*text_for_fused + share*mini
                    item_payload["cached_text_score"] = text_for_fused
                    item_payload["cached_text_model"] = "m3e+minilm" if share else "m3e"
                else:
                    item_payload["cached_text_model"] = "m3e_missing"
            elif (
                text_for_fused is None
                and query_feature
                and _text_complete(query, query_feature)
            ):
                candidate_feature = feature_map.get(entry["key"])
                if candidate_feature:
                    text_for_fused = _text_similarity(query_feature, candidate_feature)
            visual_for_fused = (
                item_payload.get("cached_visual_score")
                if item_payload.get("visual_mode") == "cached"
                else None
            )
            fused, base_fused, missing_weight = _policy_fused(
                attribute, text_for_fused, visual_for_fused, penalty,
                query_has_image, policy,
            )
            item_payload.update({
                "fused_score": fused,
                "base_fused_score": base_fused,
                "text_score": (
                    round(float(text_for_fused), 2)
                    if text_for_fused is not None else None
                ),
                "visual_score": (
                    round(float(visual_for_fused), 2)
                    if visual_for_fused is not None else None
                ),
                "text_used": text_for_fused is not None,
                "visual_used": visual_for_fused is not None,
                "type_conflict": _has_type_conflict(penalties),
                "m2_missing_weight": round(missing_weight, 4),
                "location_policy": policy["location_policy"],
                "text_model": ("m3e+minilm" if share else "m3e" if mode == "h" else "minilm"),
            })
    t_visual_end = perf_counter()
    if for_notification:
        query_with_policy = dict(query)
        query_with_policy["_effective_policy"] = policy
        return query_with_policy, chosen, feature_store_available
    if chosen and not feature_store_available:
        raise MatchReadFailure(FEATURE_TABLE)

    if _uses_std_vision(mode):
        if visual_needs:
            confidence = _pending_confidence()
        else:
            ranked_payloads = sorted(
                [entry["payload"] for entry in chosen],
                key=lambda item: (
                    -float(item.get("fused_score") or 0),
                    -float(item.get("rule_score") or 0),
                    str(item.get("id")),
                ),
            )
            confidence = _confidence_for_ranked(ranked_payloads)
    else:
        confidence = _backend_confidence(chosen, query, feature_store_available, policy=policy)

    query_payload = ai_item_payload(query, kind)
    query_ticket = _issue_feature_ticket(
        kind, query.get("id"), _source_hash(query)
    )
    query_payload["feature_ticket"] = query_ticket
    query_payload.update(_cache_flags(query, query_feature, full=True))

    result = {
        "query_kind": kind,
        "candidate_kind": candidate_kind,
        "query": query_payload,
        "candidates": [entry["payload"] for entry in chosen],
        "candidate_total": len(scored),
        "candidate_limit": AI_CANDIDATE_LIMIT + (SEMANTIC_EXTRA_LIMIT if semantic_keys else 0) + len(visual_top),
        "truncated": len(scored) > len(chosen),
        "rank_mode": mode,
        "server_default_rank_mode": policy["server_default"],
        "experiment_mode": policy["experiment"],
        "requested_rank": policy["requested_rank"],
        "requested_mode": policy.get("requested_mode"),
        "effective_mode": mode,
        "fallback_reason": policy["fallback"],
        "policy_fallback": policy["fallback"],
        "policy": {
            "version": policy["policy_version"],
            "name": policy["name"],
            "rank_mode": policy["rank_mode"],
            "recall_text": policy["recall_text"],
            "rerank_text": "m3e+minilm" if share else policy["rerank_text"],
            "mini_share": share,
            "vision_view": policy["vision_view"],
            "vision_preprocess": policy["vision_preprocess"],
            "location_policy": policy["location_policy"],
            "text_thresholds": list(policy["text_thresholds"]),
            "vision_thresholds": list(policy["vision_thresholds"]),
            "mapping": policy["mapping"],
            "m2": policy["m2"],
            "m2_lambda": policy["m2_lambda"],
            "m2_b": policy["m2_b"],
        },
        "feature_model_version": FEATURE_MODEL_VERSION,
        "feature_std_version": FEATURE_STD_VERSION,
        "feature_ticket": query_ticket,
        "confidence": confidence,
        "visual": {
            "cached": visual_cached,
            "needs_image": visual_needs,
            "missing_image": visual_missing,
            "view": "std" if _uses_std_vision(mode) else "letterbox",
        },
        "feature_cache": {
            "text_reused": sum("cached_text_score" in e["payload"] for e in chosen),
            "available": bool(feature_store_available and query_feature),
            "writable": feature_store_available,
            "read_failed": not feature_store_available,
            "query_cached": _feature_usable(query_feature),
            "candidate_cached": sum(
                1 for entry in chosen
                if entry["key"] in feature_map
            ),
            "visual_reused": visual_cached,
            "visual_need_media": visual_needs,
            "visual_missing": visual_missing,
            "semantic_added": semantic_added,
            "visual_added": visual_added,
            "visual_scanned": visual_scanned,
            "visual_limit": visual_limit,
        },
        "retrieval": {
            "rule_top": len(rule_top),
            "semantic_added": semantic_added,
            "union": len(chosen),
        },
    }
    result.update(event_data(kind,query,chosen))
    result["timings"] = {
        "db_wall_ms": round((t_query - started + t_images - t_score) * 1000, 1),
        "image_db_ms": round((t_images - t_score) * 1000, 1),
        "image_ids_requested": image_reads,
        "query_db_ms": query_db_ms,
        "candidates_db_ms": candidates_db_ms,
        "query_feature_db_ms": query_feature_db_ms,
        "candidate_features_db_ms": candidate_feature_db_ms,
        "filter_ms": round((t_candidates - t_query) * 1000, 1),
        "feature_prep_ms": round((t_features - t_candidates) * 1000, 1),
        "score_retrieval_ms": round((t_score - t_features) * 1000, 1),
        "visual_cache_ms": round((t_visual_end - t_images) * 1000, 1),
        "total_ms": round((perf_counter() - started) * 1000, 1),
    }
    result["lost" if kind == "lost" else "found"] = query_payload
    return result


@app.route("/api/ai-match/<int:lost_id>")
def ai_match_candidates(lost_id):
    """保留原始规则候选，额外补充语义候选，浏览器融合。"""
    if not rate_limit(f"ai_match:{get_client_ip()}", 40, 60):
        return jsonify({
            "error": "Too many requests. Please retry later.",
        }), 429
    if not check_supabase_config():
        return jsonify({
            "error": "Supabase configuration is missing.",
        }), 503
    payload = build_match_payload(
        "lost",
        lost_id,
        real=request.args.get("real") == "1",
        rank_mode=request.args.get("rank"),
    )
    if payload is None:
        return jsonify({
            "error": "失物不存在或已找回。",
        }), 404
    response = jsonify(payload)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/api/ai-match/found/<int:found_id>")
def ai_match_found_candidates(found_id):
    """招领→失物候选（双向匹配）。"""
    if not rate_limit(f"ai_match:{get_client_ip()}", 40, 60):
        return jsonify({
            "error": "Too many requests. Please retry later.",
        }), 429
    if not check_supabase_config():
        return jsonify({
            "error": "Supabase configuration is missing.",
        }), 503
    payload = build_match_payload(
        "found",
        found_id,
        real=request.args.get("real") == "1",
        rank_mode=request.args.get("rank"),
    )
    if payload is None:
        return jsonify({
            "error": "招领信息不存在或已认领。",
        }), 404
    response = jsonify(payload)
    response.headers["Cache-Control"] = "no-store"
    return response


# ------------------------------------------------------------
# 8.4 站内通知：新发布时双向生成，不保存固定匹配结果
# ------------------------------------------------------------

def _notification_dedupe_key(recipient_kind, recipient_id, candidate_kind, candidate_id):
    return (
        f"new_match:{recipient_kind}:{int(recipient_id)}:"
        f"{candidate_kind}:{int(candidate_id)}"
    )


def _insert_notification(
    recipient_kind,
    recipient_item,
    candidate_kind,
    candidate_item,
    score,
    reasons,
    preliminary=False,
):
    recipient_name = str(recipient_item.get("item_name") or "未命名物品")[:80]
    candidate_name = str(candidate_item.get("item_name") or "未命名物品")[:80]
    actor_label = "失物" if candidate_kind == "lost" else "招领"
    recipient_label = "失物" if recipient_kind == "lost" else "招领"
    title = f"有新{actor_label}可能匹配你的{recipient_label}"[:200]
    body = (
        f"《{candidate_name}》与你的《{recipient_name}》参考分 {score:.0f}，"
        "请核对物品细节后查看详情。"
    )[:1000]
    if preliminary:
        title = "有一条描述相近的线索，请核对"
        body = f"《{candidate_name}》与你的《{recipient_name}》名称、描述和地点相近，仅供人工核对。"[:1000]
    payload = {
        "score": round(float(score), 2),
        "confidence": "preliminary" if preliminary else "high",
        "reasons": [str(reason)[:120] for reason in (reasons or [])[:6]],
        "candidate_name": candidate_name,
        # 通知由后台线程生成，可能没有请求上下文，不能依赖 url_for。
        "candidate_detail_url": (
            f"/detail/{candidate_kind}/{int(candidate_item.get('id'))}"
        ),
    }
    row = {
        "recipient_kind": recipient_kind,
        "recipient_item_id": int(recipient_item.get("id")),
        "type": "new_match",
        "candidate_kind": candidate_kind,
        "candidate_id": int(candidate_item.get("id")),
        "score": round(float(score), 2),
        "title": title,
        "body": body,
        "payload": payload,
        "dedupe_key": _notification_dedupe_key(
            recipient_kind,
            recipient_item.get("id"),
            candidate_kind,
            candidate_item.get("id"),
        ),
    }
    return sb_insert_ignore(NOTIFICATION_TABLE, row)


def _preliminary_match(query, chosen):
    """A single record needs matching details to qualify for a preliminary lead."""
    if not chosen:
        return None
    ordered = sorted(chosen, key=lambda e: -e["rule_score"])
    top = ordered[0]
    other = top["candidate"]
    if top["rule_score"] < 90 or top["payload"]["conflict_penalty"]:
        return None
    if len(ordered) > 1 and top["rule_score"] - ordered[1]["rule_score"] < 10:
        return None
    for key, length, threshold in (
        ("item_name", 3, .75), ("description", 8, .65), ("location", 3, .75)
    ):
        left, right = query.get(key), other.get(key)
        if key == "location":
            left, right = comparable_location(left), comparable_location(right)
        if not (_known_match_value(left) and _known_match_value(right)):
            return None
        if min(len(str(left).strip()), len(str(right).strip())) < length:
            return None
        if similarity(left, right) < threshold:
            return None
    return top


def notify_new_item(kind, item_id):
    """Match on the server even when the publisher closes the page before any feature upload."""
    result = build_match_payload(kind, item_id, for_notification=True)
    if not result:
        return
    item, chosen, available = result
    if not chosen:
        return
    candidate_kind = "found" if kind == "lost" else "lost"
    notify_policy = item.get("_effective_policy") or get_rank_policy(requested=None, for_notification=True)
    # H 路径 A 首版：H 请求整次回退（H 未启用 / M3E 缺失 / 读失败）时禁发新的高置信通知，避免用 B* 结果冒充 H。
    if str(notify_policy.get("fallback") or "").startswith(("h_", "m3e_")):
        return False  # durable H job must stay pending until inference is complete
    ranked = _cached_ranked_payload(chosen, item, bound_missing=True, policy=notify_policy) if available else None
    if ranked and ranked[0]["incomplete"]:
        ranked = None
    preliminary = False
    if ranked and _confidence_for_ranked(ranked)["level"] == "high":
        best = ranked[0]
        candidate = next(e["candidate"] for e in chosen if e["payload"]["id"] == best["id"])
        score = best["fused_score"]
        reasons = list(best["attribute_reasons"])
        for label, key in (("文本语义分", "text_score"), ("视觉分", "visual_score")):
            if best[key] is not None:
                reasons.append(f"{label} {best[key]:.2f}")
    else:
        # Never override an actual weak AI result with a rule-only high.
        top = _preliminary_match(item, chosen)
        if not top:
            if not available:
                raise MatchReadFailure(FEATURE_TABLE)
            return
        evidence = top["payload"]
        if (evidence.get("cached_text_score") is not None
                and (evidence["visual_mode"] != "needs_image"
                     or evidence["cached_text_score"] < CONFIDENCE_TEXT_MIN)):
            return
        if evidence.get("cached_visual_score", 100) < CONFIDENCE_VISUAL_MIN:
            return
        candidate = top["candidate"]
        score = top["rule_score"]
        reasons = top["rule_reasons"]
        preliminary = True

    # Each direction has its own database uniqueness key. A partial write is safe to replay.
    saved = []
    for to_kind, to_item, from_kind, from_item in (
        (candidate_kind, candidate, kind, item),
        (kind, item, candidate_kind, candidate),
    ):
        saved.append(_insert_notification(
            to_kind, to_item, from_kind, from_item, score, reasons, preliminary
        ))
    if not all(saved):
        raise MatchReadFailure(NOTIFICATION_TABLE)


_notify_lock = Lock()
_h_gate = Lock()
_h_active = False
_h_next = 0.0
_h_timer = None
_h_requested = False
_h_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="m3e")
_H_JOBS = "h_match_jobs"


def _h_commit(job, item):
    from m3e_lite import encode
    title = str(item.get("item_name") or "")
    desc = str(item.get("description") or "")
    if not title.strip():
        raise ValueError("missing item_name")
    record = dict(source_hash=_text_source_hash(item), model_version=FEATURE_M3E_MODEL,
                  model_revision=FEATURE_M3E_REVISION, prep_version=FEATURE_M3E_PREP,
                  name_hex=encode("物品名称：" + title).hex(),
                  desc_hex=encode("物品描述：" + desc).hex() if desc.strip() else None)
    body = dict(k=job["item_kind"], ident=job["item_id"], token=job["generation"], rec=record)
    res = requests.post(f"{SUPABASE_URL}/rest/v1/rpc/h_commit_vector",
                        headers=get_headers(), json=body, timeout=12)
    res.raise_for_status()
    return res.json() is True


def _h_process(job):
    kind, ident = job["item_kind"], int(job["item_id"])
    filt = {"item_kind": "eq."+kind, "item_id": f"eq.{ident}",
            "generation": "eq."+job["generation"]}
    item = _query_item(get_table_name(kind), ident)
    if service.active(item):
        rows = _required_items(FEATURE_M3E_TABLE,
                               {k:v for k,v in filt.items() if k != "generation"})
        if not any(_m3e_row_valid(row,item) for row in rows):
            if os.getenv("H_LITE_ENCODER") != "1":
                return "wait_external"
            if not _h_commit(job,item):
                return "changed"
        if DEFAULT_RANK_MODE == "h":
            # Recheck job ownership after network I/O. A new edit has a new generation.
            if not _required_items(_H_JOBS, dict(filt, select="generation")):
                return "changed"
            if notify_new_item(kind,ident) is False:
                return "wait_candidates"
    if not sb_delete_where(_H_JOBS, filt):
        raise MatchReadFailure(_H_JOBS)
    return None


def _h_drain():
    global _h_active, _h_next, _h_timer, _h_requested
    from datetime import timezone
    now = lambda: datetime.now(timezone.utc)
    retry = None
    try:
        # Bounded polling also catches features supplied by the external worker.
        for cycle in range(4):
            jobs = _required_items(_H_JOBS, {"order":"due_at.asc","limit":"6"})
            delayed = False
            for job in jobs:
                if job.get("due_at"):
                    due = datetime.fromisoformat(job["due_at"].replace("Z","+00:00"))
                    seconds = (due-now()).total_seconds()
                    if seconds > 0:
                        retry = min(retry or 300, seconds+1)
                        delayed = True
                        break
                try:
                    reason = _h_process(job)
                except Exception as exc:
                    reason = type(exc).__name__[:64]
                    app.logger.warning("H job deferred: %s",reason)
                if reason and reason != "changed":
                    attempts = int(job["attempts"])+1
                    due = now()+timedelta(seconds=min(300,5*2**min(6,attempts-1)))
                    retry = min(retry or 300, max(5, (due-now()).total_seconds()+1))
                    sb_update_where(_H_JOBS,{"generation":"eq."+job["generation"]},
                                    {"attempts":attempts,"due_at":due.isoformat(),"reason":reason})
            if delayed or len(jobs)<6:
                break
            retry = 2
    except Exception as exc:
        app.logger.warning("H queue unavailable: %s",type(exc).__name__)
        retry = 60
    finally:
        with _h_gate:
            _h_active = False
            _h_next = perf_counter()+15
            if _h_requested:
                retry = 1
                _h_requested = False
            if retry and os.getenv("H_DURABLE_JOBS")=="1" and ENABLE_H:
                _h_timer = Timer(retry, _h_start, args=(True,))
                _h_timer.daemon = True
                _h_timer.start()


def _h_start(force):
    global _h_active, _h_requested, _h_timer
    with _h_gate:
        if _h_active:
            _h_requested = _h_requested or force
        elif force or perf_counter()>=_h_next:
            if _h_timer:
                _h_timer.cancel()
                _h_timer = None
            _h_active=True
            _h_pool.submit(_h_drain)


@app.after_request
def _h_wake(response):
    if ENABLE_H and os.getenv("H_DURABLE_JOBS")=="1" and request.endpoint != "static":
        _h_start(request.method=="POST")
    return response


_notify_pending = {}
_notify_recent = OrderedDict()


def _notify_worker(kind, item_id):
    key = (kind, item_id)
    while True:
        success = False
        for attempt in range(2):
            try:
                notify_new_item(kind, item_id)
                success = True
                break
            except MatchReadFailure:
                if attempt == 0:
                    sleep(.25)
                else:
                    app.logger.warning("通知数据暂不可用 %s #%s", kind, item_id)
            except Exception:
                app.logger.exception("生成站内通知失败 %s #%s", kind, item_id)
                break
        with _notify_lock:
            if _notify_pending[key]:
                # Features arrived during the previous run. Do not lose the second comparison.
                _notify_pending[key] = False
                continue
            _notify_pending.pop(key)
            _notify_recent[key] = perf_counter() + (600 if success else 15)
            _notify_recent.move_to_end(key)
            while len(_notify_recent) > 256:
                _notify_recent.popitem(last=False)
            return


def queue_new_item_notifications(kind, item_id, *, recovery=False):
    key = (kind, int(item_id))
    with _notify_lock:
        if key in _notify_pending:
            if not recovery:
                _notify_pending[key] = True
            return
        if recovery and _notify_recent.get(key, 0) > perf_counter():
            return
        _notify_pending[key] = False
    if os.environ.get("NOTIFY_SYNC") == "1":
        _notify_worker(*key)
    else:
        _notify_jobs.submit(_notify_worker, *key)


def clear_item_notifications(kind, item_id):
    sb_delete_where(
        NOTIFICATION_TABLE,
        {
            "recipient_kind": f"eq.{kind}",
            "recipient_item_id": f"eq.{int(item_id)}",
        },
    )
    sb_delete_where(
        NOTIFICATION_TABLE,
        {
            "candidate_kind": f"eq.{kind}",
            "candidate_id": f"eq.{int(item_id)}",
        },
    )


def on_item_status_changed(kind, item_id, new_status):
    if new_status == _resolved_status(kind):
        clear_item_notifications(kind, item_id)


def cleanup_item_side_data(kind, item_id):
    """删除物品后清理其缓存特征与相关站内通知；不触碰原业务表。"""
    sb_delete_where(
        FEATURE_TABLE,
        {"item_kind": f"eq.{kind}", "item_id": f"eq.{int(item_id)}"},
    )
    _expire_feature_pool(kind)
    clear_item_notifications(kind, item_id)


# ============================================================
# 9. 首页、失物招领发布与查询
# ============================================================

@app.route("/ai-match-test")
def ai_match_test():
    if not (
        require_admin()
        or os.environ.get("ENABLE_TEST_PAGES") == "1"
    ):
        abort(404)

    return render_template("ai-match-test.html")


@app.route("/ai-test")
def ai_test():
    if not (
        require_admin()
        or os.environ.get("ENABLE_TEST_PAGES") == "1"
    ):
        abort(404)

    return render_template("ai-test.html")


def visible_record(item):
    return is_visible_item(item, request.args.get("real") == "1")


def paginate(records, size):
    pages = max(1, (len(records) + size - 1) // size)
    page = min(pages, max(1, request.args.get("page", 1, type=int)))
    def link(number):
        from urllib.parse import urlencode
        return request.path + "?" + urlencode(dict(request.args, page=number))
    start = (page - 1) * size
    return records[start:start + size], dict(
        total=len(records), pages=pages, page=page, prev=link(page-1), next=link(page+1)
    )


@app.route("/")
def index():
    fields = "id,item_name,status,location,category,event_date,created_at,image_url,description"
    lost_items = sb_select(
        "lost_items",
        {"order": "id.desc", "select": fields},
    )

    found_items = sb_select(
        "found_items",
        {"order": "id.desc", "select": fields},
    )

    feed = request.args.get("feed", "all")
    if feed not in ("lost", "found", "all"):
        feed = "all"
    lost_items = list(filter(visible_record, lost_items))
    found_items = list(filter(visible_record, found_items))
    recent = [(kind, row) for kind, rows in (("lost", lost_items), ("found", found_items))
              if feed in (kind, "all") for row in rows[:12]]
    recent.sort(key=lambda pair: pair[1].get("created_at") or "", reverse=True)
    return render_template(
        "index.html",
        lost_total=len(lost_items),
        found_total=len(found_items),
        unresolved_lost=len([
            item for item in lost_items
            if item.get("status") == "未找回"
        ]),
        unclaimed_found=len([
            item for item in found_items
            if item.get("status") == "待认领"
        ]),
        recent=recent[:12], feed=feed, real=int(request.args.get("real") == "1"),
    )


@app.route("/api/publish-assist/<kind>", methods=["POST"])
def ai_publish(kind):
    result, status = publish_suggestions(
        kind, request.get_json(silent=True), CATEGORIES, get_client_ip(), rate_limit
    )
    response = jsonify(result)
    response.headers["Cache-Control"] = "no-store"
    return response, status


@app.route("/publish/<kind>", methods=["GET", "POST"])
def publish(kind):
    if kind not in {"lost", "found"}:
        return redirect(url_for("index"))

    if request.method == "POST":
        ip = get_client_ip()

        item_name = request.form.get(
            "item_name", ""
        ).strip()

        category = request.form.get(
            "category", ""
        ).strip()

        color = request.form.get(
            "color", ""
        ).strip()

        event_date = request.form.get(
            "event_date", ""
        ).strip()

        location = request.form.get(
            "location", ""
        ).strip()

        description = request.form.get(
            "description", ""
        ).strip()

        contact = request.form.get(
            "contact", ""
        ).strip()

        image_file = request.files.get("image")

        if (
            not item_name
            or not category
            or not event_date
            or not location
            or not contact
        ):
            flash(
                "请至少填写：物品名称、类别、日期、地点、联系方式。",
                "error",
            )
            return render_template("publish.html", kind=kind)

        if (
            len(item_name) > 80
            or len(color) > 30
            or len(location) > 120
            or len(description) > 1500
            or len(contact) > 120
        ):
            flash("填写内容过长，请精简后再提交。", "error")
            return render_template("publish.html", kind=kind)

        if category not in CATEGORIES:
            flash("请选择有效的物品类别。", "error")
            return render_template("publish.html", kind=kind)

        try:
            parsed_date = datetime.strptime(event_date, "%Y-%m-%d")
        except ValueError:
            flash("日期格式不正确，请使用 YYYY-MM-DD。", "error")
            return render_template("publish.html", kind=kind)

        if not (2000 <= parsed_date.year <= 2100):
            flash("日期超出合理范围。", "error")
            return render_template("publish.html", kind=kind)

        if (
            image_file
            and image_file.filename
            and not allowed_file(image_file.filename)
        ):
            flash("图片仅支持 JPG、PNG、GIF、WebP 格式。", "error")
            return render_template("publish.html", kind=kind)

        if not rate_limit(f"publish:{ip}", 10, 60):
            flash("提交过于频繁，请稍后再试。", "error")
            return render_template("publish.html", kind=kind)

        if not check_supabase_config():
            flash(
                "发布失败：Supabase 配置缺失，请检查环境变量。",
                "error",
            )
            return render_template("publish.html", kind=kind)

        table = get_table_name(kind)

        existing_item = find_existing_record(
            table,
            item_name,
            category,
            event_date,
            location,
            contact,
        )

        if existing_item:
            existing_id = existing_item.get("id")
            existing_code = existing_item.get("manage_code")

            if owns_item(kind, existing_id, existing_code):
                flash(
                    f"该信息已发布。信息ID：{existing_id}，"
                    f"管理码：{existing_code}。请截图保存。",
                    "success",
                )
                show_code = 1
            else:
                flash(
                    f"该信息已存在（信息ID：{existing_id}）。"
                    "如为本人发布，请到“我的发布”使用信息ID和管理码管理。",
                    "warning",
                )
                show_code = None

            return redirect(
                url_for(
                    "detail",
                    kind=kind,
                    item_id=existing_id,
                    show_code=show_code,
                )
            )

        if is_duplicate_submit(ip):
            flash("请勿重复提交，请稍后再试。", "warning")
            return render_template("publish.html", kind=kind)

        image_url = upload_image_to_supabase(image_file)
        if image_file and image_file.filename and not image_url:
            flash("图片未上传成功，请选择 10 MB 以内、1600 万像素以内的清晰照片重试。","error")
            return render_template("publish.html",kind=kind),422
        manage_code = generate_manage_code()

        data = {
            "item_name": item_name,
            "category": category,
            "color": color,
            "event_date": event_date,
            "location": location,
            "description": description,
            "contact": contact,
            "status": "未找回" if kind == "lost" else "待认领",
            "created_at": now_str(),
            "image_url": image_url,
            "manage_code": manage_code,
        }

        created_item = sb_insert(table, data)

        if not created_item:
            flash("发布失败，请检查系统配置后重试。", "error")
            return render_template("publish.html", kind=kind)

        item_id = created_item.get("id")

        remember_owned_item(kind, item_id, manage_code)
        queue_new_item_notifications(kind, item_id)

        flash(
            f"发布成功！信息ID：{item_id}，"
            f"管理码：{manage_code}。请立即截图保存。",
            "success",
        )

        return redirect(
            url_for(
                "detail",
                kind=kind,
                item_id=item_id,
                show_code=1,
            )
        )

    return render_template("publish.html", kind=kind)


@app.route("/list/<kind>")
def list_items(kind):
    if kind not in {"lost", "found"}:
        return redirect(url_for("index"))

    keyword = request.args.get("keyword", "").strip()
    category = request.args.get("category", "").strip()
    location = request.args.get("location", "").strip()
    status = request.args.get("status", "").strip()

    table = get_table_name(kind)

    items = sb_select(
        table,
        {"order": "id.desc", "select": "id,item_name,status,location,category,event_date,image_url,description,color"},
    )

    start, end = request.args.get("start"), request.args.get("end")
    items = [item for item in items if visible_record(item)
             and (not start or (item.get("event_date") or "") >= start)
             and (not end or (item.get("event_date") or "9999") <= end)]
    if keyword:
        terms = keyword.casefold().split()
        def matches(item):
            text = " ".join(str(item.get(field) or "") for field in
                            ("item_name", "description", "location", "color", "category")).casefold()
            return all(term in text or (term == "水杯" and any(
                part in text for part in ("杯", "水壶", "水瓶"))) for term in terms)
        items = list(filter(matches, items))

    if category:
        items = [
            item for item in items
            if item.get("category") == category
        ]

    if location:
        location_lower = location.lower()

        items = [
            item for item in items
            if location_lower in (
                item.get("location") or ""
            ).lower()
        ]

    if status:
        items = [
            item for item in items
            if item.get("status") == status
        ]

    all_categories = CATEGORIES

    items, pager = paginate(items, 24)
    return render_template(
        "list.html", pager=pager,
        kind=kind,
        items=items,
        keyword=keyword,
        category=category,
        location=location,
        status=status,
        all_categories=all_categories,
    )


@app.route("/detail/<kind>/<int:item_id>")
def detail(kind, item_id):
    if kind not in {"lost", "found"}:
        return redirect(url_for("index"))

    table = get_table_name(kind)
    item = get_item_by_id(table, item_id)

    if not item:
        flash("未找到对应记录。", "error")
        return redirect(url_for("index"))

    comments = get_comments(kind, item_id)
    can_manage = owns_item(kind, item_id, item.get("manage_code"))
    show_code = request.args.get("show_code") == "1" and can_manage
    item_view = dict(item)
    if not can_manage:
        item_view["contact"] = service.masked(item.get("contact"))
        comments = [dict(c,contact=service.masked(c.get("contact"))) for c in comments]
    options = []
    if kind=="found" and not can_manage and service.active(item):
        options=[entry["item"] for entry in verified_posts() if entry["kind"]=="lost"
                 and service.active(entry["item"])
                 and is_visible_item(entry["item"],True)==is_visible_item(item,True)]
    manage_code = item_view.pop("manage_code", None) if can_manage else None
    item_view.pop("manage_code", None)

    return render_template(
        "detail.html",
        kind=kind,
        item=item_view, can_manage=can_manage, claim_options=options,
        show_code=show_code,
        manage_code=manage_code,
        comments=comments,
    )


@app.route("/comment/<kind>/<int:item_id>", methods=["POST"])
def add_comment(kind, item_id):
    if kind not in {"lost", "found"}:
        return redirect(url_for("index"))

    ip = get_client_ip()
    nickname = request.form.get("nickname", "").strip()
    contact = request.form.get("contact", "").strip()
    message = request.form.get("message", "").strip()

    if not nickname or not message:
        flash(
            "留言失败：昵称和留言内容不能为空。",
            "error",
        )
        return redirect(
            url_for("detail", kind=kind, item_id=item_id)
        )

    if (
        len(nickname) > 40
        or len(contact) > 80
        or len(message) > 1000
    ):
        flash("留言内容过长，请精简后再提交。", "error")
        return redirect(
            url_for("detail", kind=kind, item_id=item_id)
        )

    if not rate_limit(f"comment:{ip}", 8, 60):
        flash("留言过于频繁，请稍后再试。", "error")
        return redirect(
            url_for("detail", kind=kind, item_id=item_id)
        )

    table = get_table_name(kind)
    item = get_item_by_id(table, item_id)

    if not item:
        flash("留言失败：对应物品不存在。", "error")
        return redirect(url_for("index"))

    data = {
        "item_kind": kind,
        "item_id": item_id,
        "nickname": nickname,
        "contact": contact,
        "message": message,
        "created_at": now_str(),
    }

    created_comment = sb_insert("comments", data)

    if not created_comment:
        flash("留言失败，请稍后重试。", "error")
        return redirect(
            url_for("detail", kind=kind, item_id=item_id)
        )

    flash("留言成功，感谢你提供线索。", "success")

    return redirect(
        url_for("detail", kind=kind, item_id=item_id)
    )


# ============================================================
# 10. 正式匹配页面
# ============================================================

@app.route("/match")
def match_page():
    mode = request.args.get("mode", "").strip()
    if mode not in {"lost", "found"}:
        mode = "found" if request.args.get("found_id") else "lost"
    page_policy = get_rank_policy(requested=request.args.get("rank"))
    rank_mode = page_policy["rank_mode"]
    keyword = request.args.get("keyword", "").strip()
    category = request.args.get("category", "").strip()
    min_score_raw = request.args.get("min_score", "").strip()

    try:
        min_score = (
            int(min_score_raw)
            if min_score_raw
            else 35
        )
    except ValueError:
        min_score = 35

    selected_id = request.args.get(
        "found_id" if mode == "found" else "lost_id", type=int
    )
    def page_items(kind):
        params = {
            "select": "id,item_name,category,color,event_date,location,description,status,image_url",
            "order": "id.desc",
        }
        if kind == mode and selected_id:
            params["id"] = f"eq.{selected_id}"
        return _required_items(get_table_name(kind), params)

    lost_read = _match_reads.submit(page_items, "lost")
    found_read = _match_reads.submit(page_items, "found")
    lost_items = lost_read.result()
    found_items = found_read.result()

    lost_items = [
        item for item in lost_items
        if item.get("status") != "已找回"
    ]

    found_items = [
        item for item in found_items
        if item.get("status") != "已认领"
    ]

    lost_items = list(filter(visible_record, lost_items))
    found_items = list(filter(visible_record, found_items))
    source_items = lost_items if mode == "lost" else found_items
    opposite_items = found_items if mode == "lost" else lost_items
    eligible = []
    for obj in source_items:
        if selected_id and obj.get("id") != selected_id:
            continue
        if keyword:
            text = (
                f"{obj.get('item_name') or ''} "
                f"{obj.get('description') or ''} "
                f"{obj.get('location') or ''}"
            )

            if keyword.lower() not in text.lower():
                continue

        if category and obj.get("category") != category:
            continue

        eligible.append(obj)

    current, pager = paginate(eligible, 8)
    results = []
    for obj in current:
        candidates = []

        for opposite in opposite_items:
            lost_item, found_item = (
                (obj, opposite) if mode == "lost" else (opposite, obj)
            )
            score, reasons = calc_match_score(
                lost_item, found_item, location_policy=page_policy["location_policy"]
            )

            if score >= min_score:
                candidates.append({
                    "kind": "found" if mode == "lost" else "lost",
                    "item": opposite,
                    "score": score,
                    "reasons": (
                        "、".join(reasons)
                        if reasons
                        else "基础匹配"
                    ),
                })

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        endpoint = (
            "ai_match_found_candidates"
            if mode == "found"
            else "ai_match_candidates"
        )
        url_args = (
            {"found_id": obj.get("id")}
            if mode == "found"
            else {"lost_id": obj.get("id")}
        )
        results.append({
            "kind": mode,
            "item": obj,
            "candidates": candidates[:3],
            "ai_match_url": url_for(
                endpoint,
                real=1 if request.args.get("real") == "1" else None,
                rank=page_policy["requested_rank"] or rank_mode,
                **url_args,
            ),
        })

    all_categories = CATEGORIES

    return render_template(
        "match.html", pager=pager, selected_id=selected_id,
        results=results,
        keyword=keyword,
        category=category,
        min_score=min_score,
        all_categories=all_categories,
        mode=mode,
        rank_mode=rank_mode,
        experiment_mode=page_policy["experiment"],
        policy_fallback=page_policy["fallback"],
        requested_rank=page_policy["requested_rank"],
        server_default_rank_mode=page_policy["server_default"],
        match=url_for("match_page", mode=mode),
    )


# ============================================================
# 11. 管理码查询
# ============================================================

def _render_manage(**extra):
    return render_template("manage_lookup.html", **manage_context(**extra))


@app.route("/manage", methods=["GET", "POST"])
def manage_lookup():
    item = None
    kind = None

    if request.method == "POST":
        ip = get_client_ip()

        if not rate_limit(f"manage_lookup:{ip}", 10, 60):
            flash("查询过于频繁，请稍后再试。", "error")
            return _render_manage(item=None, kind=None), 429

        kind = request.form.get("kind", "").strip()
        item_id = request.form.get("item_id", "").strip()

        manage_code = request.form.get(
            "manage_code",
            "",
        ).strip().upper()

        if (
            kind not in {"lost", "found"}
            or not item_id
            or not item_id.isdigit()
            or not manage_code
            or len(manage_code) > 32
        ):
            flash(
                "请完整填写信息类型、信息ID和管理码。",
                "error",
            )
            return _render_manage(item=None, kind=None)

        table = get_table_name(kind)
        item = get_item_by_id(table, int(item_id))
        stored_code = str((item or {}).get("manage_code") or "").upper()

        if not item or not stored_code or not manage_code.isascii() or not hmac.compare_digest(stored_code, manage_code):
            flash(
                "未找到对应信息，或管理码错误。",
                "error",
            )
            return _render_manage(item=None, kind=None)

        remember_owned_item(kind, item.get("id"), item.get("manage_code"))

        return _render_manage(
            item=item,
            kind=kind,
            manage_code=item.get("manage_code"),
        )

    return _render_manage(item=None, kind=None)


@app.route(
    "/manage/notifications/<int:notification_id>/read",
    methods=["POST"],
)
def mark_notification_read(notification_id):
    owned = {str(r["kind"])+":"+str(r["item"]["id"]) for r in verified_posts()}
    rows = sb_select_safe(
        NOTIFICATION_TABLE,
        {
            "id": f"eq.{notification_id}",
            "select": "id,recipient_kind,recipient_item_id,read_at",
            "limit": "1",
        },
    )
    row = rows[0] if rows else None
    if (
        not row
        or f"{row.get('recipient_kind')}:{row.get('recipient_item_id')}"
        not in owned
    ):
        flash("未找到对应消息，或无权操作。", "error")
        return redirect(url_for("manage_lookup"))

    if sb_update(
        NOTIFICATION_TABLE,
        notification_id,
        {"read_at": now_str()},
    ):
        flash("已标记为已读。", "success")
    else:
        flash("操作失败，请稍后重试。", "error")
    return redirect(url_for("manage_lookup"))


@app.route("/manage/notifications/read-all", methods=["POST"])
def mark_all_notifications_read():
    ok = True
    for kind in ("lost","found"):
        ids = [str(r["item"]["id"]) for r in verified_posts() if r["kind"]==kind]
        if ids:
            ok = sb_update_where(NOTIFICATION_TABLE, {
                "recipient_kind":"eq."+kind,
                "recipient_item_id":"in.("+",".join(ids)+")",
                "read_at":"is.null"}, {"read_at":now_str()}) and ok
    if ok:
        flash("已将消息标记为已读。","success")
    else:
        flash("部分消息未更新或已读，请刷新核对。","warning")
    return redirect(url_for("manage_lookup"))


@app.route(
    "/manage/action/<kind>/<int:item_id>",
    methods=["POST"],
)
def manage_action(kind, item_id):
    if kind not in {"lost", "found"}:
        return redirect(url_for("manage_lookup"))

    ip = get_client_ip()

    if not rate_limit(f"manage_action:{ip}", 20, 60):
        flash("操作过于频繁，请稍后再试。", "error")
        return redirect(url_for("manage_lookup"))

    action = request.form.get("action", "").strip()

    manage_code = request.form.get(
        "manage_code",
        "",
    ).strip().upper()

    new_status = request.form.get("status", "").strip()

    table = get_table_name(kind)
    item = get_item_by_id(table, item_id)
    stored_code = str((item or {}).get("manage_code") or "").upper()

    if not item or not stored_code or not manage_code.isascii() or not hmac.compare_digest(stored_code, manage_code):
        flash("操作失败，管理码错误。", "error")
        return redirect(url_for("manage_lookup"))

    if action == "delete":
        if sb_delete(table, item_id):
            cleanup_item_side_data(kind, item_id)
            flash("删除成功。", "success")
        else:
            flash("删除失败，请稍后重试。", "error")
        return redirect(url_for("manage_lookup"))

    if action == "status":
        allowed_statuses = (
            LOST_STATUSES if kind == "lost" else FOUND_STATUSES
        )

        if new_status not in allowed_statuses:
            flash("状态值不合法。", "error")
            return redirect(url_for("manage_lookup"))

        if sb_update(table, item_id, {"status": new_status}):
            on_item_status_changed(kind, item_id, new_status)
            flash("状态修改成功。", "success")
        else:
            flash("状态修改失败，请稍后重试。", "error")

        return redirect(
            url_for("detail", kind=kind, item_id=item_id)
        )

    flash("未知操作。", "error")
    return redirect(url_for("manage_lookup"))


# ============================================================
# 12. 管理员登录与后台
# ============================================================

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        ip = get_client_ip()
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if not admin_credentials_configured():
            flash(
                "管理员登录未配置：请在环境变量中设置 ADMIN_USERNAME 与 ADMIN_PASSWORD（或 ADMIN_PASSWORD_HASH）。",
                "error",
            )
            return render_template("admin_login.html"), 503

        if (
            login_is_locked(ip)
            or not rate_limit(f"admin_login:{ip}", 20, 600)
        ):
            flash("登录尝试次数过多，请 10 分钟后再试。", "error")
            return render_template("admin_login.html"), 429

        if verify_admin(username[:80], password[:200]):
            clear_login_failures(ip)
            session.clear()
            session["is_admin"] = True
            session["admin_since"] = now_str()
            session["csrf_token"] = secrets.token_urlsafe(32)
            session.permanent = True
            flash("管理员登录成功。", "success")
            return redirect(url_for("admin"))

        record_login_failure(ip)
        app.logger.warning("管理员登录失败，来源 IP：%s", ip)
        flash("账号或密码错误。", "error")

    return render_template("admin_login.html")


@app.route("/admin/logout", methods=["POST"])
def admin_logout():
    if not require_admin():
        return redirect(url_for("admin_login"))

    session.clear()
    flash("已退出管理员登录。", "success")
    return redirect(url_for("index"))


@app.route("/admin")
def admin():
    if not require_admin():
        return redirect(url_for("admin_login"))

    tab = request.args.get("tab", "lost").strip()
    keyword = request.args.get("keyword", "").strip()

    if tab not in {"lost", "found", "comments"}:
        tab = "lost"

    lost_items = sb_select(
        "lost_items",
        {"order": "id.desc"},
    )

    found_items = sb_select(
        "found_items",
        {"order": "id.desc"},
    )

    comments = sb_select(
        "comments",
        {"order": "id.desc"},
    )

    lost_items = filter_admin_items(
        lost_items,
        keyword if tab == "lost" else "",
    )

    found_items = filter_admin_items(
        found_items,
        keyword if tab == "found" else "",
    )

    comments = filter_admin_comments(
        comments,
        keyword if tab == "comments" else "",
    )

    return render_template(
        "admin.html",
        active_tab=tab,
        keyword=keyword,
        lost_items=lost_items,
        found_items=found_items,
        comments=comments,
    )


@app.route(
    "/status/<kind>/<int:item_id>",
    methods=["POST"],
)
def update_status(kind, item_id):
    if not require_admin():
        return redirect(url_for("admin_login"))

    if kind not in {"lost", "found"}:
        return redirect(url_for("admin"))

    new_status = request.form.get("status", "").strip()
    allowed_statuses = LOST_STATUSES if kind == "lost" else FOUND_STATUSES

    if new_status not in allowed_statuses:
        flash("状态值不合法。", "error")
        return redirect(url_for("admin", tab=kind))

    table = get_table_name(kind)

    if sb_update(table, item_id, {"status": new_status}):
        on_item_status_changed(kind, item_id, new_status)
        flash("状态更新成功。", "success")
    else:
        flash("状态更新失败，请稍后重试。", "error")

    return redirect(url_for("admin", tab=kind))


@app.route(
    "/delete/<kind>/<int:item_id>",
    methods=["POST"],
)
def delete_item(kind, item_id):
    if not require_admin():
        return redirect(url_for("admin_login"))

    if kind not in {"lost", "found"}:
        return redirect(url_for("admin"))

    table = get_table_name(kind)
    if sb_delete(table, item_id):
        cleanup_item_side_data(kind, item_id)
        flash("记录已删除。", "success")
    else:
        flash("删除失败，请稍后重试。", "error")

    return redirect(url_for("admin", tab=kind))


@app.route(
    "/admin/comment/delete/<int:comment_id>",
    methods=["POST"],
)
def delete_comment(comment_id):
    if not require_admin():
        return redirect(url_for("admin_login"))

    if sb_delete("comments", comment_id):
        flash("留言已删除。", "success")
    else:
        flash("删除失败，请稍后重试。", "error")

    return redirect(url_for("admin", tab="comments"))


# ============================================================
# 13. 启动 Flask
# ============================================================

service.register(sys.modules[__name__])

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    # 本地默认只监听回环地址；公网部署由 Procfile 中的 gunicorn 绑定 0.0.0.0。
    host = os.environ.get("HOST", "127.0.0.1")
    app.run(host=host, port=port, debug=False, use_reloader=False)
