
import os
import sys
import campus_service as service
import secrets
import hashlib
import hmac
import math
import tempfile
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from io import BytesIO
from threading import Lock, Thread
from time import sleep, time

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
NOTIFY_THRESHOLD = 55.0
NOTIFY_CANDIDATE_OWNERS = 10
NOTIFY_NEW_OWNER = 3
FEATURE_SELECT_BASE = (
    "item_kind,item_id,source_hash,feature_status,model_version,"
    "text_model,text_dim,name_embedding,description_embedding,vision_dim"
)
FEATURE_SELECT_WITH_IMAGE = (
    FEATURE_SELECT_BASE + ",vision_model,image_embedding"
)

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


def calc_match_score(lost, found):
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

    if similarity(
        comparable_location(lost.get("location")),
        comparable_location(found.get("location")),
    ) >= 0.2:
        score += 15
        reasons.append("地点相近")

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


def ai_attribute_score(lost, found):
    """计算类别、颜色、地点的轻量级属性分。"""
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

    lost_location = comparable_location(lost.get("location"))
    found_location = comparable_location(found.get("location"))

    if (
        _known_match_value(lost_location)
        and _known_match_value(found_location)
    ):
        available = True

        if similarity(lost_location, found_location) >= 0.2:
            earned += 15
            reasons.append("地点相近")
        else:
            reasons.append("地点文字差异")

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
    name_embedding = _clean_vector(raw.get("name_embedding"))
    description_embedding = _clean_vector(raw.get("description_embedding"))
    color_features = _clean_color_features(raw.get("color_features"))
    if not (
        image_embedding
        or name_embedding
        or description_embedding
        or color_features
    ):
        return None, "no_features"

    has_text = bool(name_embedding or description_embedding)
    has_visual = bool(image_embedding)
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
    return row, None


def _feature_rows(kind, with_image=False):
    select = FEATURE_SELECT_WITH_IMAGE if with_image else FEATURE_SELECT_BASE
    return sb_select_safe(
        FEATURE_TABLE,
        {
            "item_kind": f"eq.{kind}",
            "select": select,
            "order": "item_id.asc",
        },
    )


def _get_feature(kind, item_id, with_image=False):
    select = FEATURE_SELECT_WITH_IMAGE if with_image else FEATURE_SELECT_BASE
    rows = sb_select_safe(
        FEATURE_TABLE,
        {
            "item_kind": f"eq.{kind}",
            "item_id": f"eq.{int(item_id)}",
            "select": select,
            "limit": "1",
        },
    )
    return rows[0] if rows else None


def _feature_usable(feature):
    return bool(
        feature
        and feature.get("model_version") == FEATURE_MODEL_VERSION
        and feature.get("feature_status") in {"ready", "partial"}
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


def _cache_flags(item, row):
    return {
        "feature_cached": bool(row),
        "text_cached": _text_complete(item, row),
        "image_cached": bool(row and row.get("vision_dim") == FEATURE_VECTOR_DIM),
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
                   not (r["image_embedding"] and r["name_embedding"] and r["description_embedding"])}
        if not partial:
            continue
        existing = sb_select_safe(FEATURE_TABLE, {
            "item_kind": "eq." + kind,
            "item_id": "in.(" + ",".join(map(str, partial)) + ")",
            "select": FEATURE_SELECT_WITH_IMAGE + ",color_features,ocr_text",
        })
        if existing is None:
            return False
        for old in existing:
            current = partial.get(int(old["item_id"]))
            if not current or not _feature_usable(old) or old.get("source_hash") != current["source_hash"]:
                continue
            for key in ("name_embedding","description_embedding","image_embedding",
                        "vision_model","text_model","text_dim","vision_dim","color_features","ocr_text"):
                if not current[key] and old.get(key):
                    current[key] = old[key]
            if current["image_embedding"] and current["name_embedding"]:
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
    return jsonify({"saved": len(rows), "rejected": rejected}), 200


# ------------------------------------------------------------
# 8.2 服务端轻量打分：属性 + 缓存文本 + 缓存全局视觉
# ------------------------------------------------------------

def _scale_similarity(value, low, high):
    if high <= low:
        return 0.0
    return max(0.0, min(1.0, (value - low) / (high - low))) * 100.0


def _cosine(left, right):
    if (
        not isinstance(left, list)
        or not isinstance(right, list)
        or len(left) != FEATURE_VECTOR_DIM
        or len(right) != FEATURE_VECTOR_DIM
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


def _text_similarity(query_feature, candidate_feature):
    if not (_feature_usable(query_feature) and _feature_usable(candidate_feature)):
        return None
    parts = []
    for key, weight in (
        ("name_embedding", 0.65),
        ("description_embedding", 0.35),
    ):
        raw = _cosine(query_feature.get(key), candidate_feature.get(key))
        if raw is not None:
            parts.append((
                weight,
                _scale_similarity(raw, FEATURE_TEXT_LOW, FEATURE_TEXT_HIGH),
            ))
    if not parts:
        return None
    return sum(weight * value for weight, value in parts) / sum(
        weight for weight, _ in parts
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


def _match_score(query, candidate, query_feature, candidate_feature):
    """规则/结构化分兜底；有缓存文本或全局视觉时用 V4 融合（缺失通道归一化）。"""
    rule_score, rule_reasons = calc_match_score(query, candidate)
    attribute, attribute_reasons = ai_attribute_score(query, candidate)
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

def _resolved_status(kind):
    return "已找回" if kind == "lost" else "已认领"


def build_match_payload(kind, item_id, real=False, rank_mode="v4"):
    query_table = get_table_name(kind)
    query = get_item_by_id(query_table, item_id)
    if not service.active(query):
        return None
    if real and not is_visible_item(query, True):
        return None

    candidate_kind = "found" if kind == "lost" else "lost"
    candidate_table = get_table_name(candidate_kind)
    candidates = sb_select(candidate_table, {"order": "id.desc"})
    candidates = [
        candidate for candidate in candidates
        if candidate.get("status") != _resolved_status(candidate_kind)
        and is_visible_item(candidate, real)
    ]

    query_feature = _current_feature(query, _get_feature(kind, item_id))
    candidate_rows = _feature_rows(candidate_kind)
    current_items = {int(c["id"]): c for c in candidates}
    feature_map = {}
    for row in (candidate_rows or []):
        if _current_feature(current_items.get(int(row["item_id"])), row):
            feature_map[_item_key(candidate_kind, row.get("item_id"))] = row
    feature_store_available = candidate_rows is not None

    scored = []
    for candidate in candidates:
        key = _item_key(candidate_kind, candidate.get("id"))
        lost_item, found_item = (
            (query, candidate) if kind == "lost" else (candidate, query)
        )
        rule_score, rule_reasons = calc_match_score(lost_item, found_item)
        attribute_score, attribute_reasons = ai_attribute_score(
            lost_item, found_item
        )
        penalty, penalty_reasons = ai_conflict_penalties(
            lost_item, found_item
        )
        payload = ai_item_payload(candidate, candidate_kind)
        payload.update({
            "rule_score": rule_score,
            "rule_reasons": rule_reasons,
            "attribute_score": attribute_score,
            "attribute_reasons": attribute_reasons,
            "conflict_penalty": penalty,
            "penalty_reasons": penalty_reasons,
            **_cache_flags(candidate, feature_map.get(key)),
            "feature_ticket": _issue_feature_ticket(
                candidate_kind,
                candidate.get("id"),
                _source_hash(candidate),
            ),
            "retrieval_source": "rule",
        })
        scored.append({
            "payload": payload,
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

    query_payload = ai_item_payload(query, kind)
    query_ticket = _issue_feature_ticket(
        kind, query.get("id"), _source_hash(query)
    )
    query_payload["feature_ticket"] = query_ticket
    query_payload.update(_cache_flags(query, query_feature))

    result = {
        "query_kind": kind,
        "candidate_kind": candidate_kind,
        "query": query_payload,
        "candidates": [entry["payload"] for entry in chosen],
        "candidate_total": len(scored),
        "candidate_limit": AI_CANDIDATE_LIMIT + (SEMANTIC_EXTRA_LIMIT if semantic_keys else 0),
        "truncated": len(scored) > len(chosen),
        "rank_mode": "rrf" if rank_mode == "rrf" else "v4",
        "feature_model_version": FEATURE_MODEL_VERSION,
        "feature_ticket": query_ticket,
        "feature_cache": {
            "text_reused": sum("cached_text_score" in e["payload"] for e in chosen),
            "available": bool(feature_store_available and query_feature),
            "writable": feature_store_available,
            "query_cached": _feature_usable(query_feature),
            "candidate_cached": sum(
                1 for entry in chosen
                if entry["key"] in feature_map
            ),
            "semantic_added": semantic_added,
        },
        "retrieval": {
            "rule_top": len(rule_top),
            "semantic_added": semantic_added,
            "union": len(chosen),
        },
    }
    result.update(event_data(kind,query,chosen))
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
        rank_mode=request.args.get("rank", "v4"),
    )
    if payload is None:
        return jsonify({
            "error": "Lost item was not found or is already resolved.",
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
        rank_mode=request.args.get("rank", "v4"),
    )
    if payload is None:
        return jsonify({
            "error": "Found item was not found or is already resolved.",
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
    payload = {
        "score": round(float(score), 2),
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


def notify_new_item(kind, item_id):
    """新发布后：候选所有者 top10 + 新物品所有者 top3，达到阈值才通知。"""
    item = get_item_by_id(get_table_name(kind), item_id)
    if not service.active(item):
        return
    candidate_kind = "found" if kind == "lost" else "lost"
    candidates = sb_select(get_table_name(candidate_kind), {"order": "id.desc"})
    candidates = [
        candidate for candidate in candidates
        if candidate.get("status") != _resolved_status(candidate_kind)
        and is_visible_item(candidate, False)
        and is_visible_item(candidate,True)==is_visible_item(item,True)
    ]
    if not candidates:
        return

    query_feature = _current_feature(item, _get_feature(kind, item_id, with_image=True))
    candidate_rows = _feature_rows(candidate_kind, with_image=True) or []
    feature_map = {}
    for row in candidate_rows:
        if _feature_usable(row):
            feature_map[_item_key(candidate_kind, row.get("item_id"))] = row

    scored = []
    for candidate in candidates:
        key = _item_key(candidate_kind, candidate.get("id"))
        lost_item, found_item = (
            (item, candidate) if kind == "lost" else (candidate, item)
        )
        score, reasons = _match_score(
            lost_item,
            found_item,
            query_feature,
            _current_feature(candidate, feature_map.get(key)),
        )
        scored.append({
            "score": score,
            "reasons": reasons,
            "candidate": candidate,
        })
    scored.sort(
        key=lambda entry: (
            -entry["score"],
            str(entry["candidate"].get("id")),
        )
    )

    for entry in scored[:NOTIFY_CANDIDATE_OWNERS]:
        if entry["score"] < NOTIFY_THRESHOLD:
            continue
        _insert_notification(
            candidate_kind,
            entry["candidate"],
            kind,
            item,
            entry["score"],
            entry["reasons"],
        )

    for entry in scored[:NOTIFY_NEW_OWNER]:
        if entry["score"] < NOTIFY_THRESHOLD:
            continue
        _insert_notification(
            kind,
            item,
            candidate_kind,
            entry["candidate"],
            entry["score"],
            entry["reasons"],
        )


def _notify_worker(kind, item_id):
    try:
        notify_new_item(kind, item_id)
    except Exception:  # noqa: BLE001 - 后台通知失败不能影响发布
        app.logger.exception("生成站内通知失败：%s #%s", kind, item_id)


def queue_new_item_notifications(kind, item_id):
    if os.environ.get("NOTIFY_SYNC") == "1":
        _notify_worker(kind, item_id)
        return
    Thread(
        target=_notify_worker,
        args=(kind, int(item_id)),
        daemon=True,
    ).start()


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
    rank_mode = request.args.get("rank", "v4").strip()
    if rank_mode not in {"v4", "rrf"}:
        rank_mode = "v4"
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

    lost_items = sb_select(
        "lost_items",
        {"order": "id.desc"},
    )

    found_items = sb_select(
        "found_items",
        {"order": "id.desc"},
    )

    lost_items = [
        item for item in lost_items
        if item.get("status") != "已找回"
    ]

    found_items = [
        item for item in found_items
        if item.get("status") != "已认领"
    ]

    selected_id = request.args.get(
        "found_id" if mode == "found" else "lost_id",
        type=int,
    )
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

    current, pager = paginate(eligible if opposite_items else [], 8)
    results = []
    for obj in current:
        candidates = []

        for opposite in opposite_items:
            lost_item, found_item = (
                (obj, opposite) if mode == "lost" else (opposite, obj)
            )
            score, reasons = calc_match_score(lost_item, found_item)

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

        if candidates or opposite_items:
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
                    rank=rank_mode,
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
