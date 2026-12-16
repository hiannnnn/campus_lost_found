
import os
import secrets
import hashlib
import tempfile
from datetime import datetime
from difflib import SequenceMatcher
from io import BytesIO
from time import time

import requests

from flask import (
    Flask,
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

from PIL import Image, ImageOps
from werkzeug.utils import secure_filename


# ============================================================
# 1. 本地环境配置
# ============================================================

def load_local_env():
    """读取项目根目录的 .env，不覆盖系统中已有的环境变量。"""
    env_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        ".env",
    )

    if not os.path.isfile(env_path):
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
        print("读取 .env 文件失败：", exc)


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

ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "123456")

ALLOWED_EXTENSIONS = {
    "png", "jpg", "jpeg", "gif", "webp"
}

app = Flask(__name__)

app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY",
    "campus-lost-found-secret-key",
)

last_submit_time = {}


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
    return secrets.token_hex(3).upper()


def get_table_name(kind):
    return "lost_items" if kind == "lost" else "found_items"


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def get_client_ip():
    forwarded_for = request.headers.get(
        "X-Forwarded-For",
        "",
    )

    if forwarded_for:
        return forwarded_for.split(",")[0].strip()

    return request.remote_addr or "unknown"


def is_duplicate_submit(ip, interval=5):
    current = time()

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
        print(
            "Supabase error:",
            response.status_code,
            response.text,
        )
        return None

    if not response.text:
        return None

    try:
        return response.json()
    except ValueError:
        return None


def sb_select(table, params=None):
    if not check_supabase_config():
        print("Supabase config missing.")
        return []

    url = f"{SUPABASE_URL}/rest/v1/{table}"

    query = {"select": "*"}

    if params:
        query.update(params)

    try:
        response = requests.get(
            url,
            headers=get_headers(),
            params=query,
            timeout=15,
        )
    except requests.RequestException as exc:
        print("Supabase select request failed:", exc)
        return []

    result = handle_response(response)

    return result if isinstance(result, list) else []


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

    filename = secure_filename(file_storage.filename)
    name_without_ext = filename.rsplit(".", 1)[0] or "image"

    unique_name = (
        f"{datetime.now().strftime('%Y%m%d%H%M%S%f')}_"
        f"{name_without_ext}.jpg"
    )

    storage_path = f"items/{unique_name}"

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
        print(
            "Storage upload error:",
            response.status_code,
            response.text,
        )
        return ""

    return (
        f"{SUPABASE_URL}/storage/v1/object/public/"
        f"{SUPABASE_BUCKET}/{storage_path}"
    )


# ============================================================
# 6. 原有匹配算法
# ============================================================

def similarity(a, b):
    a = (a or "").strip().lower()
    b = (b or "").strip().lower()

    if not a or not b:
        return 0.0

    return SequenceMatcher(None, a, b).ratio()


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
        lost.get("location"),
        found.get("location"),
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

    lost_location = str(lost.get("location") or "").strip()
    found_location = str(found.get("location") or "").strip()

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


@app.route("/api/ai-match/<lost_id>")
def ai_match_candidates(lost_id):
    """返回候选招领数据，由浏览器端执行模型推理。"""
    if not check_supabase_config():
        return jsonify({
            "error": "Supabase configuration is missing.",
        }), 503

    lost = get_item_by_id("lost_items", lost_id)

    if not lost or lost.get("status") == "已找回":
        return jsonify({
            "error": "Lost item was not found or is already resolved.",
        }), 404

    found_items = sb_select(
        "found_items",
        {"order": "id.desc"},
    )

    found_items = [
        item for item in found_items
        if item.get("status") != "已认领" and visible_record(item)
    ]

    scored = []

    for found in found_items:
        rule_score, rule_reasons = calc_match_score(
            lost,
            found,
        )

        attribute_score, attribute_reasons = ai_attribute_score(
            lost,
            found,
        )

        penalty, penalty_reasons = ai_conflict_penalties(
            lost,
            found,
        )

        payload = ai_item_payload(found, "found")

        payload.update({
            "rule_score": rule_score,
            "rule_reasons": rule_reasons,
            "attribute_score": attribute_score,
            "attribute_reasons": attribute_reasons,
            "conflict_penalty": penalty,
            "penalty_reasons": penalty_reasons,
        })

        scored.append(payload)

    scored.sort(
        key=lambda item: (
            -item["rule_score"],
            str(item["id"]),
        )
    )

    total = len(scored)

    return jsonify({
        "lost": ai_item_payload(lost, "lost"),
        "candidates": scored[:AI_CANDIDATE_LIMIT],
        "candidate_total": total,
        "candidate_limit": AI_CANDIDATE_LIMIT,
        "truncated": total > AI_CANDIDATE_LIMIT,
    })


# ============================================================
# 9. 首页、失物招领发布与查询
# ============================================================

@app.route("/ai-match-test")
def ai_match_test():
    return render_template("ai-match-test.html")


@app.route("/ai-test")
def ai_test():
    return render_template("ai-test.html")


def visible_record(item):
    return request.args.get("real") != "1" or not (
        str(item.get("location") or "").startswith("模拟·")
        or "/items/pods-cn-" in str(item.get("image_url") or "")
    )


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
            flash(
                f"该信息已发布。信息ID：{existing_item.get('id')}，"
                f"管理码：{existing_item.get('manage_code')}。请截图保存。",
                "success",
            )

            return redirect(
                url_for(
                    "detail",
                    kind=kind,
                    item_id=existing_item.get("id"),
                    show_code=1,
                )
            )

        if is_duplicate_submit(ip):
            flash("请勿重复提交，请稍后再试。", "warning")
            return render_template("publish.html", kind=kind)

        image_url = upload_image_to_supabase(image_file)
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

        session["last_publish"] = {
            "kind": kind,
            "item_id": item_id,
            "manage_code": manage_code,
            "time": time(),
        }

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

    all_categories = [
        "证件卡类",
        "电子产品",
        "书本文具",
        "日用品",
        "衣物配饰",
        "钥匙门禁",
        "其他",
    ]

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
    show_code = request.args.get("show_code") == "1"

    return render_template(
        "detail.html",
        kind=kind,
        item=item,
        show_code=show_code,
        comments=comments,
    )


@app.route("/comment/<kind>/<int:item_id>", methods=["POST"])
def add_comment(kind, item_id):
    if kind not in {"lost", "found"}:
        return redirect(url_for("index"))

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

    selected_id = request.args.get("lost_id", type=int)
    found_items = list(filter(visible_record, found_items))
    eligible = []
    for lost in lost_items:
        if not visible_record(lost) or (selected_id and lost.get("id") != selected_id):
            continue
        if keyword:
            text = (
                f"{lost.get('item_name') or ''} "
                f"{lost.get('description') or ''} "
                f"{lost.get('location') or ''}"
            )

            if keyword.lower() not in text.lower():
                continue

        if category and lost.get("category") != category:
            continue

        eligible.append(lost)

    current, pager = paginate(eligible if found_items else [], 8)
    results = []
    for lost in current:
        candidates = []

        for found in found_items:
            score, reasons = calc_match_score(lost, found)

            if score >= min_score:
                candidates.append({
                    "found": found,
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

        if candidates or found_items:
            results.append({
                "lost": lost,
                "candidates": candidates[:3],
                "ai_match_url": url_for(
                    "ai_match_candidates",
                    lost_id=lost.get("id"),
                    real=1 if request.args.get("real") == "1" else None,
                ),
            })

    all_categories = [
        "证件卡类",
        "电子产品",
        "书本文具",
        "日用品",
        "衣物配饰",
        "钥匙门禁",
        "其他",
    ]

    return render_template(
        "match.html", pager=pager, selected_id=selected_id,
        results=results,
        keyword=keyword,
        category=category,
        min_score=min_score,
        all_categories=all_categories,
    )


# ============================================================
# 11. 管理码查询
# ============================================================

@app.route("/manage", methods=["GET", "POST"])
def manage_lookup():
    item = None
    kind = None

    if request.method == "POST":
        kind = request.form.get("kind", "").strip()
        item_id = request.form.get("item_id", "").strip()

        manage_code = request.form.get(
            "manage_code",
            "",
        ).strip().upper()

        if (
            kind not in {"lost", "found"}
            or not item_id
            or not manage_code
        ):
            flash(
                "请完整填写信息类型、信息ID和管理码。",
                "error",
            )
            return render_template(
                "manage_lookup.html",
                item=None,
                kind=None,
            )

        table = get_table_name(kind)
        item = get_item_by_id(table, item_id)

        if not item or item.get("manage_code") != manage_code:
            flash(
                "未找到对应信息，或管理码错误。",
                "error",
            )
            return render_template(
                "manage_lookup.html",
                item=None,
                kind=None,
            )

        return render_template(
            "manage_lookup.html",
            item=item,
            kind=kind,
        )

    return render_template(
        "manage_lookup.html",
        item=None,
        kind=None,
    )


@app.route(
    "/manage/action/<kind>/<int:item_id>",
    methods=["POST"],
)
def manage_action(kind, item_id):
    if kind not in {"lost", "found"}:
        return redirect(url_for("manage_lookup"))

    action = request.form.get("action", "").strip()

    manage_code = request.form.get(
        "manage_code",
        "",
    ).strip().upper()

    new_status = request.form.get("status", "").strip()

    table = get_table_name(kind)
    item = get_item_by_id(table, item_id)

    if not item or item.get("manage_code") != manage_code:
        flash("操作失败，管理码错误。", "error")
        return redirect(url_for("manage_lookup"))

    if action == "delete":
        sb_delete(table, item_id)
        flash("删除成功。", "success")
        return redirect(url_for("manage_lookup"))

    if action == "status":
        sb_update(
            table,
            item_id,
            {"status": new_status},
        )
        flash("状态修改成功。", "success")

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
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if (
            username == ADMIN_USERNAME
            and password == ADMIN_PASSWORD
        ):
            session["is_admin"] = True
            flash("管理员登录成功。", "success")
            return redirect(url_for("admin"))

        flash("账号或密码错误。", "error")

    return render_template("admin_login.html")


@app.route("/admin/logout")
def admin_logout():
    session.pop("is_admin", None)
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
    table = get_table_name(kind)

    sb_update(
        table,
        item_id,
        {"status": new_status},
    )

    flash("状态更新成功。", "success")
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
    sb_delete(table, item_id)

    flash("记录已删除。", "success")
    return redirect(url_for("admin", tab=kind))


@app.route(
    "/admin/comment/delete/<int:comment_id>",
    methods=["POST"],
)
def delete_comment(comment_id):
    if not require_admin():
        return redirect(url_for("admin_login"))

    sb_delete("comments", comment_id)

    flash("留言已删除。", "success")
    return redirect(url_for("admin", tab="comments"))


# ============================================================
# 13. 启动 Flask
# ============================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
