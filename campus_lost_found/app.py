import os
import secrets
from datetime import datetime
from difflib import SequenceMatcher
from io import BytesIO
from time import time

import requests
from flask import Flask, render_template, request, redirect, url_for, flash, session
from PIL import Image, ImageOps
from werkzeug.utils import secure_filename


SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")
SUPABASE_BUCKET = os.environ.get("SUPABASE_BUCKET", "uploads")

ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "123456")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp"}

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "campus-lost-found-secret-key")

last_submit_time = {}


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def require_admin():
    return session.get("is_admin") is True


def generate_manage_code():
    return secrets.token_hex(3).upper()


def get_table_name(kind):
    return "lost_items" if kind == "lost" else "found_items"


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_client_ip():
    forwarded_for = request.headers.get("X-Forwarded-For", "")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    return request.remote_addr or "unknown"


def is_duplicate_submit(ip, interval=5):
    current = time()

    if ip in last_submit_time and current - last_submit_time[ip] < interval:
        return True

    last_submit_time[ip] = current
    return False


def check_supabase_config():
    return bool(SUPABASE_URL and SUPABASE_KEY)


def get_headers(content_type="application/json"):
    return {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": content_type
    }


def handle_response(response):
    if response.status_code >= 400:
        print("Supabase error:", response.status_code, response.text)
        return None

    if not response.text:
        return None

    try:
        return response.json()
    except Exception:
        return None


def sb_select(table, params=None):
    if not check_supabase_config():
        print("Supabase config missing.")
        return []

    url = f"{SUPABASE_URL}/rest/v1/{table}"
    query = {"select": "*"}

    if params:
        query.update(params)

    response = requests.get(
        url,
        headers=get_headers(),
        params=query,
        timeout=15
    )

    result = handle_response(response)
    return result if isinstance(result, list) else []


def sb_insert(table, data):
    if not check_supabase_config():
        print("Supabase config missing.")
        return None

    url = f"{SUPABASE_URL}/rest/v1/{table}"
    headers = get_headers()
    headers["Prefer"] = "return=representation"

    response = requests.post(
        url,
        headers=headers,
        json=data,
        timeout=15
    )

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

    response = requests.patch(
        url,
        headers=get_headers(),
        params=params,
        json=data,
        timeout=15
    )

    if response.status_code >= 400:
        print("Supabase update error:", response.status_code, response.text)
        return False

    return True


def sb_delete(table, item_id):
    if not check_supabase_config():
        print("Supabase config missing.")
        return False

    url = f"{SUPABASE_URL}/rest/v1/{table}"
    params = {"id": f"eq.{item_id}"}

    response = requests.delete(
        url,
        headers=get_headers(),
        params=params,
        timeout=15
    )

    if response.status_code >= 400:
        print("Supabase delete error:", response.status_code, response.text)
        return False

    return True


def get_item_by_id(table, item_id):
    rows = sb_select(table, {
        "id": f"eq.{item_id}",
        "limit": "1"
    })

    return rows[0] if rows else None


def get_comments(kind, item_id):
    return sb_select("comments", {
        "item_kind": f"eq.{kind}",
        "item_id": f"eq.{item_id}",
        "order": "id.desc"
    })


def find_existing_record(table, item_name, category, event_date, location, contact):
    rows = sb_select(table, {
        "item_name": f"eq.{item_name}",
        "category": f"eq.{category}",
        "event_date": f"eq.{event_date}",
        "location": f"eq.{location}",
        "contact": f"eq.{contact}",
        "limit": "1"
    })

    return rows[0] if rows else None


def compress_image(file_storage, max_size=(900, 900), quality=78):
    image = Image.open(file_storage)
    image = ImageOps.exif_transpose(image)

    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")

    image.thumbnail(max_size)

    output = BytesIO()
    image.save(output, format="JPEG", quality=quality, optimize=True)
    output.seek(0)

    return output


def upload_image_to_supabase(file_storage):
    if not file_storage or file_storage.filename == "":
        return ""

    if not allowed_file(file_storage.filename):
        return ""

    filename = secure_filename(file_storage.filename)
    name_without_ext = filename.rsplit(".", 1)[0] or "image"
    unique_name = f"{datetime.now().strftime('%Y%m%d%H%M%S%f')}_{name_without_ext}.jpg"
    storage_path = f"items/{unique_name}"

    try:
        compressed_file = compress_image(file_storage)
    except Exception as e:
        print("Image compress error:", e)
        return ""

    upload_url = f"{SUPABASE_URL}/storage/v1/object/{SUPABASE_BUCKET}/{storage_path}"

    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "image/jpeg",
        "x-upsert": "false"
    }

    response = requests.post(
        upload_url,
        headers=headers,
        data=compressed_file.read(),
        timeout=30
    )

    if response.status_code >= 400:
        print("Storage upload error:", response.status_code, response.text)
        return ""

    return f"{SUPABASE_URL}/storage/v1/object/public/{SUPABASE_BUCKET}/{storage_path}"


def similarity(a, b):
    a = (a or "").strip().lower()
    b = (b or "").strip().lower()

    if not a or not b:
        return 0.0

    return SequenceMatcher(None, a, b).ratio()


def calc_match_score(lost, found):
    score = 0
    reasons = []

    if lost.get("category") == found.get("category"):
        score += 35
        reasons.append("类别一致")

    if similarity(lost.get("item_name"), found.get("item_name")) >= 0.45:
        score += 25
        reasons.append("物品名称相似")

    if lost.get("color") and similarity(lost.get("color"), found.get("color")) >= 0.8:
        score += 10
        reasons.append("颜色接近")

    if similarity(lost.get("location"), found.get("location")) >= 0.2:
        score += 15
        reasons.append("地点相近")

    if similarity(lost.get("description"), found.get("description")) >= 0.2:
        score += 15
        reasons.append("描述相似")

    return score, reasons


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


@app.route("/")
def index():
    lost_items = sb_select("lost_items", {"order": "id.desc"})
    found_items = sb_select("found_items", {"order": "id.desc"})

    return render_template(
        "index.html",
        lost_total=len(lost_items),
        found_total=len(found_items),
        unresolved_lost=len([item for item in lost_items if item.get("status") == "未找回"]),
        unclaimed_found=len([item for item in found_items if item.get("status") == "待认领"]),
        recent_lost=lost_items[:5],
        recent_found=found_items[:5]
    )


@app.route("/publish/<kind>", methods=["GET", "POST"])
def publish(kind):
    if kind not in {"lost", "found"}:
        return redirect(url_for("index"))

    if request.method == "POST":
        ip = get_client_ip()

        item_name = request.form.get("item_name", "").strip()
        category = request.form.get("category", "").strip()
        color = request.form.get("color", "").strip()
        event_date = request.form.get("event_date", "").strip()
        location = request.form.get("location", "").strip()
        description = request.form.get("description", "").strip()
        contact = request.form.get("contact", "").strip()
        image_file = request.files.get("image")

        if not item_name or not category or not event_date or not location or not contact:
            flash("请至少填写：物品名称、类别、日期、地点、联系方式。", "error")
            return render_template("publish.html", kind=kind)

        table = get_table_name(kind)

        existing_item = find_existing_record(table, item_name, category, event_date, location, contact)
        if existing_item:
            flash(
                f"该信息已发布。信息ID：{existing_item.get('id')}，管理码：{existing_item.get('manage_code')}。请截图保存。",
                "success"
            )
            return redirect(url_for("detail", kind=kind, item_id=existing_item.get("id"), show_code=1))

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
            "manage_code": manage_code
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
            "time": time()
        }

        flash(f"发布成功！信息ID：{item_id}，管理码：{manage_code}。请立即截图保存。", "success")
        return redirect(url_for("detail", kind=kind, item_id=item_id, show_code=1))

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
    items = sb_select(table, {"order": "id.desc"})

    if keyword:
        keyword_lower = keyword.lower()
        items = [
            item for item in items
            if keyword_lower in (item.get("item_name") or "").lower()
            or keyword_lower in (item.get("description") or "").lower()
        ]

    if category:
        items = [item for item in items if item.get("category") == category]

    if location:
        location_lower = location.lower()
        items = [
            item for item in items
            if location_lower in (item.get("location") or "").lower()
        ]

    if status:
        items = [item for item in items if item.get("status") == status]

    all_categories = [
        "证件卡类", "电子产品", "书本文具", "日用品",
        "衣物配饰", "钥匙门禁", "其他"
    ]

    return render_template(
        "list.html",
        kind=kind,
        items=items,
        keyword=keyword,
        category=category,
        location=location,
        status=status,
        all_categories=all_categories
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
        comments=comments
    )


@app.route("/comment/<kind>/<int:item_id>", methods=["POST"])
def add_comment(kind, item_id):
    if kind not in {"lost", "found"}:
        return redirect(url_for("index"))

    nickname = request.form.get("nickname", "").strip()
    contact = request.form.get("contact", "").strip()
    message = request.form.get("message", "").strip()

    if not nickname or not message:
        flash("留言失败：昵称和留言内容不能为空。", "error")
        return redirect(url_for("detail", kind=kind, item_id=item_id))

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
        "created_at": now_str()
    }

    created_comment = sb_insert("comments", data)

    if not created_comment:
        flash("留言失败，请稍后重试。", "error")
        return redirect(url_for("detail", kind=kind, item_id=item_id))

    flash("留言成功，感谢你提供线索。", "success")
    return redirect(url_for("detail", kind=kind, item_id=item_id))


@app.route("/match")
def match_page():
    keyword = request.args.get("keyword", "").strip()
    category = request.args.get("category", "").strip()
    min_score_raw = request.args.get("min_score", "").strip()

    try:
        min_score = int(min_score_raw) if min_score_raw else 35
    except ValueError:
        min_score = 35

    lost_items = sb_select("lost_items", {"order": "id.desc"})
    found_items = sb_select("found_items", {"order": "id.desc"})

    lost_items = [item for item in lost_items if item.get("status") != "已找回"]
    found_items = [item for item in found_items if item.get("status") != "已认领"]

    results = []

    for lost in lost_items:
        if keyword:
            text = f"{lost.get('item_name') or ''} {lost.get('description') or ''} {lost.get('location') or ''}"
            if keyword.lower() not in text.lower():
                continue

        if category and lost.get("category") != category:
            continue

        candidates = []

        for found in found_items:
            score, reasons = calc_match_score(lost, found)

            if score >= min_score:
                candidates.append({
                    "found": found,
                    "score": score,
                    "reasons": "、".join(reasons) if reasons else "基础匹配"
                })

        candidates.sort(key=lambda x: x["score"], reverse=True)

        if candidates:
            results.append({
                "lost": lost,
                "candidates": candidates[:3]
            })

    all_categories = [
        "证件卡类", "电子产品", "书本文具", "日用品",
        "衣物配饰", "钥匙门禁", "其他"
    ]

    return render_template(
        "match.html",
        results=results,
        keyword=keyword,
        category=category,
        min_score=min_score,
        all_categories=all_categories
    )


@app.route("/manage", methods=["GET", "POST"])
def manage_lookup():
    item = None
    kind = None

    if request.method == "POST":
        kind = request.form.get("kind", "").strip()
        item_id = request.form.get("item_id", "").strip()
        manage_code = request.form.get("manage_code", "").strip().upper()

        if kind not in {"lost", "found"} or not item_id or not manage_code:
            flash("请完整填写信息类型、信息ID和管理码。", "error")
            return render_template("manage_lookup.html", item=None, kind=None)

        table = get_table_name(kind)
        item = get_item_by_id(table, item_id)

        if not item or item.get("manage_code") != manage_code:
            flash("未找到对应信息，或管理码错误。", "error")
            return render_template("manage_lookup.html", item=None, kind=None)

        return render_template("manage_lookup.html", item=item, kind=kind)

    return render_template("manage_lookup.html", item=None, kind=None)


@app.route("/manage/action/<kind>/<int:item_id>", methods=["POST"])
def manage_action(kind, item_id):
    if kind not in {"lost", "found"}:
        return redirect(url_for("manage_lookup"))

    action = request.form.get("action", "").strip()
    manage_code = request.form.get("manage_code", "").strip().upper()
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
        sb_update(table, item_id, {"status": new_status})
        flash("状态修改成功。", "success")
        return redirect(url_for("detail", kind=kind, item_id=item_id))

    flash("未知操作。", "error")
    return redirect(url_for("manage_lookup"))


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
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

    lost_items = sb_select("lost_items", {"order": "id.desc"})
    found_items = sb_select("found_items", {"order": "id.desc"})
    comments = sb_select("comments", {"order": "id.desc"})

    lost_items = filter_admin_items(lost_items, keyword if tab == "lost" else "")
    found_items = filter_admin_items(found_items, keyword if tab == "found" else "")
    comments = filter_admin_comments(comments, keyword if tab == "comments" else "")

    return render_template(
        "admin.html",
        active_tab=tab,
        keyword=keyword,
        lost_items=lost_items,
        found_items=found_items,
        comments=comments
    )


@app.route("/status/<kind>/<int:item_id>", methods=["POST"])
def update_status(kind, item_id):
    if not require_admin():
        return redirect(url_for("admin_login"))

    if kind not in {"lost", "found"}:
        return redirect(url_for("admin"))

    new_status = request.form.get("status", "").strip()
    table = get_table_name(kind)

    sb_update(table, item_id, {"status": new_status})

    flash("状态更新成功。", "success")
    return redirect(url_for("admin", tab=kind))


@app.route("/delete/<kind>/<int:item_id>", methods=["POST"])
def delete_item(kind, item_id):
    if not require_admin():
        return redirect(url_for("admin_login"))

    if kind not in {"lost", "found"}:
        return redirect(url_for("admin"))

    table = get_table_name(kind)
    sb_delete(table, item_id)

    flash("记录已删除。", "success")
    return redirect(url_for("admin", tab=kind))


@app.route("/admin/comment/delete/<int:comment_id>", methods=["POST"])
def delete_comment(comment_id):
    if not require_admin():
        return redirect(url_for("admin_login"))

    sb_delete("comments", comment_id)

    flash("留言已删除。", "success")
    return redirect(url_for("admin", tab="comments"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
