import os
import sqlite3
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

from flask import Flask, g, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "lost_found.db"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp"}

app = Flask(__name__)
app.config["SECRET_KEY"] = "campus-lost-found-secret-key"
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)


# =========================
# 数据库工具
# =========================
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def add_column_if_missing(table_name, column_name, column_def):
    db = get_db()
    columns = db.execute(f"PRAGMA table_info({table_name})").fetchall()
    column_names = [col["name"] for col in columns]
    if column_name not in column_names:
        db.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_def}")
        db.commit()


def init_db():
    db = get_db()

    db.execute("""
        CREATE TABLE IF NOT EXISTS lost_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_name TEXT NOT NULL,
            category TEXT NOT NULL,
            color TEXT,
            event_date TEXT,
            location TEXT,
            description TEXT,
            contact TEXT,
            status TEXT DEFAULT '未找回',
            created_at TEXT NOT NULL
        )
    """)

    db.execute("""
        CREATE TABLE IF NOT EXISTS found_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_name TEXT NOT NULL,
            category TEXT NOT NULL,
            color TEXT,
            event_date TEXT,
            location TEXT,
            description TEXT,
            contact TEXT,
            status TEXT DEFAULT '待认领',
            created_at TEXT NOT NULL
        )
    """)

    db.commit()

    # 补充图片字段
    add_column_if_missing("lost_items", "image_filename", "TEXT")
    add_column_if_missing("found_items", "image_filename", "TEXT")

    seed_demo_data()


def seed_demo_data():
    db = get_db()

    lost_count = db.execute("SELECT COUNT(*) AS c FROM lost_items").fetchone()["c"]
    found_count = db.execute("SELECT COUNT(*) AS c FROM found_items").fetchone()["c"]

    if lost_count == 0:
        demo_lost = [
            ("校园卡", "证件卡类", "蓝色", "2026-04-22", "图书馆三楼", "蓝色挂绳，透明卡套", "张同学 18800000001", "未找回", now_str(), None),
            ("保温杯", "日用品", "银色", "2026-04-21", "教学楼B座大厅", "银色杯身，黑色杯套", "陈同学 18800000005", "未找回", now_str(), None),
            ("高数教材", "书本文具", "蓝白色", "2026-04-17", "博文楼A座201", "封面有姓名缩写", "赵同学 18800000004", "未找回", now_str(), None),
            ("AirPods耳机盒", "电子产品", "白色", "2026-04-18", "操场看台", "白色耳机盒，外壳有贴纸", "王同学 18800000003", "未找回", now_str(), None),
            ("黑色雨伞", "日用品", "黑色", "2026-04-19", "第一食堂门口", "长柄黑伞，伞柄有磨损", "李同学 18800000002", "未找回", now_str(), None),
        ]
        db.executemany("""
            INSERT INTO lost_items (
                item_name, category, color, event_date, location, description, contact, status, created_at, image_filename
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, demo_lost)

    if found_count == 0:
        demo_found = [
            ("保温杯", "日用品", "银色", "2026-04-21", "教学楼B座服务台", "银色杯身，黑色杯盖", "服务台 18810000004", "待认领", now_str(), None),
            ("白色耳机盒", "电子产品", "白色", "2026-04-18", "操场主席台附近", "疑似无线耳机盒", "失物站 18810000003", "待认领", now_str(), None),
            ("黑色雨伞", "日用品", "黑色", "2026-04-19", "食堂门口保安处", "长柄黑伞", "保卫处 18810000002", "待认领", now_str(), None),
            ("校园卡", "证件卡类", "蓝色", "2026-04-20", "图书馆三楼自习区", "挂有蓝色挂绳", "管理员 18810000001", "待认领", now_str(), None),
        ]
        db.executemany("""
            INSERT INTO found_items (
                item_name, category, color, event_date, location, description, contact, status, created_at, image_filename
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, demo_found)

    db.commit()


# =========================
# 匹配逻辑
# =========================
def similarity(a, b):
    a = (a or "").strip().lower()
    b = (b or "").strip().lower()
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def calc_match_score(lost, found):
    score = 0
    reasons = []

    if lost["category"] == found["category"]:
        score += 35
        reasons.append("类别一致")

    if similarity(lost["item_name"], found["item_name"]) >= 0.45:
        score += 25
        reasons.append("物品名称相似")

    if lost["color"] and similarity(lost["color"], found["color"]) >= 0.8:
        score += 10
        reasons.append("颜色接近")

    if similarity(lost["location"], found["location"]) >= 0.2:
        score += 15
        reasons.append("地点相近")

    if similarity(lost["description"], found["description"]) >= 0.2:
        score += 15
        reasons.append("描述相似")

    return score, reasons


def save_uploaded_file(file_storage):
    if not file_storage or file_storage.filename == "":
        return None

    if not allowed_file(file_storage.filename):
        return None

    filename = secure_filename(file_storage.filename)
    unique_name = f"{datetime.now().strftime('%Y%m%d%H%M%S%f')}_{filename}"
    save_path = UPLOAD_FOLDER / unique_name
    file_storage.save(save_path)
    return unique_name


# =========================
# 路由
# =========================
@app.route("/")
def index():
    db = get_db()
    lost_total = db.execute("SELECT COUNT(*) AS c FROM lost_items").fetchone()["c"]
    found_total = db.execute("SELECT COUNT(*) AS c FROM found_items").fetchone()["c"]
    unresolved_lost = db.execute("SELECT COUNT(*) AS c FROM lost_items WHERE status='未找回'").fetchone()["c"]
    unclaimed_found = db.execute("SELECT COUNT(*) AS c FROM found_items WHERE status='待认领'").fetchone()["c"]

    recent_lost = db.execute("SELECT * FROM lost_items ORDER BY id DESC LIMIT 5").fetchall()
    recent_found = db.execute("SELECT * FROM found_items ORDER BY id DESC LIMIT 5").fetchall()

    return render_template(
        "index.html",
        lost_total=lost_total,
        found_total=found_total,
        unresolved_lost=unresolved_lost,
        unclaimed_found=unclaimed_found,
        recent_lost=recent_lost,
        recent_found=recent_found,
    )


@app.route("/publish/<kind>", methods=["GET", "POST"])
def publish(kind):
    if kind not in {"lost", "found"}:
        return redirect(url_for("index"))

    if request.method == "POST":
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

        image_filename = save_uploaded_file(image_file)

        db = get_db()

        if kind == "lost":
            db.execute("""
                INSERT INTO lost_items (
                    item_name, category, color, event_date, location, description, contact, status, created_at, image_filename
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (item_name, category, color, event_date, location, description, contact, "未找回", now_str(), image_filename))
        else:
            db.execute("""
                INSERT INTO found_items (
                    item_name, category, color, event_date, location, description, contact, status, created_at, image_filename
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (item_name, category, color, event_date, location, description, contact, "待认领", now_str(), image_filename))

        db.commit()
        flash("信息发布成功。", "success")
        return redirect(url_for("list_items", kind=kind))

    return render_template("publish.html", kind=kind)


@app.route("/list/<kind>")
def list_items(kind):
    if kind not in {"lost", "found"}:
        return redirect(url_for("index"))

    keyword = request.args.get("keyword", "").strip()
    category = request.args.get("category", "").strip()
    location = request.args.get("location", "").strip()

    table = "lost_items" if kind == "lost" else "found_items"
    sql = f"SELECT * FROM {table} WHERE 1=1"
    params = []

    if keyword:
        sql += " AND (item_name LIKE ? OR description LIKE ?)"
        params.extend([f"%{keyword}%", f"%{keyword}%"])

    if category:
        sql += " AND category LIKE ?"
        params.append(f"%{category}%")

    if location:
        sql += " AND location LIKE ?"
        params.append(f"%{location}%")

    sql += " ORDER BY id DESC"

    db = get_db()
    items = db.execute(sql, params).fetchall()

    return render_template(
        "list.html",
        kind=kind,
        items=items,
        keyword=keyword,
        category=category,
        location=location
    )


@app.route("/detail/<kind>/<int:item_id>")
def detail(kind, item_id):
    if kind not in {"lost", "found"}:
        return redirect(url_for("index"))

    table = "lost_items" if kind == "lost" else "found_items"
    db = get_db()
    item = db.execute(f"SELECT * FROM {table} WHERE id = ?", (item_id,)).fetchone()

    if not item:
        flash("未找到对应记录。", "error")
        return redirect(url_for("index"))

    return render_template("detail.html", kind=kind, item=item)


@app.route("/match")
def match_page():
    db = get_db()
    lost_items = db.execute("SELECT * FROM lost_items WHERE status!='已找回' ORDER BY id DESC").fetchall()
    found_items = db.execute("SELECT * FROM found_items WHERE status!='已认领' ORDER BY id DESC").fetchall()

    results = []
    for lost in lost_items:
        candidates = []
        for found in found_items:
            score, reasons = calc_match_score(lost, found)
            if score >= 35:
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

    return render_template("match.html", results=results)


@app.route("/admin")
def admin():
    db = get_db()
    lost_items = db.execute("SELECT * FROM lost_items ORDER BY id DESC").fetchall()
    found_items = db.execute("SELECT * FROM found_items ORDER BY id DESC").fetchall()
    return render_template("admin.html", lost_items=lost_items, found_items=found_items)


@app.route("/status/<kind>/<int:item_id>", methods=["POST"])
def update_status(kind, item_id):
    if kind not in {"lost", "found"}:
        return redirect(url_for("admin"))

    new_status = request.form.get("status", "").strip()
    table = "lost_items" if kind == "lost" else "found_items"

    db = get_db()
    db.execute(f"UPDATE {table} SET status=? WHERE id=?", (new_status, item_id))
    db.commit()

    flash("状态更新成功。", "success")
    return redirect(url_for("admin"))


@app.route("/delete/<kind>/<int:item_id>", methods=["POST"])
def delete_item(kind, item_id):
    if kind not in {"lost", "found"}:
        return redirect(url_for("admin"))

    table = "lost_items" if kind == "lost" else "found_items"
    db = get_db()
    db.execute(f"DELETE FROM {table} WHERE id=?", (item_id,))
    db.commit()

    flash("记录已删除。", "success")
    return redirect(url_for("admin"))


with app.app_context():
    init_db()


if __name__ == "__main__":
    app.run(debug=True)