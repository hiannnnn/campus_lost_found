import sqlite3
import secrets
from datetime import datetime
from pathlib import Path

from openpyxl import load_workbook

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "lost_found.db"
EXCEL_PATH = BASE_DIR / "items.xlsx"


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def generate_manage_code():
    return secrets.token_hex(3).upper()


def clean(value):
    if value is None:
        return ""
    return str(value).strip()


def normalize_date(value):
    value = clean(value)
    if not value:
        return ""

    if value.replace(".", "", 1).isdigit() and "." in value:
        parts = value.split(".")
        if len(parts) == 2:
            month = parts[0].zfill(2)
            day = parts[1].zfill(2)
            return f"2026-{month}-{day}"

    return value


def ensure_table_columns(db):
    for table in ["lost_items", "found_items"]:
        columns = db.execute(f"PRAGMA table_info({table})").fetchall()
        names = [col[1] for col in columns]

        if "image_filename" not in names:
            db.execute(f"ALTER TABLE {table} ADD COLUMN image_filename TEXT")

        if "manage_code" not in names:
            db.execute(f"ALTER TABLE {table} ADD COLUMN manage_code TEXT")

    db.commit()


def import_excel():
    if not EXCEL_PATH.exists():
        print("没有找到 items.xlsx，请把你的 Excel 文件改名为 items.xlsx，并放到 app.py 同级目录。")
        return

    db = sqlite3.connect(DB_PATH)
    ensure_table_columns(db)

    # 清空原有数据，避免重复导入
    db.execute("DELETE FROM lost_items")
    db.execute("DELETE FROM found_items")
    db.execute("DELETE FROM comments")
    db.execute("DELETE FROM sqlite_sequence WHERE name IN ('lost_items', 'found_items', 'comments')")
    db.commit()

    wb = load_workbook(EXCEL_PATH)
    ws = wb.active

    headers = []
    for cell in ws[1]:
        headers.append(clean(cell.value))

    count_lost = 0
    count_found = 0

    for row in ws.iter_rows(min_row=2, values_only=True):
        data = dict(zip(headers, row))

        item_name = clean(data.get("item_name"))
        category = clean(data.get("category"))
        color = clean(data.get("color"))
        event_date = normalize_date(data.get("event_date"))
        location = clean(data.get("location"))
        description = clean(data.get("description"))
        contact = clean(data.get("contact"))
        status = clean(data.get("status"))
        image_filename = clean(data.get("image_filename")) or None
        manage_code = clean(data.get("manage_code")) or generate_manage_code()

        if not item_name or not category:
            continue

        if status in ["待认领", "已认领"]:
            table = "found_items"
            if not status:
                status = "待认领"
            count_found += 1
        else:
            table = "lost_items"
            if not status:
                status = "未找回"
            count_lost += 1

        db.execute(f"""
            INSERT INTO {table} (
                item_name, category, color, event_date, location,
                description, contact, status, created_at,
                image_filename, manage_code
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            item_name,
            category,
            color,
            event_date,
            location,
            description,
            contact,
            status,
            now_str(),
            image_filename,
            manage_code
        ))

    db.commit()
    db.close()

    print(f"导入完成：失物 {count_lost} 条，招领 {count_found} 条。")


if __name__ == "__main__":
    import_excel()
