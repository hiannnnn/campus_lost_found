import os
import secrets
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import requests
from openpyxl import load_workbook


BASE_DIR = Path(__file__).resolve().parent
EXCEL_PATH = BASE_DIR / "items.xlsx"

SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")
SUPABASE_BUCKET = os.environ.get("SUPABASE_BUCKET", "uploads")


HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
}


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def clean(value):
    if value is None:
        return ""
    return str(value).strip()


def generate_manage_code():
    return secrets.token_hex(3).upper()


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


def get_image_url(image_filename):
    image_filename = clean(image_filename)

    if not image_filename:
        return ""

    safe_name = quote(image_filename)
    return f"{SUPABASE_URL}/storage/v1/object/public/{SUPABASE_BUCKET}/{safe_name}"


def check_config():
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise RuntimeError("缺少 SUPABASE_URL 或 SUPABASE_KEY，请先在环境变量中配置。")

    if not EXCEL_PATH.exists():
        raise FileNotFoundError("没有找到 items.xlsx，请把 Excel 放到 import_to_supabase.py 同级目录。")


def sb_select(table, params=None):
    url = f"{SUPABASE_URL}/rest/v1/{table}"
    query = {"select": "*"}

    if params:
        query.update(params)

    response = requests.get(url, headers=HEADERS, params=query, timeout=15)

    if response.status_code >= 400:
        print("查询失败：", response.status_code, response.text)
        return []

    return response.json()


def sb_insert(table, data):
    url = f"{SUPABASE_URL}/rest/v1/{table}"
    headers = dict(HEADERS)
    headers["Prefer"] = "return=representation"

    response = requests.post(url, headers=headers, json=data, timeout=15)

    if response.status_code >= 400:
        print("插入失败：", response.status_code, response.text)
        return None

    result = response.json()
    return result[0] if result else None


def sb_update(table, item_id, data):
    url = f"{SUPABASE_URL}/rest/v1/{table}"

    response = requests.patch(
        url,
        headers=HEADERS,
        params={"id": f"eq.{item_id}"},
        json=data,
        timeout=15,
    )

    if response.status_code >= 400:
        print("更新失败：", response.status_code, response.text)
        return False

    return True


def find_existing(table, item_name, category, event_date, location, contact):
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


def get_table_and_status(status):
    status = clean(status)

    if status in ["待认领", "已认领", "招领", "found"]:
        table = "found_items"
        final_status = status if status in ["待认领", "已认领"] else "待认领"
    else:
        table = "lost_items"
        final_status = status if status in ["未找回", "匹配中", "已找回"] else "未找回"

    return table, final_status


def import_excel():
    check_config()

    wb = load_workbook(EXCEL_PATH)
    ws = wb.active

    headers = [clean(cell.value) for cell in ws[1]]

    count_lost = 0
    count_found = 0
    count_skip = 0
    count_update = 0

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
        manage_code = clean(data.get("manage_code")) or generate_manage_code()

        image_url = get_image_url(data.get("image_filename"))

        if not item_name or not category:
            count_skip += 1
            continue

        table, final_status = get_table_and_status(status)

        existing = find_existing(table, item_name, category, event_date, location, contact)

        if existing:
            update_data = {}

            if image_url and not existing.get("image_url"):
                update_data["image_url"] = image_url

            if update_data:
                sb_update(table, existing["id"], update_data)
                count_update += 1
            else:
                count_skip += 1

            continue

        payload = {
            "item_name": item_name,
            "category": category,
            "color": color,
            "event_date": event_date,
            "location": location,
            "description": description,
            "contact": contact,
            "status": final_status,
            "created_at": now_str(),
            "image_url": image_url,
            "manage_code": manage_code,
        }

        created = sb_insert(table, payload)

        if created:
            if table == "lost_items":
                count_lost += 1
            else:
                count_found += 1

    print("导入完成")
    print(f"新增失物：{count_lost} 条")
    print(f"新增招领：{count_found} 条")
    print(f"更新图片链接：{count_update} 条")
    print(f"跳过重复/无效：{count_skip} 条")


if __name__ == "__main__":
    import_excel()
