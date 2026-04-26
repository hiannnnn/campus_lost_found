import os
from dotenv import load_dotenv
import re
import secrets
from datetime import datetime
from io import BytesIO
from pathlib import Path

import requests
from openpyxl import load_workbook
from PIL import Image

load_dotenv()

SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")
SUPABASE_BUCKET = "uploads"

BASE_DIR = Path(__file__).resolve().parent
EXCEL_PATH = BASE_DIR / "items.xlsx"
IMAGE_DIR = BASE_DIR / "static" / "uploads"

HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json"
}


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def clean(value):
    if value is None:
        return ""
    return str(value).strip()


def generate_manage_code():
    return secrets.token_hex(3).upper()


def safe_filename(name):
    stem = Path(name).stem
    stem = re.sub(r"[^a-zA-Z0-9_-]", "_", stem)
    if not stem:
        stem = "image"
    return f"{datetime.now().strftime('%Y%m%d%H%M%S%f')}_{stem}.jpg"


def compress_image(image_path, max_width=1280, quality=75):
    image = Image.open(image_path)

    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")

    width, height = image.size

    if width > max_width:
        new_height = int(height * (max_width / width))
        image = image.resize((max_width, new_height), Image.LANCZOS)

    output = BytesIO()
    image.save(output, format="JPEG", quality=quality, optimize=True)
    output.seek(0)

    return output


def upload_image(image_filename):
    if not image_filename:
        return ""

    image_path = IMAGE_DIR / image_filename

    if not image_path.exists():
        print(f"未找到图片：{image_filename}")
        return ""

    new_name = safe_filename(image_filename)
    storage_path = f"items/{new_name}"

    try:
        compressed_file = compress_image(image_path)
    except Exception as e:
        print(f"图片压缩失败：{image_filename}，原因：{e}")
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
        print(f"图片上传失败：{image_filename}")
        print(response.text)
        return ""

    return f"{SUPABASE_URL}/storage/v1/object/public/{SUPABASE_BUCKET}/{storage_path}"


def record_exists(table, item_name, category, event_date, location):
    url = f"{SUPABASE_URL}/rest/v1/{table}"

    params = {
        "select": "id",
        "item_name": f"eq.{item_name}",
        "category": f"eq.{category}",
        "event_date": f"eq.{event_date}",
        "location": f"eq.{location}",
        "limit": "1"
    }

    response = requests.get(url, headers=HEADERS, params=params, timeout=15)

    if response.status_code >= 400:
        print("查重失败：", response.text)
        return False

    return len(response.json()) > 0


def insert_record(table, data):
    url = f"{SUPABASE_URL}/rest/v1/{table}"

    response = requests.post(
        url,
        headers=HEADERS,
        json=data,
        timeout=15
    )

    if response.status_code >= 400:
        print("插入失败：", response.text)
        return False

    return True


def main():
    if not EXCEL_PATH.exists():
        print("未找到 items.xlsx")
        return

    wb = load_workbook(EXCEL_PATH)
    ws = wb.active

    headers = [clean(cell.value) for cell in ws[1]]

    lost_count = 0
    found_count = 0
    skip_count = 0

    for row in ws.iter_rows(min_row=2, values_only=True):
        row_data = dict(zip(headers, row))

        item_name = clean(row_data.get("item_name"))
        category = clean(row_data.get("category"))
        color = clean(row_data.get("color"))
        event_date = clean(row_data.get("event_date"))
        location = clean(row_data.get("location"))
        description = clean(row_data.get("description"))
        contact = clean(row_data.get("contact"))
        status = clean(row_data.get("status"))
        image_filename = clean(row_data.get("image_filename"))

        if not item_name or not category:
            continue

        if status in ["待认领", "已认领"]:
            table = "found_items"
            status = status or "待认领"
        else:
            table = "lost_items"
            status = status or "未找回"

        if record_exists(table, item_name, category, event_date, location):
            print(f"跳过重复数据：{item_name}")
            skip_count += 1
            continue

        image_url = upload_image(image_filename)

        data = {
            "item_name": item_name,
            "category": category,
            "color": color,
            "event_date": event_date,
            "location": location,
            "description": description,
            "contact": contact,
            "status": status,
            "created_at": now_str(),
            "image_url": image_url,
            "manage_code": generate_manage_code()
        }

        if insert_record(table, data):
            if table == "lost_items":
                lost_count += 1
            else:
                found_count += 1

    print("导入完成")
    print(f"失物：{lost_count} 条")
    print(f"招领：{found_count} 条")
    print(f"跳过重复：{skip_count} 条")


if __name__ == "__main__":
    main()
