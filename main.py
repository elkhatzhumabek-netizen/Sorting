import os
import urllib.request

MODEL_PATH = "checkpoint_best_ema.pth"
MODEL_URL = "https://huggingface.co/Elkhat/waste-sorting/resolve/main/checkpoint_best_ema.pth"

if not os.path.exists(MODEL_PATH):
    print("Скачивание модели с Hugging Face...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Модель успешно скачана!")
    
import base64
import csv
import hashlib
import hmac
import io
import os
import secrets
import sqlite3
import threading
import webbrowser
import zipfile

from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from PIL import Image, UnidentifiedImageError
from rfdetr import RFDETRLarge


# =========================================================
# SETTINGS
# =========================================================

BASE_DIR = Path(r"C:\Sorter")

MODEL_PATH = BASE_DIR / "checkpoint_best_ema.pth"
USER_HTML_PATH = BASE_DIR / "index.html"
ADMIN_HTML_PATH = BASE_DIR / "admin.html"

DB_PATH = BASE_DIR / "sorting.db"

UPLOAD_DIR = BASE_DIR / "uploads"
ORIGINAL_DIR = UPLOAD_DIR / "originals"
CROP_DIR = UPLOAD_DIR / "crops"

CROP_PADDING = 0.18
CONFIDENCE_THRESHOLD = 0.35
MAX_IMAGE_SIZE = 10 * 1024 * 1024

SESSION_COOKIE = "sorting_session"
SESSION_DAYS = 14

# ВАЖНО:
# Этот порядок соответствует исходной нумерации классов
# уже обученной модели RF-DETR.
MODEL_CLASS_NAMES = [
    "battery",
    "cardboard",
    "clear_bottle",
    "colored_bottle",
    "hdpe",
    "metal",
    "other_waste",
    "paper",
    "plastic_bag",
]

DISPLAY_CLASS_NAMES = [
    "battery",
    "cardboard",
    "clear_bottle",
    "colored_bottle",
    "hdpe",
    "metal",
    "paper",
    "plastic_bag",
    "other_waste",
]

OTHER_WASTE_DESCRIPTION = (
    "This category includes all waste items that do not "
    "belong to any of the other categories."
)

ADMIN_PHONE = os.getenv("SORTING_ADMIN_PHONE", "").strip()
ADMIN_PASSWORD = os.getenv("SORTING_ADMIN_PASSWORD", "")


# =========================================================
# APP
# =========================================================

app = FastAPI(title="Sorting - Smart Waste Sorter")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


# =========================================================
# DATABASE
# =========================================================

def db():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def table_columns(con, table_name):
    rows = con.execute(
        f"PRAGMA table_info({table_name})"
    ).fetchall()

    return {row["name"] for row in rows}


def init_db():
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)
    CROP_DIR.mkdir(parents=True, exist_ok=True)

    with db() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                phone TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)

        user_columns = table_columns(con, "users")

        if "password_hash" not in user_columns:
            con.execute(
                "ALTER TABLE users ADD COLUMN password_hash TEXT"
            )

        session_columns = table_columns(con, "sessions")

        if "role" not in session_columns:
            con.execute("""
                ALTER TABLE sessions
                ADD COLUMN role TEXT NOT NULL DEFAULT 'user'
            """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS uploads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                original_filename TEXT,
                original_path TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                usable INTEGER NOT NULL DEFAULT 1,
                consent_to_training INTEGER NOT NULL DEFAULT 0,
                model_version TEXT NOT NULL DEFAULT 'RF-DETR',
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS detected_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                upload_id INTEGER NOT NULL,
                predicted_class TEXT NOT NULL,
                corrected_class TEXT,
                confidence REAL NOT NULL,
                bbox TEXT NOT NULL,
                crop_path TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(upload_id) REFERENCES uploads(id)
            )
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                item_id INTEGER NOT NULL,
                old_class TEXT NOT NULL,
                new_class TEXT NOT NULL,
                admin_note TEXT DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(item_id) REFERENCES detected_items(id)
            )
        """)

        con.execute("""
            CREATE INDEX IF NOT EXISTS idx_uploads_user
            ON uploads(user_id)
        """)

        con.execute("""
            CREATE INDEX IF NOT EXISTS idx_items_upload
            ON detected_items(upload_id)
        """)

        con.execute("""
            CREATE INDEX IF NOT EXISTS idx_corrections_item
            ON corrections(item_id)
        """)

        con.execute("""
            CREATE INDEX IF NOT EXISTS idx_items_corrected_class
            ON detected_items(corrected_class)
        """)


init_db()


# =========================================================
# PASSWORD HASHING
# =========================================================

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)

    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        300_000,
    )

    return (
        base64.b64encode(salt).decode("ascii")
        + "$"
        + base64.b64encode(derived).decode("ascii")
    )


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_text, hash_text = stored_hash.split("$", 1)

        salt = base64.b64decode(salt_text)
        expected = base64.b64decode(hash_text)

        actual = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            300_000,
        )

        return hmac.compare_digest(actual, expected)

    except Exception:
        return False


# =========================================================
# VALIDATION
# =========================================================

def normalize_phone(phone: str) -> str:
    digits = "".join(ch for ch in phone if ch.isdigit())

    if len(digits) == 11 and digits.startswith("8"):
        digits = "7" + digits[1:]
    elif len(digits) == 10:
        digits = "7" + digits

    if len(digits) != 11 or not digits.startswith("77"):
        raise HTTPException(
            status_code=400,
            detail="Введите номер Казахстана в формате +7 7XX XXX XX XX.",
        )

    return "+" + digits


def validate_name(name: str) -> str:
    cleaned = " ".join(name.strip().split())

    if not 2 <= len(cleaned) <= 50:
        raise HTTPException(
            status_code=400,
            detail="Имя должно содержать от 2 до 50 символов.",
        )

    if not any(char.isalpha() for char in cleaned):
        raise HTTPException(
            status_code=400,
            detail="Введите корректное имя.",
        )

    if not all(char.isalpha() or char in " -'’" for char in cleaned):
        raise HTTPException(
            status_code=400,
            detail="В имени используйте буквы, пробел, дефис или апостроф.",
        )

    return cleaned


def validate_password(password: str):
    if len(password) < 8 or len(password) > 128:
        raise HTTPException(
            status_code=400,
            detail="Пароль должен содержать от 8 до 128 символов.",
        )


# =========================================================
# AUTH MODELS
# =========================================================

class RegisterData(BaseModel):
    name: str
    phone: str
    password: str
    consent_to_training: bool = False


class LoginData(BaseModel):
    phone: str
    password: str


class CorrectionData(BaseModel):
    new_class: str


# =========================================================
# SESSION MANAGEMENT
# =========================================================

def create_session(user_id: int, role: str, response: Response):
    token = secrets.token_urlsafe(48)

    with db() as con:
        con.execute(
            """
            INSERT INTO sessions (token, user_id, role)
            VALUES (?, ?, ?)
            """,
            (token, user_id, role),
        )

    response.set_cookie(
        key=SESSION_COOKIE,
        value=token,
        httponly=True,
        samesite="lax",
        secure=False,
        max_age=60 * 60 * 24 * SESSION_DAYS,
        path="/",
    )


def get_session(request: Request):
    token = request.cookies.get(SESSION_COOKIE)

    if not token:
        return None

    with db() as con:
        row = con.execute("""
            SELECT
                users.id,
                users.name,
                users.phone,
                sessions.role
            FROM sessions
            JOIN users ON users.id = sessions.user_id
            WHERE sessions.token = ?
        """, (token,)).fetchone()

    return dict(row) if row else None


def require_user(request: Request):
    user = get_session(request)

    if not user:
        raise HTTPException(
            status_code=401,
            detail="Сначала войдите в Sorting.",
        )

    if user["role"] != "user":
        raise HTTPException(
            status_code=403,
            detail="Этот раздел предназначен для обычных пользователей.",
        )

    return user


def require_admin(request: Request):
    user = get_session(request)

    if not user or user["role"] != "admin":
        raise HTTPException(
            status_code=403,
            detail="Доступ разрешён только администратору.",
        )

    return user


# =========================================================
# FRONTEND PAGES
# =========================================================

@app.get("/")
async def user_page():
    if not USER_HTML_PATH.exists():
        raise HTTPException(404, "index.html не найден.")

    return FileResponse(USER_HTML_PATH)


@app.get("/admin")
async def admin_page():
    if not ADMIN_HTML_PATH.exists():
        raise HTTPException(404, "admin.html не найден.")

    return FileResponse(ADMIN_HTML_PATH)


# =========================================================
# USER REGISTRATION
# =========================================================

@app.post("/auth/register")
async def register(data: RegisterData, response: Response):
    name = validate_name(data.name)
    phone = normalize_phone(data.phone)

    if ADMIN_PHONE:
        try:
            reserved_admin_phone = normalize_phone(ADMIN_PHONE)
        except HTTPException:
            raise HTTPException(
                status_code=500,
                detail="Неправильно настроен номер администратора.",
            )

        if phone == reserved_admin_phone:
            raise HTTPException(
                status_code=403,
                detail="Этот номер зарезервирован для администратора.",
            )

    validate_password(data.password)

    password_hash = hash_password(data.password)

    with db() as con:
        existing = con.execute(
            "SELECT id FROM users WHERE phone = ?",
            (phone,),
        ).fetchone()

        if existing:
            raise HTTPException(
                status_code=409,
                detail="Этот номер уже зарегистрирован. Войдите в аккаунт.",
            )

        cursor = con.execute("""
            INSERT INTO users (name, phone, password_hash)
            VALUES (?, ?, ?)
        """, (name, phone, password_hash))

        user_id = cursor.lastrowid

    create_session(user_id, "user", response)

    return {
        "authenticated": True,
        "role": "user",
        "user": {
            "id": user_id,
            "name": name,
            "phone": phone,
        },
        "message": "Регистрация успешно завершена.",
    }


# =========================================================
# USER LOGIN
# =========================================================

@app.post("/auth/login")
async def login(data: LoginData, response: Response):
    phone = normalize_phone(data.phone)

    with db() as con:
        user = con.execute("""
            SELECT id, name, phone, password_hash
            FROM users
            WHERE phone = ?
        """, (phone,)).fetchone()

    if not user or not user["password_hash"]:
        raise HTTPException(
            status_code=401,
            detail="Номер не зарегистрирован или пароль ещё не установлен.",
        )

    if not verify_password(data.password, user["password_hash"]):
        raise HTTPException(
            status_code=401,
            detail="Неверный номер телефона или пароль.",
        )

    create_session(user["id"], "user", response)

    return {
        "authenticated": True,
        "role": "user",
        "user": {
            "id": user["id"],
            "name": user["name"],
            "phone": user["phone"],
        },
        "message": "Вы успешно вошли в Sorting.",
    }


# =========================================================
# ADMIN LOGIN
# =========================================================

@app.post("/admin/login")
async def admin_login(data: LoginData, response: Response):
    if not ADMIN_PHONE or not ADMIN_PASSWORD:
        raise HTTPException(
            status_code=503,
            detail="Администратор не настроен. Настройте переменные Windows.",
        )

    try:
        phone = normalize_phone(data.phone)
        admin_phone = normalize_phone(ADMIN_PHONE)
    except HTTPException:
        raise HTTPException(
            status_code=401,
            detail="Неверный номер телефона или пароль.",
        )

    phone_ok = hmac.compare_digest(phone, admin_phone)
    password_ok = hmac.compare_digest(
        data.password,
        ADMIN_PASSWORD,
    )

    if not phone_ok or not password_ok:
        raise HTTPException(
            status_code=401,
            detail="Неверный номер телефона или пароль администратора.",
        )

    with db() as con:
        admin = con.execute(
            "SELECT id FROM users WHERE phone = ?",
            (admin_phone,),
        ).fetchone()

        if admin:
            admin_id = admin["id"]
            con.execute(
                "UPDATE users SET name = ? WHERE id = ?",
                ("Sorting Administrator", admin_id),
            )
        else:
            cursor = con.execute("""
                INSERT INTO users (name, phone, password_hash)
                VALUES (?, ?, ?)
            """, (
                "Sorting Administrator",
                admin_phone,
                hash_password(ADMIN_PASSWORD),
            ))
            admin_id = cursor.lastrowid

    create_session(admin_id, "admin", response)

    return {
        "authenticated": True,
        "role": "admin",
        "message": "Добро пожаловать в Sorting Admin.",
    }


# =========================================================
# CURRENT SESSION
# =========================================================

@app.get("/me")
async def me(request: Request):
    user = get_session(request)

    if not user:
        return {"authenticated": False}

    return {
        "authenticated": True,
        "role": user["role"],
        "user": {
            "id": user["id"],
            "name": user["name"],
            "phone": user["phone"],
        },
    }


# =========================================================
# LOGOUT
# =========================================================

@app.post("/logout")
async def logout(request: Request, response: Response):
    token = request.cookies.get(SESSION_COOKIE)

    if token:
        with db() as con:
            con.execute(
                "DELETE FROM sessions WHERE token = ?",
                (token,),
            )

    response.delete_cookie(SESSION_COOKIE, path="/")

    return {"ok": True}


# =========================================================
# AI MODEL
# =========================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Не найдена модель RF-DETR: {MODEL_PATH}"
    )

model = RFDETRLarge(
    pretrain_weights=str(MODEL_PATH),
    num_classes=9,
    trust_checkpoint=True,
)


def get_class_name(class_id):
    names = getattr(model, "class_names", None)
    index = int(class_id)

    if isinstance(names, dict):
        if index in names:
            return str(names[index])

    elif names is not None:
        try:
            return str(names[index])
        except (IndexError, KeyError, TypeError):
            pass

    if 0 <= index < len(MODEL_CLASS_NAMES):
        return MODEL_CLASS_NAMES[index]

    return "other_waste"


# =========================================================
# IMAGE CROPPING
# =========================================================

def make_padded_crop(image, box):
    image_width, image_height = image.size

    x1, y1, x2, y2 = [float(value) for value in box]

    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)

    pad_x = max(8, int(box_width * CROP_PADDING))
    pad_y = max(8, int(box_height * CROP_PADDING))

    left = max(0, int(x1) - pad_x)
    top = max(0, int(y1) - pad_y)
    right = min(image_width, int(x2) + pad_x)
    bottom = min(image_height, int(y2) + pad_y)

    if right <= left or bottom <= top:
        raise ValueError("Некорректные координаты объекта.")

    return image.crop((left, top, right, bottom))


# =========================================================
# FILE HELPERS
# =========================================================

def save_image(image: Image.Image, folder: Path, prefix: str) -> Path:
    filename = f"{prefix}_{secrets.token_hex(12)}.jpg"
    path = folder / filename

    image.convert("RGB").save(
        path,
        format="JPEG",
        quality=92,
        optimize=True,
    )

    return path


def image_to_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()

    image.convert("RGB").save(
        buffer,
        format="JPEG",
        quality=88,
    )

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    return f"data:image/jpeg;base64,{encoded}"


def get_detection_value(detections, name):
    value = getattr(detections, name, None)

    if value is None:
        raise ValueError(
            f"RF-DETR не вернул поле {name}."
        )

    if hasattr(value, "tolist"):
        value = value.tolist()

    return value


# =========================================================
# AI PREDICTION
# =========================================================

@app.post("/predict")
async def predict(
    request: Request,
    file: UploadFile = File(...),
    consent_to_training: bool = Form(False),
):
    user = require_user(request)

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Загрузите файл изображения.",
        )

    image_bytes = await file.read(MAX_IMAGE_SIZE + 1)

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Размер изображения не должен превышать 10 МБ.",
        )

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Файл пустой.",
        )

    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
        image = image.convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Не удалось открыть изображение.",
        )

    original_path = save_image(
        image,
        ORIGINAL_DIR,
        "original",
    )

    with db() as con:
        cursor = con.execute(
            """
            INSERT INTO uploads (
                user_id,
                original_filename,
                original_path,
                consent_to_training
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                user["id"],
                Path(file.filename or "image.jpg").name,
                str(original_path),
                int(consent_to_training),
            ),
        )

        upload_id = cursor.lastrowid

    try:
        detections = model.predict(
            image,
            threshold=CONFIDENCE_THRESHOLD,
        )

        boxes = get_detection_value(detections, "xyxy")
        confidences = get_detection_value(detections, "confidence")
        class_ids = get_detection_value(detections, "class_id")

        items = []

        for box, confidence, class_id in zip(
            boxes,
            confidences,
            class_ids,
        ):
            class_name = get_class_name(class_id)

            if class_name not in MODEL_CLASS_NAMES:
                class_name = "other_waste"

            confidence_value = float(confidence)

            if confidence_value < CONFIDENCE_THRESHOLD:
                continue

            crop = make_padded_crop(image, box)

            crop_path = save_image(
                crop,
                CROP_DIR,
                "crop",
            )

            bbox = [float(value) for value in box]

            with db() as con:
                cursor = con.execute(
                    """
                    INSERT INTO detected_items (
                        upload_id,
                        predicted_class,
                        confidence,
                        bbox,
                        crop_path
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        upload_id,
                        class_name,
                        confidence_value,
                        str(bbox),
                        str(crop_path),
                    ),
                )

            items.append({
                "id": cursor.lastrowid,
                "class_name": class_name,
                "confidence": round(confidence_value * 100, 2),
                "bbox": bbox,
                "crop_bbox": bbox,
                "crop": image_to_base64(crop),
            })

        return {
            "detected": len(items) > 0,
            "total": len(items),
            "items": items,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка распознавания: {str(error)}",
        )


# =========================================================
# ADMIN STATISTICS
# =========================================================

@app.get("/admin/api/stats")
async def admin_stats(request: Request):
    require_admin(request)

    with db() as con:
        users_count = con.execute(
            "SELECT COUNT(*) FROM users"
        ).fetchone()[0]

        uploads_count = con.execute(
            "SELECT COUNT(*) FROM uploads"
        ).fetchone()[0]

        items_count = con.execute(
            "SELECT COUNT(*) FROM detected_items"
        ).fetchone()[0]

        corrections_count = con.execute(
            "SELECT COUNT(*) FROM corrections"
        ).fetchone()[0]

        usable_count = con.execute(
            "SELECT COUNT(*) FROM uploads WHERE usable = 1"
        ).fetchone()[0]

        consent_count = con.execute("""
            SELECT COUNT(*)
            FROM uploads
            WHERE consent_to_training = 1
        """).fetchone()[0]

    return {
        "users": users_count,
        "uploads": uploads_count,
        "detected_items": items_count,
        "corrections": corrections_count,
        "usable_uploads": usable_count,
        "consented_uploads": consent_count,
    }


# =========================================================
# ADMIN ITEMS
# =========================================================

@app.get("/admin/api/items")
async def admin_items(
    request: Request,
    limit: int = 100,
    offset: int = 0,
    low_confidence: bool = False,
):
    require_admin(request)

    limit = max(1, min(limit, 500))
    offset = max(0, offset)

    query = """
        SELECT
            detected_items.id,
            detected_items.upload_id,
            detected_items.predicted_class,
            detected_items.corrected_class,
            detected_items.confidence,
            detected_items.bbox,
            detected_items.crop_path,
            detected_items.created_at,
            uploads.user_id,
            uploads.original_filename,
            uploads.original_path,
            uploads.usable,
            uploads.consent_to_training
        FROM detected_items
        JOIN uploads
            ON uploads.id = detected_items.upload_id
    """

    parameters = []

    if low_confidence:
        query += " WHERE detected_items.confidence < ?"
        parameters.append(0.60)

    query += """
        ORDER BY detected_items.id DESC
        LIMIT ? OFFSET ?
    """

    parameters.extend([limit, offset])

    with db() as con:
        rows = con.execute(
            query,
            parameters,
        ).fetchall()

    items = []

    for row in rows:
        item = dict(row)

        crop_filename = Path(item["crop_path"]).name
        original_filename = Path(item["original_path"]).name

        item["crop_url"] = (
            f"/admin/media/crops/{crop_filename}"
        )

        item["original_url"] = (
            f"/admin/media/originals/{original_filename}"
        )

        item["confidence"] = round(
            float(item["confidence"]) * 100,
            2,
        )

        items.append(item)

    return {
        "items": items,
        "count": len(items),
        "limit": limit,
        "offset": offset,
    }


# =========================================================
# ADMIN IMAGE ACCESS
# =========================================================

@app.get("/admin/media/crops/{filename}")
async def admin_crop(
    filename: str,
    request: Request,
):
    require_admin(request)

    safe_name = Path(filename).name

    if safe_name != filename:
        raise HTTPException(400, "Некорректное имя файла.")

    path = CROP_DIR / safe_name

    if not path.is_file():
        raise HTTPException(404, "Изображение не найдено.")

    return FileResponse(path)


@app.get("/admin/media/originals/{filename}")
async def admin_original(
    filename: str,
    request: Request,
):
    require_admin(request)

    safe_name = Path(filename).name

    if safe_name != filename:
        raise HTTPException(400, "Некорректное имя файла.")

    path = ORIGINAL_DIR / safe_name

    if not path.is_file():
        raise HTTPException(404, "Изображение не найдено.")

    return FileResponse(path)


# =========================================================
# ADMIN CORRECTION
# =========================================================

@app.post("/admin/api/items/{item_id}/correct")
async def correct_item(
    item_id: int,
    data: CorrectionData,
    request: Request,
):
    require_admin(request)

    new_class = data.new_class.strip()

    if new_class not in MODEL_CLASS_NAMES:
        raise HTTPException(
            status_code=400,
            detail="Неизвестная категория.",
        )

    with db() as con:
        item = con.execute(
            """
            SELECT id, predicted_class, corrected_class
            FROM detected_items
            WHERE id = ?
            """,
            (item_id,),
        ).fetchone()

        if not item:
            raise HTTPException(
                status_code=404,
                detail="Объект не найден.",
            )

        old_class = (
            item["corrected_class"]
            or item["predicted_class"]
        )

        con.execute(
            """
            UPDATE detected_items
            SET corrected_class = ?
            WHERE id = ?
            """,
            (new_class, item_id),
        )

        con.execute(
            """
            INSERT INTO corrections (
                item_id,
                old_class,
                new_class
            )
            VALUES (?, ?, ?)
            """,
            (item_id, old_class, new_class),
        )

    return {
        "success": True,
        "item_id": item_id,
        "old_class": old_class,
        "new_class": new_class,
    }


# =========================================================
# ADMIN UPLOAD STATUS
# =========================================================

@app.post("/admin/api/uploads/{upload_id}/unusable")
async def mark_upload_unusable(
    upload_id: int,
    request: Request,
):
    require_admin(request)

    with db() as con:
        cursor = con.execute(
            """
            UPDATE uploads
            SET usable = 0
            WHERE id = ?
            """,
            (upload_id,),
        )

        if cursor.rowcount == 0:
            raise HTTPException(
                status_code=404,
                detail="Загрузка не найдена.",
            )

    return {
        "success": True,
        "upload_id": upload_id,
        "usable": False,
    }


@app.post("/admin/api/uploads/{upload_id}/usable")
async def mark_upload_usable(
    upload_id: int,
    request: Request,
):
    require_admin(request)

    with db() as con:
        cursor = con.execute(
            """
            UPDATE uploads
            SET usable = 1
            WHERE id = ?
            """,
            (upload_id,),
        )

        if cursor.rowcount == 0:
            raise HTTPException(
                status_code=404,
                detail="Загрузка не найдена.",
            )

    return {
        "success": True,
        "upload_id": upload_id,
        "usable": True,
    }


# =========================================================
# ADMIN DATASET EXPORT
# =========================================================

@app.get("/admin/api/export")
async def export_dataset(request: Request):
    require_admin(request)

    buffer = io.BytesIO()

    with db() as con:
        rows = con.execute("""
            SELECT
                detected_items.id,
                detected_items.predicted_class,
                detected_items.corrected_class,
                detected_items.confidence,
                detected_items.crop_path,
                uploads.consent_to_training,
                uploads.usable
            FROM detected_items
            JOIN uploads
                ON uploads.id = detected_items.upload_id
            WHERE uploads.consent_to_training = 1
              AND uploads.usable = 1
            ORDER BY detected_items.id
        """).fetchall()

    with zipfile.ZipFile(
        buffer,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:

        csv_buffer = io.StringIO()
        writer = csv.writer(csv_buffer)

        writer.writerow([
            "filename",
            "class_name",
            "predicted_class",
            "confidence",
        ])

        exported_count = 0

        for row in rows:
            crop_path = Path(row["crop_path"])

            if not crop_path.is_file():
                continue

            class_name = (
                row["corrected_class"]
                or row["predicted_class"]
            )

            if class_name not in MODEL_CLASS_NAMES:
                continue

            filename = f"images/{crop_path.name}"

            archive.write(
                crop_path,
                arcname=filename,
            )

            writer.writerow([
                crop_path.name,
                class_name,
                row["predicted_class"],
                round(float(row["confidence"]), 4),
            ])

            exported_count += 1

        writer.writerow([])
        writer.writerow(["Total exported objects", exported_count])

        archive.writestr(
            "labels.csv",
            csv_buffer.getvalue(),
        )

    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition":
                'attachment; filename="sorting_dataset.zip"'
        },
    )


# =========================================================
# START SERVER
# =========================================================

if __name__ == "__main__":
    print("======================================")
    print("       SORTING AI SERVER")
    print("======================================")
    print("User page:  http://127.0.0.1:8000/")
    print("Admin page: http://127.0.0.1:8000/admin")
    print("======================================")

    threading.Timer(
        2,
        lambda: webbrowser.open(
            "http://127.0.0.1:8000/"
        ),
    ).start()

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
    )
