import os
import json
import sqlite3
import uuid
import datetime
import secrets
import requests
import base64
import socket
import urllib.request
from pathlib import Path
from functools import wraps

from flask import Flask, render_template, request, jsonify, redirect, url_for, session, g

# ── Load Config ──────────────────────────────────────────────────────────────
CONFIG_PATH = Path(__file__).parent / "config.json"
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

# Auto-generate secret_key if empty
if not CONFIG.get("secret_key"):
    CONFIG["secret_key"] = secrets.token_hex(32)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(CONFIG, f, ensure_ascii=False, indent=2)

# ── App Init ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = CONFIG["secret_key"]
app.config["MAX_CONTENT_LENGTH"] = CONFIG["max_upload_size_mb"] * 1024 * 1024

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / CONFIG["upload_dir"]
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / CONFIG["database"]
ARK_API_KEY = CONFIG["ark_api_key"]
ARK_ENDPOINT = CONFIG["ark_endpoint"]
VISION_MODEL = CONFIG["vision_model"]
TEXT_MODEL = CONFIG["text_model"]

# ── Database ──────────────────────────────────────────────────────────────────
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(str(DB_PATH))
        g.db.row_factory = sqlite3.Row
    return g.db

def close_db(e=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()

app.teardown_appcontext(close_db)

def init_db():
    db = get_db()
    db.executescript("""
        CREATE TABLE IF NOT EXISTS exams (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            original_name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            status TEXT DEFAULT 'pending'
        );

        CREATE TABLE IF NOT EXISTS questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            exam_id TEXT NOT NULL,
            question_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            student_answer TEXT,
            correct_answer TEXT,
            is_correct INTEGER DEFAULT 0,
            explanation TEXT,
            knowledge_points TEXT,
            knowledge_point TEXT,
            FOREIGN KEY (exam_id) REFERENCES exams(id)
        );

        CREATE TABLE IF NOT EXISTS vocabulary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            exam_id TEXT NOT NULL,
            word TEXT NOT NULL,
            meaning TEXT,
            example_sentence TEXT,
            category TEXT DEFAULT 'unknown',
            FOREIGN KEY (exam_id) REFERENCES exams(id)
        );

        CREATE TABLE IF NOT EXISTS analysis_summary (
            exam_id TEXT PRIMARY KEY,
            total_questions INTEGER DEFAULT 0,
            correct_count INTEGER DEFAULT 0,
            wrong_count INTEGER DEFAULT 0,
            score TEXT,
            raw_text TEXT,
            summary_text TEXT,
            weak_points TEXT,
            FOREIGN KEY (exam_id) REFERENCES exams(id)
        );
    """)
    # Migrate: add new columns if they don't exist
    try:
        db.execute("ALTER TABLE questions ADD COLUMN question_type TEXT DEFAULT ''")
    except (sqlite3.OperationalError):
        pass  # Column already exists
    try:
        db.execute("ALTER TABLE questions ADD COLUMN passage_index INTEGER")
    except (sqlite3.OperationalError):
        pass
    try:
        db.execute("ALTER TABLE exams ADD COLUMN page_count INTEGER DEFAULT 1")
    except (sqlite3.OperationalError):
        pass

    # New tables for reading analysis
    db.executescript("""
        CREATE TABLE IF NOT EXISTS reading_passages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            exam_id TEXT NOT NULL,
            passage_index INTEGER NOT NULL,
            passage_text TEXT,
            theme_context TEXT,
            genre TEXT,
            FOREIGN KEY (exam_id) REFERENCES exams(id)
        );

        CREATE TABLE IF NOT EXISTS reading_vocabulary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            exam_id TEXT NOT NULL,
            passage_index INTEGER,
            word TEXT NOT NULL,
            meaning TEXT,
            word_type TEXT DEFAULT '高考高频词汇',
            example_sentence TEXT,
            FOREIGN KEY (exam_id) REFERENCES exams(id)
        );

        CREATE TABLE IF NOT EXISTS exam_images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            exam_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            page_order INTEGER NOT NULL,
            FOREIGN KEY (exam_id) REFERENCES exams(id)
        );
    """)
    db.commit()

with app.app_context():
    init_db()

# ── Server IP Detection ──────────────────────────────────────────────────────
def get_server_ip():
    try:
        req = urllib.request.Request(
            "http://ip-api.com/json/?fields=query",
            headers={"User-Agent": "curl/8.0"}
        )
        resp = urllib.request.urlopen(req, timeout=5)
        data = json.loads(resp.read())
        return data.get("query", "0.0.0.0")
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.1)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "0.0.0.0"

SERVER_IP = get_server_ip()

# ── Ark API Helpers ──────────────────────────────────────────────────────────
def call_ark_api(payload, retries=3):
    """Call Doubao Ark API with retry on timeout"""
    for attempt in range(retries):
        try:
            resp = requests.post(
                ARK_ENDPOINT,
                headers={
                    "Authorization": f"Bearer {ARK_API_KEY}",
                    "Content-Type": "application/json"
                },
                json=payload,
                timeout=300
            )
            if resp.status_code != 200:
                raise Exception(f"API Error {resp.status_code}: {resp.text}")
            return resp.json()
        except (requests.exceptions.Timeout, TimeoutError) as e:
            if attempt < retries - 1:
                import time; time.sleep(3 * (attempt + 1))
            else:
                raise Exception(f"API超时，已重试{retries}次: {e}")

def compress_image(image_path, max_size=1600, quality=75):
    """Compress image to reduce base64 payload size"""
    from PIL import Image
    img = Image.open(image_path)
    if img.mode in ('RGBA', 'P'):
        img = img.convert('RGB')
    w, h = img.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    import io
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality)
    return base64.b64encode(buf.getvalue()).decode()

def analyze_exam(image_paths):
    """One-shot analysis with multi-image support and reading analysis"""
    # Build content array: text + all images
    text_prompt = (
        "你是一位资深英语教师和试卷分析专家。请仔细观察这张英语试卷图片（可能有多张图片代表多页），"
        "图片中包含学生的作答和老师的批改痕迹（红笔勾、叉号、改正、分数等）。\n\n"
        "请一次性完成以下所有分析，严格按照JSON格式输出，不要包含任何其他文字：\n"
        "{\n"
        '  "reading_passages": [\n'
        "    // 【阅读语篇分析】如果试卷中有阅读理解题，请识别每个阅读语篇\n"
        "    {\n"
        '      "passage_index": 0,  // 语篇编号（从0开始）\n'
        '      "passage_text": "语篇原文（完整识别）",\n'
        '      "theme_context": "主题语境",  // 必须从以下选：人与自然/人与社会/人与自我\n'
        '      "genre": "语篇体裁"  // 记叙文/说明文/议论文/新闻报道/应用文/其他\n'
        "    }\n"
        "  ],\n\n"
        '  "questions": [\n'
        "    {\n"
        '      "content": "题目完整原文（含选项）",\n'
        '      "student_answer": "学生填写的答案",\n'
        '      "correct_answer": "正确答案",\n'
        '      "is_correct": true或false,\n'
        '      "question_type": "题型分类",\n'
        '      "knowledge_point": "知识点归类",\n'
        '      "passage_index": null\n'
        "    }\n"
        "  ],\n\n"
        '  "total_score": "得分/满分，如 6/10",\n\n'
        '  "weak_points": "薄弱知识点总结（中文，2-3句话，分析错题规律）",\n\n'
        '  "reading_vocabulary": [\n'
        "    // 【阅读高频词汇】从阅读语篇中提取高考高频词汇和熟词生义\n"
        "    {\n"
        '      "word": "高考高频词或熟词生义",\n'
        '      "meaning": "在本语篇中的具体释义",\n'
        '      "word_type": "类型",  // 高考高频词汇 或 熟词生义\n'
        '      "example": "含该词的原文句子（抄试卷原句）",\n'
        '      "passage_index": 0  // 来源语篇编号\n'
        "    }\n"
        "  ],\n\n"
        '  "recommendations": "针对薄弱点的具体学习建议（中文，2-3句话）"\n'
        "}\n\n"
        "【重要规则】\n"
        "1. 仔细观察红色/其他颜色的批改标记（✓✗等），据此判断对错\n"
        "2. question_type 分类规则：阅读理解题从以下选 - 细节理解/推理判断/主旨大意/词义猜测/观点态度/篇章结构/写作目的；"
        "语法/词汇题用大类 - 时态语态/非谓语动词/从句/虚拟语气/情态动词/主谓一致/词汇辨析/固定搭配\n"
        "3. knowledge_point 用较宽归类（如\"阅读理解-细节题\"而非\"反意疑问句细节\"），让相同题型的问题能聚合\n"
        "4. 多页图片共同组成一份完整试卷\n"
        "5. theme_context从以下选：人与自然/人与社会/人与自我\n"
        "6. 高考高频词汇优先提取考纲3500重点词；熟词生义即熟悉单词在文中的不常见含义\n"
        "7. 尽可能识别所有题目，不要遗漏\n"
        "8. 如果试卷没有阅读题，reading_passages和reading_vocabulary留空数组"
    )
    content = [{"type": "text", "text": text_prompt}]

    # Add all images
    for img_path in image_paths:
        b64 = compress_image(img_path)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
        })

    payload = {
        "model": VISION_MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 8192
    }

    data = call_ark_api(payload)
    content = data["choices"][0]["message"]["content"]

    # Parse JSON from response
    try:
        text = content.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0].strip()
        elif "```" in text:
            text = text.split("```")[1].split("```")[0].strip()
        return json.loads(text)
    except (json.JSONDecodeError, IndexError):
        return {
            "questions": [], "total_score": "", "weak_points": "",
            "reading_passages": [], "reading_vocabulary": [],
            "vocabulary": [], "recommendations": content
        }

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "files" not in request.files and "file" not in request.files:
        return jsonify({"error": "请选择文件"}), 400

    files = request.files.getlist("files")
    if not files or all(f.filename == "" for f in files):
        # Fallback to single file field
        file = request.files.get("file")
        if not file or file.filename == "":
            return jsonify({"error": "请选择文件"}), 400
        files = [file]

    # Filter out empty filenames
    files = [f for f in files if f.filename != ""]

    valid_exts = (".png", ".jpg", ".jpeg", ".gif", ".webp")
    for f in files:
        ext = "." + f.filename.rsplit(".", 1)[1].lower() if "." in f.filename else ""
        if ext not in valid_exts:
            return jsonify({"error": f"文件 {f.filename} 格式不支持，仅支持 PNG/JPG/JPEG/GIF/WEBP"}), 400

    # Create exam record
    exam_id = str(uuid.uuid4())[:8]
    db = get_db()
    now = datetime.datetime.now().isoformat()
    original_names = ", ".join([f.filename for f in files])
    first_ext = "." + files[0].filename.rsplit(".", 1)[1].lower()
    first_filename = f"{exam_id}_p0{first_ext}"

    db.execute(
        "INSERT INTO exams (id, filename, original_name, created_at, status, page_count) VALUES (?, ?, ?, ?, 'uploaded', ?)",
        (exam_id, first_filename, original_names, now, len(files))
    )

    # Save each image
    for i, file in enumerate(files):
        ext = "." + file.filename.rsplit(".", 1)[1].lower()
        fname = f"{exam_id}_p{i}{ext}"
        filepath = UPLOAD_DIR / fname
        file.save(str(filepath))
        db.execute(
            "INSERT INTO exam_images (exam_id, filename, page_order) VALUES (?, ?, ?)",
            (exam_id, fname, i)
        )

    db.commit()

    return jsonify({"exam_id": exam_id, "redirect": url_for("process", exam_id=exam_id)})

@app.route("/process/<exam_id>")
def process(exam_id):
    db = get_db()
    exam = db.execute("SELECT * FROM exams WHERE id = ?", (exam_id,)).fetchone()
    if not exam:
        return redirect(url_for("index"))
    return render_template("process.html", exam=dict(exam))

@app.route("/api/process/<exam_id>", methods=["POST"])
def api_process(exam_id):
    """API endpoint to trigger AI processing"""
    db = get_db()
    exam = db.execute("SELECT * FROM exams WHERE id = ?", (exam_id,)).fetchone()
    if not exam:
        return jsonify({"error": "试卷不存在"}), 404

    try:
        db.execute("UPDATE exams SET status = 'processing' WHERE id = ?", (exam_id,))
        db.commit()

        # Get all image files for this exam
        images = db.execute(
            "SELECT * FROM exam_images WHERE exam_id = ? ORDER BY page_order",
            (exam_id,)
        ).fetchall()

        if not images:
            # Fallback: single image from exams.filename
            image_paths = [str(UPLOAD_DIR / exam["filename"])]
        else:
            image_paths = [str(UPLOAD_DIR / img["filename"]) for img in images]

        # One-shot analysis: send all images to Vision API
        result = analyze_exam(image_paths)

        questions = result.get("questions", [])
        reading_passages = result.get("reading_passages", [])
        reading_vocab = result.get("reading_vocabulary", [])
        total_score = result.get("total_score", "")
        weak_points = result.get("weak_points", "")
        vocabulary = result.get("vocabulary", [])
        recommendations = result.get("recommendations", "")

        # Save reading passages
        for rp in reading_passages:
            db.execute(
                "INSERT INTO reading_passages (exam_id, passage_index, passage_text, theme_context, genre) VALUES (?, ?, ?, ?, ?)",
                (exam_id, rp.get("passage_index", 0), rp.get("passage_text", ""),
                 rp.get("theme_context", ""), rp.get("genre", ""))
            )

        # Save reading vocabulary
        for rv in reading_vocab:
            db.execute(
                "INSERT INTO reading_vocabulary (exam_id, passage_index, word, meaning, word_type, example_sentence) VALUES (?, ?, ?, ?, ?, ?)",
                (exam_id, rv.get("passage_index"), rv.get("word", ""),
                 rv.get("meaning", ""), rv.get("word_type", "高考高频词汇"),
                 rv.get("example", ""))
            )

        # Save questions
        wrong_count = 0
        for i, q in enumerate(questions):
            is_correct = 1 if q.get("is_correct") else 0
            if not is_correct:
                wrong_count += 1
            passage_idx = q.get("passage_index")
            db.execute(
                "INSERT INTO questions (exam_id, question_index, content, student_answer, correct_answer, is_correct, knowledge_point, question_type, passage_index) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (exam_id, i, q.get("content", ""), q.get("student_answer", ""),
                 q.get("correct_answer", ""), is_correct, q.get("knowledge_point", ""),
                 q.get("question_type", ""), passage_idx)
            )

        # Save general vocabulary (from non-reading parts)
        for v in vocabulary:
            db.execute(
                "INSERT INTO vocabulary (exam_id, word, meaning, example_sentence, category) VALUES (?, ?, ?, ?, ?)",
                (exam_id, v.get("word", ""), v.get("meaning", ""),
                 v.get("example", ""), v.get("category", "unknown"))
            )

        # Save summary
        total = len(questions)
        correct_count = total - wrong_count

        db.execute(
            "INSERT OR REPLACE INTO analysis_summary (exam_id, total_questions, correct_count, wrong_count, score, raw_text, summary_text, weak_points) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (exam_id, total, correct_count, wrong_count, total_score, "", recommendations, weak_points)
        )

        db.execute("UPDATE exams SET status = 'completed' WHERE id = ?", (exam_id,))
        db.commit()

        return jsonify({
            "exam_id": exam_id,
            "total": total,
            "correct": correct_count,
            "wrong": wrong_count,
            "score": total_score,
            "weak_points": weak_points,
            "recommendations": recommendations
        })

    except Exception as e:
        db.execute("UPDATE exams SET status = 'error' WHERE id = ?", (exam_id,))
        db.commit()
        return jsonify({"error": str(e)}), 500

@app.route("/result/<exam_id>")
def result(exam_id):
    db = get_db()
    exam = db.execute("SELECT * FROM exams WHERE id = ?", (exam_id,)).fetchone()
    if not exam:
        return redirect(url_for("index"))

    questions = db.execute(
        "SELECT * FROM questions WHERE exam_id = ? ORDER BY question_index", (exam_id,)
    ).fetchall()

    vocabulary = db.execute(
        "SELECT * FROM vocabulary WHERE exam_id = ?", (exam_id,)
    ).fetchall()

    reading_passages = db.execute(
        "SELECT * FROM reading_passages WHERE exam_id = ? ORDER BY passage_index", (exam_id,)
    ).fetchall()

    reading_vocab = db.execute(
        "SELECT * FROM reading_vocabulary WHERE exam_id = ?", (exam_id,)
    ).fetchall()

    summary = db.execute(
        "SELECT * FROM analysis_summary WHERE exam_id = ?", (exam_id,)
    ).fetchone()

    return render_template(
        "result.html",
        exam=dict(exam),
        questions=[dict(q) for q in questions],
        vocabulary=[dict(v) for v in vocabulary],
        reading_passages=[dict(rp) for rp in reading_passages],
        reading_vocabulary=[dict(rv) for rv in reading_vocab],
        summary=dict(summary) if summary else None
    )

@app.route("/history")
def history():
    db = get_db()
    exams = db.execute(
        "SELECT e.*, s.total_questions, s.correct_count, s.wrong_count, s.score, s.weak_points "
        "FROM exams e LEFT JOIN analysis_summary s ON e.id = s.exam_id "
        "ORDER BY e.created_at DESC LIMIT 50"
    ).fetchall()
    return render_template("history.html", exams=[dict(e) for e in exams])

@app.route("/api/exams")
def api_exams():
    db = get_db()
    exams = db.execute(
        "SELECT e.*, s.total_questions, s.correct_count, s.wrong_count "
        "FROM exams e LEFT JOIN analysis_summary s ON e.id = s.exam_id "
        "ORDER BY e.created_at DESC LIMIT 50"
    ).fetchall()
    return jsonify([dict(e) for e in exams])

# ── Startup ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    PORT = CONFIG["port"]
    print(f"📝 英语试卷智能分析平台")
    print(f"   🌐 本地:  http://127.0.0.1:{PORT}")
    print(f"   🌍 网络:  http://{SERVER_IP}:{PORT}")
    print(f"   🔑 API:  {ARK_ENDPOINT}")
    print(f"   📄 支持多图上传 + 阅读主题分析 + 题型分类 + 高考高频词")
    app.run(host=CONFIG["host"], port=PORT, debug=CONFIG["debug"])
