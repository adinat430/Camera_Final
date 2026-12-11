import json
import os
import subprocess
import threading
import time
from datetime import datetime, time as dt_time
from typing import Optional

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FFMPEG_PATH = os.path.join(BASE_DIR, "ffmpeg.exe")
CAMERAS_FILE = os.path.join(BASE_DIR, "cameras.json")
KEY_FILE = os.path.join(BASE_DIR, "gemini_key.txt")

CLIPS_DIR = r"C:\camera_clips"
ARCHIVE_DIR = r"C:\camera_archive"
os.makedirs(CLIPS_DIR, exist_ok=True)
os.makedirs(ARCHIVE_DIR, exist_ok=True)

WORK_START = dt_time(8, 0)
WORK_END = dt_time(20, 0)
SEGMENT_SECONDS = 7200


def get_saved_api_key() -> str:
    if os.path.exists(KEY_FILE):
        with open(KEY_FILE, "r", encoding="utf-8-sig") as f:
            val = f.read().strip().strip('"').strip("'")
            if val:
                return val
    for fname in (".env", ".env.txt"):
        env_path = os.path.join(BASE_DIR, fname)
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if "=" in line and "GEMINI_API_KEY" in line:
                        return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("GEMINI_API_KEY", "").strip()


def is_valid_gemini_key(k: str) -> bool:
    return bool((k.startswith("AIza") or k.startswith("AQ.")) and len(k) > 20 and k.isascii())


app = FastAPI(title="Видеоконтроль производства")


def load_cameras():
    if not os.path.exists(CAMERAS_FILE):
        default = [
            {
                "id": "cam_1",
                "name": "Производственная зона №1",
                "ip": "192.168.0.229",
                "user": "admin",
                "pass": "Nano123@@",
            }
        ]
        save_cameras(default)
        return default
    with open(CAMERAS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_cameras(cameras):
    with open(CAMERAS_FILE, "w", encoding="utf-8") as f:
        json.dump(cameras, f, ensure_ascii=False, indent=2)


def get_rtsp_url(cam: dict, sub_stream: bool = False) -> str:
    subtype = 1 if sub_stream else 0
    return f"rtsp://{cam['user']}:{cam['pass']}@{cam['ip']}:554/cam/realmonitor?channel=1&subtype={subtype}"


archive_status = {"running": False, "last_error": None, "current_folder": None}


def background_archiver():
    while True:
        now = datetime.now()
        if not (WORK_START <= now.time() < WORK_END):
            archive_status["running"] = False
            time.sleep(30)
            continue

        cameras = load_cameras()
        if not cameras:
            time.sleep(30)
            continue

        cam = cameras[0]
        rtsp_url = get_rtsp_url(cam, sub_stream=False)

        end_dt = now.replace(hour=WORK_END.hour, minute=WORK_END.minute, second=0, microsecond=0)
        seconds_left = int((end_dt - now).total_seconds())
        if seconds_left <= 5:
            time.sleep(10)
            continue

        today_folder = os.path.join(ARCHIVE_DIR, now.strftime("%Y-%m-%d"))
        os.makedirs(today_folder, exist_ok=True)
        output_pattern = os.path.join(today_folder, f"{cam['id']}_%Y-%m-%d_%H-%M-%S.mp4")

        cmd = [
            FFMPEG_PATH,
            "-hide_banner",
            "-loglevel", "error",
            "-rtsp_transport", "tcp",
            "-fflags", "+genpts",
            "-t", str(seconds_left),
            "-i", rtsp_url,
            "-c", "copy",
            "-f", "segment",
            "-segment_time", str(SEGMENT_SECONDS),
            "-segment_atclocktime", "1",
            "-reset_timestamps", "1",
            "-strftime", "1",
            output_pattern,
        ]

        archive_status["running"] = True
        archive_status["current_folder"] = today_folder
        proc = subprocess.run(cmd, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="ignore").strip()
            archive_status["last_error"] = err or "Переподключение к камере..."
        else:
            archive_status["last_error"] = None

        archive_status["running"] = False
        time.sleep(5)


threading.Thread(target=background_archiver, daemon=True).start()


def generate_live_frames(rtsp_url: str):
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.2)
                continue
            small = cv2.resize(frame, (854, 480))
            ok, buffer = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if not ok:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
            time.sleep(0.06)
    finally:
        cap.release()


@app.get("/api/live/{camera_id}")
def live_stream(camera_id: str):
    cameras = load_cameras()
    cam = next((c for c in cameras if c["id"] == camera_id), cameras[0] if cameras else None)
    if not cam:
        raise HTTPException(status_code=404, detail="Камера не найдена")
    rtsp_url = get_rtsp_url(cam, sub_stream=True)
    return StreamingResponse(
        generate_live_frames(rtsp_url),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


manual_state = {
    "process": None,
    "file_path": None,
    "file_name": None,
    "started_at_str": None,
    "started_ts": None,
    "camera_name": None,
}
lock = threading.Lock()


class StartRequest(BaseModel):
    camera_id: str = "cam_1"
    label: Optional[str] = ""


class CameraModel(BaseModel):
    name: str
    ip: str
    user: str = "admin"
    pass_word: str


class KeyModel(BaseModel):
    api_key: str


class TrimRequest(BaseModel):
    folder: str
    rel_path: str
    start_sec: float
    end_sec: float
    new_name: Optional[str] = ""


class AnalyzeRequest(BaseModel):
    folder: str
    rel_path: str
    prompt: Optional[str] = ""


@app.get("/api/key-status")
def api_key_status():
    return {"configured": is_valid_gemini_key(get_saved_api_key())}


@app.post("/api/key")
def api_save_key(data: KeyModel):
    k = data.api_key.strip()
    if not is_valid_gemini_key(k):
        raise HTTPException(status_code=400, detail="Ключ должен начинаться с AQ. или AIza и содержать только английские символы")
    with open(KEY_FILE, "w", encoding="utf-8") as f:
        f.write(k)
    return {"status": "ok"}


@app.get("/api/cameras")
def api_get_cameras():
    return load_cameras()


@app.post("/api/cameras")
def api_add_camera(cam: CameraModel):
    cameras = load_cameras()
    new_id = f"cam_{int(time.time())}"
    cameras.append({
        "id": new_id,
        "name": cam.name.strip() or f"Камера {cam.ip}",
        "ip": cam.ip.strip(),
        "user": cam.user.strip(),
        "pass": cam.pass_word.strip(),
    })
    save_cameras(cameras)
    return {"status": "ok", "cameras": cameras}


@app.delete("/api/cameras/{cam_id}")
def api_delete_camera(cam_id: str):
    cameras = [c for c in load_cameras() if c["id"] != cam_id]
    save_cameras(cameras)
    return {"status": "ok", "cameras": cameras}


@app.post("/api/start")
def start_recording(req: StartRequest):
    with lock:
        if manual_state["process"] is not None and manual_state["process"].poll() is None:
            raise HTTPException(status_code=400, detail="Запись уже идёт")

        cameras = load_cameras()
        cam = next((c for c in cameras if c["id"] == req.camera_id), cameras[0] if cameras else None)
        if not cam:
            raise HTTPException(status_code=404, detail="Камера не найдена")

        rtsp_url = get_rtsp_url(cam, sub_stream=False)

        now = datetime.now()
        timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
        safe_label = "".join(c for c in (req.label or "") if c.isalnum() or c in ("_", "-", " ")).strip().replace(" ", "_")
        prefix = f"{safe_label}_" if safe_label else "etap_"
        file_name = f"{prefix}{timestamp}.mp4"
        file_path = os.path.join(CLIPS_DIR, file_name)

        cmd = [
            FFMPEG_PATH,
            "-hide_banner",
            "-loglevel", "error",
            "-rtsp_transport", "tcp",
            "-fflags", "+genpts",
            "-i", rtsp_url,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
            "-c:a", "aac",
            "-movflags", "+faststart",
            file_path,
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(1.5)
        if proc.poll() is not None:
            err_msg = proc.stderr.read().decode("utf-8", errors="ignore").strip()
            raise HTTPException(
                status_code=500,
                detail=f"Нет подключения к {cam['ip']}: {err_msg or 'проверьте питание/Wi-Fi камеры'}",
            )

        manual_state["process"] = proc
        manual_state["file_path"] = file_path
        manual_state["file_name"] = file_name
        manual_state["started_at_str"] = now.strftime("%H:%M:%S")
        manual_state["started_ts"] = time.time()
        manual_state["camera_name"] = cam["name"]

    return {
        "status": "recording",
        "file": file_name,
        "started_at": manual_state["started_at_str"],
    }


@app.post("/api/stop")
def stop_recording():
    with lock:
        proc = manual_state["process"]
        file_path = manual_state["file_path"]
        file_name = manual_state["file_name"]
        started_ts = manual_state["started_ts"]

        if proc is None:
            raise HTTPException(status_code=400, detail="Активная запись не найдена")

        if proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.write(b"q\n")
                    proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
                proc.wait()

        elapsed_sec = int(time.time() - started_ts) if started_ts else 0
        manual_state.update({
            "process": None,
            "file_path": None,
            "file_name": None,
            "started_at_str": None,
            "started_ts": None,
            "camera_name": None,
        })

    if not file_path or not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        raise HTTPException(status_code=500, detail="Файл записи пуст или повреждён")

    return {
        "status": "stopped",
        "file": file_name,
        "duration_sec": elapsed_sec,
        "download_url": f"/api/files/clips/{file_name}?download=1",
    }


@app.get("/api/status")
def get_status():
    with lock:
        proc = manual_state["process"]
        is_recording = proc is not None and proc.poll() is None
        return {
            "is_recording": is_recording,
            "file": manual_state["file_name"] if is_recording else None,
            "started_at": manual_state["started_at_str"] if is_recording else None,
            "camera_name": manual_state["camera_name"] if is_recording else None,
            "elapsed_sec": int(time.time() - manual_state["started_ts"]) if is_recording and manual_state["started_ts"] else 0,
            "archive": archive_status,
        }


@app.get("/api/recordings")
def list_recordings():
    clips = []
    for fname in sorted(os.listdir(CLIPS_DIR), reverse=True):
        if fname.endswith(".mp4"):
            fpath = os.path.join(CLIPS_DIR, fname)
            st = os.stat(fpath)
            clips.append({
                "name": fname,
                "rel_path": fname,
                "folder": "clips",
                "size_mb": round(st.st_size / (1024 * 1024), 2),
                "created": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            })

    archives_by_day = {}
    for root, _, files in os.walk(ARCHIVE_DIR):
        for fname in sorted(files, reverse=True):
            if fname.endswith(".mp4"):
                fpath = os.path.join(root, fname)
                rel = os.path.relpath(fpath, ARCHIVE_DIR).replace("\\", "/")
                st = os.stat(fpath)
                day_str = os.path.basename(root) if root != ARCHIVE_DIR else datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d")
                item = {
                    "name": fname,
                    "rel_path": rel,
                    "folder": "archive",
                    "day": day_str,
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                    "created": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                }
                archives_by_day.setdefault(day_str, []).append(item)

    sorted_days = sorted(archives_by_day.keys(), reverse=True)
    for d in sorted_days:
        archives_by_day[d].sort(key=lambda x: x["created"], reverse=True)

    return {
        "clips": clips,
        "days": sorted_days,
        "archives_by_day": archives_by_day,
    }


def resolve_video_path(folder: str, rel_path: str) -> str:
    base = CLIPS_DIR if folder == "clips" else ARCHIVE_DIR
    full_path = os.path.abspath(os.path.join(base, rel_path))
    if not full_path.startswith(os.path.abspath(base)) or not os.path.exists(full_path):
        raise HTTPException(status_code=404, detail="Файл не найден")
    return full_path


def ensure_browser_playable(src_path: str) -> str:
    probe = subprocess.run(
        [FFMPEG_PATH, "-i", src_path],
        stderr=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    info = probe.stderr.decode("utf-8", errors="ignore")
    if "hevc" not in info.lower():
        return src_path

    cache_dir = os.path.join(BASE_DIR, "_web_cache")
    os.makedirs(cache_dir, exist_ok=True)
    safe_name = os.path.basename(src_path)
    cached_path = os.path.join(cache_dir, safe_name)

    if not os.path.exists(cached_path) or os.path.getmtime(cached_path) < os.path.getmtime(src_path):
        subprocess.run([
            FFMPEG_PATH, "-y",
            "-i", src_path,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
            "-c:a", "aac",
            "-movflags", "+faststart",
            cached_path,
        ], stderr=subprocess.PIPE)
    return cached_path if os.path.exists(cached_path) else src_path


@app.get("/api/files/{folder}/{rel_path:path}")
def serve_file(folder: str, rel_path: str, download: int = 0):
    full_path = resolve_video_path(folder, rel_path)
    filename = os.path.basename(full_path)
    if download == 1:
        return FileResponse(path=full_path, filename=filename, media_type="video/mp4")
    playable_path = ensure_browser_playable(full_path)
    return FileResponse(path=playable_path, media_type="video/mp4")


@app.get("/watch/{folder}/{rel_path:path}", response_class=HTMLResponse)
def watch_video(folder: str, rel_path: str):
    resolve_video_path(folder, rel_path)
    title = os.path.basename(rel_path)
    video_url = f"/api/files/{folder}/{rel_path}"
    dl_url = f"/api/files/{folder}/{rel_path}?download=1"
    return f"""
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <title>Просмотр: {title}</title>
    <style>
        body {{ margin: 0; background: #0f172a; color: white; font-family: Arial, sans-serif; display: flex; flex-direction: column; height: 100vh; }}
        .top {{ padding: 12px 20px; background: #1e293b; display: flex; justify-content: space-between; align-items: center; }}
        .btn {{ background: #16a34a; color: white; text-decoration: none; padding: 8px 16px; border-radius: 6px; font-weight: bold; }}
        .player-wrap {{ flex: 1; display: flex; align-items: center; justify-content: center; padding: 16px; }}
        video {{ max-width: 100%; max-height: 85vh; border-radius: 8px; background: black; }}
    </style>
</head>
<body>
    <div class="top">
        <div><b>Запись:</b> {title}</div>
        <a class="btn" href="{dl_url}">⬇ Скачать файл</a>
    </div>
    <div class="player-wrap">
        <video src="{video_url}" controls autoplay></video>
    </div>
</body>
</html>
"""


@app.post("/api/trim")
def trim_video(req: TrimRequest):
    if req.end_sec <= req.start_sec:
        raise HTTPException(status_code=400, detail="Время конца должно быть больше времени начала")

    src_path = resolve_video_path(req.folder, req.rel_path)
    duration = req.end_sec - req.start_sec

    base_name = os.path.splitext(os.path.basename(src_path))[0]
    custom = "".join(c for c in (req.new_name or "") if c.isalnum() or c in ("_", "-")).strip()
    out_name = f"{custom or base_name}_cut_{int(req.start_sec)}-{int(req.end_sec)}.mp4"
    out_path = os.path.join(CLIPS_DIR, out_name)

    cmd = [
        FFMPEG_PATH, "-y",
        "-ss", f"{req.start_sec:.2f}",
        "-i", src_path,
        "-t", f"{duration:.2f}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac",
        "-movflags", "+faststart",
        out_path,
    ]
    res = subprocess.run(cmd, stderr=subprocess.PIPE)
    if res.returncode != 0 or not os.path.exists(out_path):
        raise HTTPException(status_code=500, detail="Ошибка при обрезке видео")

    return {
        "status": "ok",
        "file": out_name,
        "download_url": f"/api/files/clips/{out_name}?download=1",
    }


@app.post("/api/analyze")
def analyze_video(req: AnalyzeRequest):
    clean_key = get_saved_api_key()
    if not is_valid_gemini_key(clean_key):
        raise HTTPException(
            status_code=400,
            detail="Ключ Gemini API не сохранён. Вставьте его во вкладке «5. Камеры и настройки».",
        )

    src_path = resolve_video_path(req.folder, req.rel_path)
    cap = cv2.VideoCapture(src_path)
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="Не удалось открыть видеофайл")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps

    max_frames = 12
    step_sec = max(1.5, duration_sec / max_frames)
    frames_data = []
    prev_gray = None
    cur_sec = 0.0

    while cur_sec < duration_sec and len(frames_data) < max_frames:
        cap.set(cv2.CAP_PROP_POS_MSEC, cur_sec * 1000)
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        motion_score = 0.0
        if prev_gray is not None:
            diff = cv2.absdiff(prev_gray, gray)
            motion_score = float(diff.mean())
        prev_gray = gray

        small = cv2.resize(frame, (640, 360))
        _, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])

        mins, secs = divmod(int(cur_sec), 60)
        frames_data.append({
            "time_str": f"{mins:02d}:{secs:02d}",
            "motion": round(motion_score, 2),
            "jpeg_bytes": buf.tobytes(),
        })
        cur_sec += step_sec

    cap.release()

    if not frames_data:
        raise HTTPException(status_code=500, detail="Не удалось извлечь кадры из видео")

    try:
        client = genai.Client(api_key=clean_key)
        contents = [
            "Ты ИИ-контролёр производственной и медицинской зоны. Проанализируй кадры с камеры видеонаблюдения. "
            "Опиши по таймкодам: 1) Где зафиксировано движение и кто находится в кадре; "
            "2) Какие конкретно действия выполняют сотрудники/медики; "
            "3) Есть ли простои или нарушения. Пиши кратко, структурированно и понятно для руководителя.\n"
            + (f"Дополнительный фокус от пользователя: {req.prompt}" if req.prompt else "")
        ]

        for item in frames_data:
            contents.append(f"Кадр на таймкоде {item['time_str']} (индекс движения: {item['motion']}):")
            contents.append(types.Part.from_bytes(data=item["jpeg_bytes"], mime_type="image/jpeg"))

        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=contents,
        )
        return {
            "status": "ok",
            "report": response.text,
            "frames_analyzed": len(frames_data),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка ИИ-агента Gemini: {str(e)}")


@app.get("/", response_class=HTMLResponse)
def index():
    return """
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Видеоконтроль производства</title>
    <style>
        * { box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; margin: 0; background: #f0f2f5; color: #1f2937; }
        header { background: #1e293b; color: white; padding: 14px 24px; display: flex; justify-content: space-between; align-items: center; }
        header h1 { margin: 0; font-size: 18px; }
        .badge { font-size: 13px; padding: 4px 10px; border-radius: 20px; background: #334155; }
        .badge.ok { background: #059669; }
        .badge.warn { background: #d97706; }

        .tabs { display: flex; background: white; border-bottom: 1px solid #e5e7eb; padding: 0 24px; gap: 8px; }
        .tab { padding: 14px 18px; cursor: pointer; font-weight: 600; color: #6b7280; border-bottom: 3px solid transparent; }
        .tab.active { color: #2563eb; border-bottom-color: #2563eb; }

        .container { max-width: 1050px; margin: 24px auto; padding: 0 16px; }
        .panel { display: none; }
        .panel.active { display: block; }

        .card { background: white; border-radius: 12px; padding: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 20px; }
        .card h2 { margin-top: 0; font-size: 18px; }

        .row { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-bottom: 14px; }
        input, select { padding: 10px 12px; border: 1px solid #d1d5db; border-radius: 8px; font-size: 14px; }
        button { padding: 10px 18px; border: none; border-radius: 8px; font-size: 15px; font-weight: 600; cursor: pointer; color: white; background: #2563eb; }
        button:disabled { background: #9ca3af; cursor: not-allowed; }
        .btn-start { background: #16a34a; font-size: 18px; padding: 14px 32px; }
        .btn-stop { background: #dc2626; font-size: 18px; padding: 14px 32px; }
        .btn-sec { background: #4b5563; font-size: 13px; padding: 7px 12px; }
        .btn-watch { background: #0284c7; font-size: 13px; padding: 7px 12px; }
        .btn-ai { background: #7c3aed; }

        .timer-box { text-align: center; padding: 20px; background: #f8fafc; border-radius: 10px; margin: 16px 0; }
        .timer { font-size: 38px; font-weight: 700; font-variant-numeric: tabular-nums; margin: 8px 0; }

        .day-pills { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }
        .day-pill { padding: 8px 14px; border-radius: 20px; background: #e5e7eb; color: #374151; font-weight: 600; cursor: pointer; font-size: 14px; border: none; }
        .day-pill.active { background: #2563eb; color: white; }

        table { width: 100%; border-collapse: collapse; font-size: 14px; }
        th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid #e5e7eb; }
        th { color: #6b7280; font-weight: 600; }
        .video-link { color: #2563eb; font-weight: 600; text-decoration: none; }
        .video-link:hover { text-decoration: underline; }

        video { width: 100%; max-height: 440px; background: black; border-radius: 8px; }
        .live-img { width: 100%; max-height: 440px; object-fit: contain; background: #0f172a; border-radius: 8px; display: none; margin-top: 12px; }
        .ai-report { white-space: pre-wrap; background: #f5f3ff; border-left: 4px solid #7c3aed; padding: 16px; border-radius: 8px; line-height: 1.5; margin-top: 14px; }

        .modal-overlay { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.5); align-items: center; justify-content: center; z-index: 999; }
        .modal-box { background: white; padding: 24px; border-radius: 12px; max-width: 380px; width: 90%; text-align: center; }
    </style>
</head>
<body>

<header>
    <h1>Видеофиксация и контроль зоны</h1>
    <div id="archiveBadge" class="badge">Проверка автозаписи 08:00–20:00...</div>
</header>

<div class="tabs">
    <div class="tab active" onclick="switchTab('record', this)">1. Эфир и запись этапа</div>
    <div class="tab" onclick="switchTab('archive', this)">2. Архив по дням </div>
    <div class="tab" onclick="switchTab('editor', this)">3. Редактор (Обрезка)</div>
    <div class="tab" onclick="switchTab('ai', this)">4. ИИ-Агент (Контроль)</div>
    <div class="tab" onclick="switchTab('cameras', this)">5. Камеры и настройки</div>
</div>

<div class="container">

    <div id="tab-record" class="panel active">
        <div class="card">
            <div class="row" style="justify-content: space-between; margin-bottom: 8px;">
                <h2 style="margin:0;">Камера в реальном времени и запись этапа</h2>
                <button id="btnLiveToggle" class="btn-watch" onclick="toggleLive()">📹 Включить прямой эфир</button>
            </div>
            <img id="liveStreamImg" class="live-img" alt="Прямой эфир с камеры" />

            <div class="row" style="margin-top: 16px;">
                <select id="recCameraSelect" onchange="updateLiveIfActive()"></select>
                <input type="text" id="recLabel" placeholder="Название этапа (необязательно)" style="flex:1; min-width: 200px;">
            </div>
            <div class="timer-box">
                <div id="recStatus" style="font-weight:600; font-size:16px;">⚪ Ожидание запуска</div>
                <div id="recTimer" class="timer">00:00:00</div>
                <button id="btnStart" class="btn-start" onclick="startRec()">▶ СТАРТ</button>
                <button id="btnStop" class="btn-stop" onclick="stopRec()" disabled>⏹ СТОП</button>
            </div>
        </div>

        <div class="card">
            <div class="row" style="justify-content: space-between;">
                <h2 style="margin:0;">Сохранённые записи этапов (нажмите для просмотра в новом окне)</h2>
                <button class="btn-sec" onclick="loadRecordings()">Обновить список</button>
            </div>
            <table>
                <thead><tr><th>Файл</th><th>Дата и время</th><th>Размер</th><th>Действия</th></tr></thead>
                <tbody id="clipsTable"></tbody>
            </table>
        </div>
    </div>

    <div id="tab-archive" class="panel">
        <div class="card">
            <div class="row" style="justify-content: space-between;">
                <h2 style="margin:0;">Архив записей по дням </h2>
                <button class="btn-sec" onclick="loadRecordings()">Обновить</button>
            </div>
            <p style="color:#4b5563; font-size:14px;">Выберите дату, чтобы посмотреть или скачать 2-часовые записи за этот день:</p>
            <div id="dayPills" class="day-pills"></div>
            <table>
                <thead><tr><th>Файл архива </th><th>Время создания</th><th>Размер</th><th>Действия</th></tr></thead>
                <tbody id="archiveDayTable"></tbody>
            </table>
        </div>
    </div>

    <div id="tab-editor" class="panel">
        <div class="card">
            <h2>Удобная обрезка видеозаписи</h2>
            <div class="row">
                <select id="editorVideoSelect" style="flex:1;" onchange="loadVideoInEditor()"></select>
            </div>
            <div id="editorLoading" style="display:none; color:#2563eb; margin-bottom:8px; font-weight:600;">⏳ Подготовка видео для просмотра (1–3 сек)...</div>
            <video id="editorPlayer" controls></video>
            <div class="row" style="margin-top: 14px;">
                <button class="btn-sec" onclick="setTrimPoint('start')">📍 Взять текущее время как НАЧАЛО</button>
                <input type="number" id="trimStart" step="0.5" value="0" style="width:90px;"> сек.
                <button class="btn-sec" onclick="setTrimPoint('end')">📍 Взять текущее время как КОНЕЦ</button>
                <input type="number" id="trimEnd" step="0.5" value="10" style="width:90px;"> сек.
            </div>
            <div class="row">
                <input type="text" id="trimNewName" placeholder="Имя нового фрагмента (необязательно)" style="flex:1;">
                <button onclick="cutVideo()">✂️ Вырезать и сохранить</button>
            </div>
            <div id="trimResult"></div>
        </div>
    </div>

    <div id="tab-ai" class="panel">
        <div class="card">
            <h2>ИИ-агент: анализ действий и движения на записи</h2>
            <div id="keyBanner" style="margin-bottom:14px; padding:12px; background:#fef3c7; border-radius:8px; display:none;">
                <b>Ключ Gemini API не задан.</b> Вставьте ключ (начинается на <code>AQ.</code> или <code>AIza</code>) и нажмите «Сохранить»:
                <div class="row" style="margin-top:8px; margin-bottom:0;">
                    <input type="password" id="quickApiKey" placeholder="AQ...." style="flex:1;">
                    <button onclick="saveApiKey('quickApiKey')">Сохранить ключ</button>
                </div>
            </div>
            <p style="color:#4b5563; font-size:14px;">ИИ просмотрит ключевые моменты записи, определит движение, кто находится в зоне и какие действия выполняет.</p>
            <div class="row">
                <select id="aiVideoSelect" style="flex:1;"></select>
            </div>
            <div class="row">
                <input type="text" id="aiPrompt" placeholder="На что обратить внимание? (например: соблюдение стерильности, сборка)" style="flex:1;">
                <button id="btnAnalyze" class="btn-ai" onclick="runAiAnalysis()">🤖 Запустить ИИ-анализ</button>
            </div>
            <div id="aiOutput"></div>
        </div>
    </div>

    <div id="tab-cameras" class="panel">
        <div class="card">
            <h2>Ключ Gemini API для ИИ-анализа</h2>
            <div id="keyStatusText" style="margin-bottom:10px; font-size:14px;"></div>
            <div class="row">
                <input type="password" id="settingsApiKey" placeholder="Вставьте ключ AQ.... или AIza..." style="flex:1;">
                <button onclick="saveApiKey('settingsApiKey')">Сохранить ключ</button>
            </div>
        </div>

        <div class="card">
            <h2>Добавить новую IP-камеру Imou</h2>
            <div class="row">
                <input type="text" id="camName" placeholder="Название (например: Цех 2)">
                <input type="text" id="camIp" placeholder="IP адрес (192.168.0.230)">
                <input type="text" id="camUser" value="admin" placeholder="Логин">
                <input type="text" id="camPass" placeholder="Пароль (Safety Code)">
                <button onclick="addCamera()">+ Добавить</button>
            </div>
            <table>
                <thead><tr><th>Название</th><th>IP адрес</th><th>Логин</th><th>Удалить</th></tr></thead>
                <tbody id="camerasTable"></tbody>
            </table>
        </div>
    </div>

</div>

<div id="downloadModal" class="modal-overlay">
    <div class="modal-box">
        <h3>✅ Запись завершена</h3>
        <p id="modalInfo" style="color:#4b5563;"></p>
        <div class="row" style="justify-content:center;">
            <button style="background:#16a34a;" onclick="confirmDownload()">⬇ Скачать сейчас</button>
            <button class="btn-sec" onclick="closeModal()">Закрыть</button>
        </div>
    </div>
</div>

<script>
let timerInt = null;
let elapsed = 0;
let modalUrl = "";
let modalName = "";
let allVideos = [];
let archivesByDay = {};
let selectedDay = "";
let isLiveOn = false;

function switchTab(name, el) {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    el.classList.add('active');
    document.getElementById('tab-' + name).classList.add('active');
}

async function checkKeyStatus() {
    const res = await fetch('/api/key-status');
    const data = await res.json();
    const banner = document.getElementById('keyBanner');
    const statusText = document.getElementById('keyStatusText');
    if (data.configured) {
        banner.style.display = 'none';
        statusText.innerHTML = '<span style="color:#059669; font-weight:600;">✅ Ключ Gemini API сохранён и готов к работе</span>';
    } else {
        banner.style.display = 'block';
        statusText.innerHTML = '<span style="color:#dc2626; font-weight:600;">⚠️ Ключ не задан</span>';
    }
}

async function saveApiKey(inputId) {
    const val = document.getElementById(inputId).value;
    const res = await fetch('/api/key', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({api_key: val})
    });
    const data = await res.json();
    if (res.ok) {
        document.getElementById(inputId).value = '';
        await checkKeyStatus();
        alert('Ключ сохранён!');
    } else {
        alert('Ошибка: ' + data.detail);
    }
}

function toggleLive() {
    const img = document.getElementById('liveStreamImg');
    const btn = document.getElementById('btnLiveToggle');
    const camId = document.getElementById('recCameraSelect').value || 'cam_1';
    if (!isLiveOn) {
        img.src = `/api/live/${camId}?t=${Date.now()}`;
        img.style.display = 'block';
        btn.innerText = '⏹ Выключить прямой эфир';
        btn.style.background = '#dc2626';
        isLiveOn = true;
    } else {
        img.src = '';
        img.style.display = 'none';
        btn.innerText = '📹 Включить прямой эфир';
        btn.style.background = '#0284c7';
        isLiveOn = false;
    }
}

function updateLiveIfActive() {
    if (isLiveOn) {
        const img = document.getElementById('liveStreamImg');
        const camId = document.getElementById('recCameraSelect').value || 'cam_1';
        img.src = `/api/live/${camId}?t=${Date.now()}`;
    }
}

function fmtTime(sec) {
    const h = String(Math.floor(sec / 3600)).padStart(2, '0');
    const m = String(Math.floor((sec % 3600) / 60)).padStart(2, '0');
    const s = String(Math.floor(sec % 60)).padStart(2, '0');
    return `${h}:${m}:${s}`;
}

function startTimer(startSec) {
    clearInterval(timerInt);
    elapsed = startSec;
    document.getElementById('recTimer').innerText = fmtTime(elapsed);
    timerInt = setInterval(() => {
        elapsed++;
        document.getElementById('recTimer').innerText = fmtTime(elapsed);
    }, 1000);
}

function stopTimer() {
    clearInterval(timerInt);
    timerInt = null;
}

async function pollStatus() {
    const res = await fetch('/api/status');
    const data = await res.json();

    const badge = document.getElementById('archiveBadge');
    if (data.archive.running) {
        badge.className = 'badge ok';
        badge.innerText = '● Автоархив 08:00–20:00 активен';
    } else if (data.archive.last_error) {
        badge.className = 'badge warn';
        badge.innerText = '⚠ Ошибка автоархива: ' + data.archive.last_error;
    } else {
        badge.className = 'badge';
        badge.innerText = 'Автоархив: режим ожидания (08:00–20:00)';
    }

    const st = document.getElementById('recStatus');
    const bStart = document.getElementById('btnStart');
    const bStop = document.getElementById('btnStop');

    if (data.is_recording) {
        st.innerText = `🔴 Идёт запись (${data.camera_name}) — начало в ${data.started_at}`;
        st.style.color = '#dc2626';
        bStart.disabled = true;
        bStop.disabled = false;
        if (!timerInt) startTimer(data.elapsed_sec);
    } else {
        st.innerText = '⚪ Ожидание запуска';
        st.style.color = '#1f2937';
        bStart.disabled = false;
        bStop.disabled = true;
        stopTimer();
    }
}

async function startRec() {
    const camId = document.getElementById('recCameraSelect').value;
    const label = document.getElementById('recLabel').value;
    document.getElementById('recStatus').innerText = '⏳ Подключение к камере...';
    const res = await fetch('/api/start', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({camera_id: camId, label: label})
    });
    const data = await res.json();
    if (!res.ok) alert('Ошибка: ' + data.detail);
    await pollStatus();
}

async function stopRec() {
    stopTimer();
    document.getElementById('recStatus').innerText = '⏳ Сохранение файла...';
    const res = await fetch('/api/stop', {method: 'POST'});
    const data = await res.json();
    await pollStatus();
    await loadRecordings();
    if (res.ok) {
        modalUrl = data.download_url;
        modalName = data.file;
        document.getElementById('modalInfo').innerHTML = `Файл: <b>${data.file}</b><br>Длительность: <b>${fmtTime(data.duration_sec)}</b>`;
        document.getElementById('downloadModal').style.display = 'flex';
    } else {
        alert('Ошибка: ' + data.detail);
    }
}

function confirmDownload() {
    const a = document.createElement('a');
    a.href = modalUrl;
    a.download = modalName;
    a.click();
    closeModal();
}
function closeModal() { document.getElementById('downloadModal').style.display = 'none'; }

async function loadCameras() {
    const res = await fetch('/api/cameras');
    const cams = await res.json();
    const sel = document.getElementById('recCameraSelect');
    const tbl = document.getElementById('camerasTable');
    sel.innerHTML = '';
    tbl.innerHTML = '';
    cams.forEach(c => {
        sel.innerHTML += `<option value="${c.id}">${c.name} (${c.ip})</option>`;
        tbl.innerHTML += `<tr><td>${c.name}</td><td>${c.ip}</td><td>${c.user}</td><td><button class="btn-sec" onclick="delCamera('${c.id}')">Удалить</button></td></tr>`;
    });
}

async function addCamera() {
    const body = {
        name: document.getElementById('camName').value,
        ip: document.getElementById('camIp').value,
        user: document.getElementById('camUser').value,
        pass_word: document.getElementById('camPass').value
    };
    await fetch('/api/cameras', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    await loadCameras();
}

async function delCamera(id) {
    await fetch('/api/cameras/' + id, {method: 'DELETE'});
    await loadCameras();
}

function renderDayArchive(day) {
    selectedDay = day;
    document.querySelectorAll('.day-pill').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.day === day);
    });
    const tbl = document.getElementById('archiveDayTable');
    tbl.innerHTML = '';
    const list = archivesByDay[day] || [];
    if (list.length === 0) {
        tbl.innerHTML = '<tr><td colspan="4">За этот день записей пока нет</td></tr>';
        return;
    }
    list.forEach(f => {
        tbl.innerHTML += `<tr>
            <td><a class="video-link" href="/watch/archive/${f.rel_path}" target="_blank">🎬 ${f.name}</a></td>
            <td>${f.created}</td>
            <td>${f.size_mb} МБ</td>
            <td>
                <a href="/watch/archive/${f.rel_path}" target="_blank"><button class="btn-watch">👁 Смотреть</button></a>
                <a href="/api/files/archive/${f.rel_path}?download=1"><button class="btn-sec">⬇ Скачать</button></a>
                <button class="btn-sec" onclick="openInEditor('archive','${f.rel_path}')">✂️ Обрезать</button>
            </td></tr>`;
    });
}

async function loadRecordings() {
    const res = await fetch('/api/recordings');
    const data = await res.json();
    const clipsTbl = document.getElementById('clipsTable');
    const edSel = document.getElementById('editorVideoSelect');
    const aiSel = document.getElementById('aiVideoSelect');
    const pillsDiv = document.getElementById('dayPills');

    clipsTbl.innerHTML = '';
    edSel.innerHTML = '';
    aiSel.innerHTML = '';
    pillsDiv.innerHTML = '';
    allVideos = [];
    archivesByDay = data.archives_by_day || {};

    data.clips.forEach(f => {
        allVideos.push(f);
        clipsTbl.innerHTML += `<tr>
            <td><a class="video-link" href="/watch/clips/${f.rel_path}" target="_blank">🎬 ${f.name}</a></td>
            <td>${f.created}</td>
            <td>${f.size_mb} МБ</td>
            <td>
                <a href="/watch/clips/${f.rel_path}" target="_blank"><button class="btn-watch">👁 Смотреть</button></a>
                <a href="/api/files/clips/${f.rel_path}?download=1"><button class="btn-sec">⬇ Скачать</button></a>
                <button class="btn-sec" onclick="openInEditor('clips','${f.rel_path}')">✂️ Обрезать</button>
            </td></tr>`;
    });

    const days = data.days || [];
    days.forEach(day => {
        const count = (archivesByDay[day] || []).length;
        pillsDiv.innerHTML += `<button class="day-pill" data-day="${day}" onclick="renderDayArchive('${day}')">📅 ${day} (${count})</button>`;
        (archivesByDay[day] || []).forEach(f => allVideos.push(f));
    });

    if (days.length > 0) {
        const dayToOpen = days.includes(selectedDay) ? selectedDay : days[0];
        renderDayArchive(dayToOpen);
    } else {
        document.getElementById('archiveDayTable').innerHTML = '<tr><td colspan="4">Архивных записей пока нет</td></tr>';
    }

    allVideos.forEach((v, idx) => {
        const label = `[${v.folder === 'clips' ? 'Этап' : 'Архив ' + (v.day || '')}] ${v.name}`;
        edSel.innerHTML += `<option value="${idx}">${label}</option>`;
        aiSel.innerHTML += `<option value="${idx}">${label}</option>`;
    });
    loadVideoInEditor();
}

function openInEditor(folder, relPath) {
    const idx = allVideos.findIndex(v => v.folder === folder && v.rel_path === relPath);
    if (idx >= 0) {
        document.getElementById('editorVideoSelect').value = idx;
        loadVideoInEditor();
        document.querySelectorAll('.tab')[2].click();
    }
}

function loadVideoInEditor() {
    const idx = document.getElementById('editorVideoSelect').value;
    const v = allVideos[idx];
    if (!v) return;
    const player = document.getElementById('editorPlayer');
    const loader = document.getElementById('editorLoading');
    loader.style.display = 'block';
    player.onloadeddata = () => { loader.style.display = 'none'; };
    player.src = `/api/files/${v.folder}/${v.rel_path}`;
}

function setTrimPoint(type) {
    const player = document.getElementById('editorPlayer');
    if (type === 'start') document.getElementById('trimStart').value = player.currentTime.toFixed(1);
    if (type === 'end') document.getElementById('trimEnd').value = player.currentTime.toFixed(1);
}

async function cutVideo() {
    const idx = document.getElementById('editorVideoSelect').value;
    const v = allVideos[idx];
    if (!v) return;
    const resDiv = document.getElementById('trimResult');
    resDiv.innerHTML = '⏳ Нарезка видео...';
    const res = await fetch('/api/trim', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            folder: v.folder,
            rel_path: v.rel_path,
            start_sec: parseFloat(document.getElementById('trimStart').value),
            end_sec: parseFloat(document.getElementById('trimEnd').value),
            new_name: document.getElementById('trimNewName').value
        })
    });
    const data = await res.json();
    if (res.ok) {
        resDiv.innerHTML = `✅ Готово! <a href="${data.download_url}"><b>Скачать ${data.file}</b></a>`;
        await loadRecordings();
    } else {
        resDiv.innerHTML = `❌ Ошибка: ${data.detail}`;
    }
}

async function runAiAnalysis() {
    const idx = document.getElementById('aiVideoSelect').value;
    const v = allVideos[idx];
    if (!v) return;
    const btn = document.getElementById('btnAnalyze');
    const out = document.getElementById('aiOutput');
    btn.disabled = true;
    out.innerHTML = '<div class="ai-report">⏳ ИИ-агент анализирует кадры и движение на записи (5–15 сек)...</div>';

    const res = await fetch('/api/analyze', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            folder: v.folder,
            rel_path: v.rel_path,
            prompt: document.getElementById('aiPrompt').value
        })
    });
    const data = await res.json();
    btn.disabled = false;
    if (res.ok) {
        out.innerHTML = `<div class="ai-report"><b>Отчёт ИИ-агента (проанализировано кадров: ${data.frames_analyzed}):</b>\n\n${data.report}</div>`;
    } else {
        out.innerHTML = `<div class="ai-report" style="border-color:#dc2626;">❌ ${data.detail}</div>`;
        await checkKeyStatus();
    }
}

checkKeyStatus();
loadCameras();
loadRecordings();
pollStatus();
setInterval(pollStatus, 5000);
</script>
</body>
</html>
"""