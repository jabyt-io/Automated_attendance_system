"""FastAPI backend for the Automated Student Attendance System."""

from __future__ import annotations

from contextlib import asynccontextmanager
import csv
from datetime import datetime
import importlib.util
from pathlib import Path
import sys
import time

from fastapi import FastAPI, HTTPException, Query  # type: ignore[reportMissingImports]
from fastapi.middleware.cors import CORSMiddleware  # type: ignore[reportMissingImports]
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from attendance_integration.attendance_manager import (  # noqa: E402
    AttendanceManager,
    CLASS_PERIODS,
)
from attendance_integration.detector_manager import DetectorManager  # noqa: E402
from backend.pipeline_service import PipelineService  # noqa: E402


def _load_students() -> dict[str, str]:
    config_path = PROJECT_DIR / "face_recognition" / "student_config.py"
    spec = importlib.util.spec_from_file_location(
        "_attendance_student_config", config_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load student config from {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.STUDENTS)


STUDENTS = _load_students()

pipeline_service = PipelineService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    pipeline_service.stop()


app = FastAPI(
    title="Automated Student Attendance System API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PipelineStartRequest(BaseModel):
    detector: str = "mediapipe"
    test_mode: bool = False
    camera_index: int = 0


def _read_attendance_rows(attendance_file: Path) -> list[dict[str, str]]:
    if not attendance_file.exists():
        return []

    with attendance_file.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = []
        for row in reader:
            usn = (row.get("USN") or "").strip()
            rows.append(
                {
                    "USN": usn,
                    "Name": STUDENTS.get(usn, "Unknown"),
                    "Date": (row.get("Date") or "").strip(),
                    "Period": (row.get("Period") or "").strip(),
                    "Start_Time": (row.get("Start_Time") or "").strip(),
                    "End_Time": (row.get("End_Time") or "").strip(),
                    "Marked_Time": (row.get("Marked_Time") or "").strip(),
                    "Status": (row.get("Status") or "").strip(),
                }
            )
        return rows


@app.get("/")
def home():
    return {
        "message": "Attendance System Backend is running!",
        "pipeline_running": pipeline_service.get_status()["running"],
    }


@app.post("/login")
def login(username: str, password: str):
    if username == "admin" and password == "1234":
        return {
            "success": True,
            "message": "Login successful",
            "username": username,
        }

    return {
        "success": False,
        "message": "Invalid username or password",
    }


@app.get("/api/students")
def list_students():
    return {
        "total": len(STUDENTS),
        "students": [
            {"usn": usn, "name": name}
            for usn, name in STUDENTS.items()
        ],
    }


@app.get("/api/periods")
def list_periods():
    manager = AttendanceManager()
    current = manager.get_current_period()
    return {
        "current_period": current,
        "periods": [
            {"name": name, "start": start, "end": end}
            for name, start, end in CLASS_PERIODS
        ],
    }


@app.get("/api/attendance")
def get_attendance(
    date: str | None = Query(default=None),
    period: str | None = Query(default=None),
    usn: str | None = Query(default=None),
):
    manager = AttendanceManager()
    all_rows = _read_attendance_rows(manager.attendance_file)

    filtered_rows = all_rows
    if date:
        filtered_rows = [r for r in filtered_rows if r["Date"] == date]
    if period:
        filtered_rows = [r for r in filtered_rows if r["Period"] == period]
    if usn:
        filtered_rows = [r for r in filtered_rows if r["USN"] == usn]

    target_date = date or datetime.now().strftime("%Y-%m-%d")
    today_rows = [r for r in all_rows if r["Date"] == target_date]
    present_today_usns = {
        r["USN"] for r in today_rows if r["Status"] == "Present"
    }
    absent_today_usns = {
        r["USN"]
        for r in today_rows
        if r["Status"] == "Absent" and r["USN"] not in present_today_usns
    }

    total_students = len(STUDENTS)
    present_today = len(present_today_usns)
    absent_today = len(absent_today_usns)
    attendance_rate = (
        round((present_today / total_students) * 100, 1)
        if total_students > 0
        else 0.0
    )

    student_summary = []
    for student_usn, student_name in STUDENTS.items():
        student_rows = [r for r in filtered_rows if r["USN"] == student_usn]
        total_classes = len(student_rows)
        present_count = sum(1 for r in student_rows if r["Status"] == "Present")
        absent_count = sum(1 for r in student_rows if r["Status"] == "Absent")
        percentage = (
            round((present_count / total_classes) * 100, 1)
            if total_classes > 0
            else 0.0
        )
        student_summary.append(
            {
                "usn": student_usn,
                "name": student_name,
                "total_classes": total_classes,
                "present": present_count,
                "absent": absent_count,
                "percentage": percentage,
            }
        )

    available_dates = sorted({r["Date"] for r in all_rows if r["Date"]}, reverse=True)

    return {
        "summary": {
            "total_students": total_students,
            "present_today": present_today,
            "absent_today": absent_today,
            "attendance_rate": attendance_rate,
            "total_records": len(filtered_rows),
            "target_date": target_date,
        },
        "available_dates": available_dates,
        "student_summary": student_summary,
        "records": list(reversed(filtered_rows)),
    }


@app.get("/api/attendance/export")
def export_attendance_csv():
    manager = AttendanceManager()
    if not manager.attendance_file.exists():
        raise HTTPException(status_code=404, detail="attendance.csv not found.")
    return FileResponse(
        path=manager.attendance_file,
        media_type="text/csv",
        filename="attendance.csv",
    )


@app.get("/api/pipeline/status")
def pipeline_status():
    return {
        "available_detectors": list(DetectorManager.AVAILABLE_DETECTORS),
        **pipeline_service.get_status(),
    }


@app.post("/api/pipeline/start")
def pipeline_start(payload: PipelineStartRequest | None = None):
    req = payload or PipelineStartRequest()
    try:
        return pipeline_service.start(
            detector=req.detector,
            test_mode=req.test_mode,
            camera_index=req.camera_index,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/pipeline/stop")
def pipeline_stop():
    return pipeline_service.stop()


@app.get("/api/pipeline/video_feed")
def pipeline_video_feed():
    def frame_generator():
        while True:
            status = pipeline_service.get_status()
            if not status["running"] and not status["starting"]:
                break
            jpeg = pipeline_service.get_latest_jpeg()
            if jpeg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
            time.sleep(0.03)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
