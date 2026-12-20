
import csv
from datetime import datetime
from pathlib import Path


STUDENTS = (
    "4AL24CD037",
    "4AL24CD038",
    "4AL24CD039",
    "4AL24CD040",
)


CLASS_PERIODS = (
    ("Class 1", "09:00", "09:50"),
    ("Class 2", "09:50", "10:40"),
    ("Class 3", "11:00", "11:50"),
    ("Class 4", "11:50", "12:40"),
    ("Class 5", "13:40", "14:30"),
    ("Class 6", "14:30", "15:20"),
    ("Class 7", "15:20", "16:20"),
)


CSV_HEADERS = [
    "USN",
    "Date",
    "Period",
    "Start_Time",
    "End_Time",
    "Marked_Time",
    "Status",
]


class AttendanceManager:

    def __init__(self, attendance_file=None):
        project_dir = Path(__file__).resolve().parent.parent

        self.attendance_file = (
            Path(attendance_file)
            if attendance_file
            else project_dir / "face_recognition" / "attendance.csv"
        )

        self.attendance_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not self.attendance_file.exists():
            with self.attendance_file.open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.writer(file)
                writer.writerow(CSV_HEADERS)

    @staticmethod
    def is_holiday(now=None):
        now = now or datetime.now()
        # Sunday (6) is a weekly holiday.
        return now.weekday() == 6

    def get_current_period(self, now=None):
        now = now or datetime.now()
        if self.is_holiday(now):
            return None

        current_time = now.strftime("%H:%M")

        for period_name, start, end in CLASS_PERIODS:
            if start <= current_time < end:
                return {
                    "name": period_name,
                    "start": start,
                    "end": end,
                }

        return None

    def attendance_exists(self, student_id, date, period_name):
        with self.attendance_file.open(
            "r", newline="", encoding="utf-8"
        ) as file:
            reader = csv.DictReader(file)

            return any(
                row["USN"] == student_id
                and row["Date"] == date
                and row["Period"] == period_name
                for row in reader
            )

    def mark_present(
        self,
        student_id,
        period,
        identity_verified=False,
        liveness_status="UNCERTAIN",
        now=None,
    ):
        now = now or datetime.now()

        if student_id not in STUDENTS:
            return "not_verified"

        if not identity_verified:
            return "not_verified"

        if liveness_status != "REAL":
            return "not_live_verified"

        if self.is_holiday(now):
            return "outside_period"

        if period not in CLASS_PERIODS:
            return "outside_period"

        period_name, start, end = period

        current_time = now.strftime("%H:%M")

        if not (start <= current_time < end):
            return "outside_period"

        date = now.strftime("%Y-%m-%d")

        if self.attendance_exists(student_id, date, period_name):
            return "already_marked"

        with self.attendance_file.open(
            "a", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)

            writer.writerow([
                student_id,
                date,
                period_name,
                start,
                end,
                now.strftime("%H:%M:%S"),
                "Present",
            ])

        return "marked"

    def finalize_period(self, period, present_students=None, now=None):
        now = now or datetime.now()
        present_students = set(present_students or [])

        if period not in CLASS_PERIODS:
            raise ValueError("Invalid class period.")

        period_name, start, end = period

        if now.strftime("%H:%M") < end:
            raise ValueError(
                "Cannot finalize attendance before the period ends."
            )

        date = now.strftime("%Y-%m-%d")
        absent_students = []

        with self.attendance_file.open(
            "a", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)

            for student_id in STUDENTS:

                if student_id in present_students:
                    continue

                if self.attendance_exists(
                    student_id, date, period_name
                ):
                    continue

                writer.writerow([
                    student_id,
                    date,
                    period_name,
                    start,
                    end,
                    now.strftime("%H:%M:%S"),
                    "Absent",
                ])

                absent_students.append(student_id)

        return absent_students