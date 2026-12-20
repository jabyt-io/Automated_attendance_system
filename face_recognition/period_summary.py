import csv
from datetime import datetime
import os

from student_config import STUDENTS


ATTENDANCE_FILE = "attendance.csv"

PERIOD_TIMES = {
    "Class 1": ("09:00", "09:50"),
    "Class 2": ("09:50", "10:40"),
    "Class 3": ("11:00", "11:50"),
    "Class 4": ("11:50", "12:40"),
    "Class 5": ("13:40", "14:30"),
    "Class 6": ("14:30", "15:20"),
    "Class 7": ("15:20", "16:20"),
}


def format_date_and_day(date_str):
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        return f"{date_str} ({dt.strftime('%A')})"
    except ValueError:
        return date_str


if not os.path.exists(ATTENDANCE_FILE):
    print("attendance.csv not found.")
    exit()



# READ DATA


records = []

with open(
    ATTENDANCE_FILE,
    "r",
    newline="",
    encoding="utf-8"
) as file:
    reader = csv.DictReader(file)
    for row in reader:
        records.append(row)



# DISPLAY


print()
print("==========================================================================")
print("                  PERIOD-WISE ATTENDANCE (DATE, DAY & TIME)")
print("==========================================================================")

for student_id, student_name in STUDENTS.items():
    print()
    print(f"{student_id} - {student_name}")
    print("-" * 74)

    student_records = [
        row
        for row in records
        if row["USN"] == student_id
    ]

    if len(student_records) == 0:
        print("No attendance records.")
        continue

    present_dates = []
    absent_dates = []

    for row in student_records:
        date_str = row.get("Date", "")
        period_name = row.get("Period", "")
        default_start, default_end = PERIOD_TIMES.get(period_name, ("--:--", "--:--"))
        start_time = row.get("Start_Time") or default_start
        end_time = row.get("End_Time") or default_end
        marked_time = row.get("Marked_Time") or "--:--:--"
        status = row.get("Status", "")

        date_label = format_date_and_day(date_str)
        print(
            f"{date_label:<22} | "
            f"{period_name} ({start_time}-{end_time}) | "
            f"Time: {marked_time} | "
            f"{status}"
        )

        if status == "Present":
            present_dates.append(f"{date_str} ({period_name})")
        elif status == "Absent":
            absent_dates.append(f"{date_str} ({period_name})")

    print(f"  Present on: {', '.join(present_dates) if present_dates else 'None'}")
    print(f"  Absent on : {', '.join(absent_dates) if absent_dates else 'None'}")
