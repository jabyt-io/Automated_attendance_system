import csv
from datetime import datetime
import os

from student_config import STUDENTS


# FILES

ATTENDANCE_FILE = "attendance.csv"
SUMMARY_FILE = "attendance_summary.csv"

PERIOD_TIMES = {
    "Class 1": ("09:00", "09:50"),
    "Class 2": ("09:50", "10:40"),
    "Class 3": ("11:00", "11:50"),
    "Class 4": ("11:50", "12:40"),
    "Class 5": ("13:40", "14:30"),
    "Class 6": ("14:30", "15:20"),
    "Class 7": ("15:20", "16:20"),
}


def format_date_short(date_str):
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        return f"{date_str} ({dt.strftime('%a')})"
    except ValueError:
        return date_str


# CHECK FILE

if not os.path.exists(ATTENDANCE_FILE):
    print("ERROR: attendance.csv was not found.")
    print("Run recognize_faces.py first.")
    input("\nPress Enter to exit...")
    exit()


# READ ATTENDANCE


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


# CALCULATE SUMMARY

summary = []

for student_id, student_name in STUDENTS.items():
    total_classes = 0
    present = 0
    absent = 0
    present_entries = []
    absent_entries = []

    for row in records:
        if row["USN"] != student_id:
            continue

        total_classes += 1
        period_name = row.get("Period", "")
        default_start, default_end = PERIOD_TIMES.get(period_name, ("--:--", "--:--"))
        start_time = row.get("Start_Time") or default_start
        end_time = row.get("End_Time") or default_end
        entry_label = f"{format_date_short(row.get('Date', ''))} {period_name} [{start_time}-{end_time}]"

        if row["Status"] == "Present":
            present += 1
            present_entries.append(entry_label)
        elif row["Status"] == "Absent":
            absent += 1
            absent_entries.append(entry_label)

    percentage = (present / total_classes) * 100 if total_classes > 0 else 0

    summary.append({
        "USN": student_id,
        "Name": student_name,
        "Total": total_classes,
        "Present": present,
        "Absent": absent,
        "Percentage": percentage,
        "Present_Dates": "; ".join(present_entries) if present_entries else "None",
        "Absent_Dates": "; ".join(absent_entries) if absent_entries else "None",
    })


# DISPLAY

print()
print("==========================================================================")
print("                          ATTENDANCE SUMMARY")
print("==========================================================================")

print(
    f"{'USN':<15}"
    f"{'Name':<20}"
    f"{'Total':<8}"
    f"{'Present':<9}"
    f"{'Absent':<8}"
    f"{'Percentage':<12}"
)

print("-" * 74)

for student in summary:
    print(
        f"{student['USN']:<15}"
        f"{student['Name']:<20}"
        f"{student['Total']:<8}"
        f"{student['Present']:<9}"
        f"{student['Absent']:<8}"
        f"{student['Percentage']:.2f}%"
    )

print()
print("==========================================================================")
print("                   DATE, DAY & PERIOD-TIME BREAKDOWN")
print("==========================================================================")

for student in summary:
    print(f"\n{student['USN']} - {student['Name']}")
    print(f"  Present: {student['Present_Dates']}")
    print(f"  Absent : {student['Absent_Dates']}")


# SAVE CSV

with open(
    SUMMARY_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.writer(file)

    writer.writerow([
        "USN",
        "Student Name",
        "Total Classes",
        "Present",
        "Absent",
        "Attendance Percentage",
        "Present Dates & Periods",
        "Absent Dates & Periods",
    ])

    for student in summary:
        writer.writerow([
            student["USN"],
            student["Name"],
            student["Total"],
            student["Present"],
            student["Absent"],
            f"{student['Percentage']:.2f}",
            student["Present_Dates"],
            student["Absent_Dates"],
        ])

print()
print("Summary saved as:", SUMMARY_FILE)
print()
