
import csv
import tempfile
from datetime import datetime
from pathlib import Path

from attendance_integration.attendance_manager import (
    AttendanceManager,
    CLASS_PERIODS,
    STUDENTS,
)


def run_tests():
    with tempfile.TemporaryDirectory() as temp_dir:
        test_csv = Path(temp_dir) / "test_attendance.csv"
        manager = AttendanceManager(attendance_file=test_csv)

        # Test 1: CSV header creation
        with test_csv.open(
            "r", newline="", encoding="utf-8"
        ) as file:
            headers = next(csv.reader(file))

        assert headers == [
            "USN", "Date", "Period", "Start_Time",
            "End_Time", "Marked_Time", "Status"
        ]
        print("PASS: CSV file and headers created.")

        # Test 2: Current period detection
        now = datetime(2026, 12, 9, 9, 15)
        period = manager.get_current_period(now)

        assert period["name"] == "Class 1"
        print("PASS: Current class period detected.")

        break_time = datetime(2026, 12, 9, 10, 45)
        assert manager.get_current_period(break_time) is None
        print("PASS: Break time correctly excluded.")

        # Test 3: Reject unverified identity
        result = manager.mark_present(
            "4AL24CD038",
            CLASS_PERIODS[0],
            identity_verified=False,
            liveness_status="REAL",
            now=now,
        )

        assert result == "not_verified"
        print("PASS: Unverified identity rejected.")

        # Test 4: Reject uncertain liveness
        result = manager.mark_present(
            "4AL24CD038",
            CLASS_PERIODS[0],
            identity_verified=True,
            liveness_status="UNCERTAIN",
            now=now,
        )

        assert result == "not_live_verified"
        print("PASS: Uncertain liveness rejected.")

        # Test 5: Mark verified student Present
        result = manager.mark_present(
            "4AL24CD038",
            CLASS_PERIODS[0],
            identity_verified=True,
            liveness_status="REAL",
            now=now,
        )

        assert result == "marked"
        print("PASS: Verified student marked Present.")

        # Test 6: Prevent duplicate attendance
        result = manager.mark_present(
            "4AL24CD038",
            CLASS_PERIODS[0],
            identity_verified=True,
            liveness_status="REAL",
            now=now,
        )

        assert result == "already_marked"
        print("PASS: Duplicate attendance prevented.")

        # Test 7: Do not finalize before period ends
        try:
            manager.finalize_period(
                CLASS_PERIODS[0],
                present_students={"4AL24CD038"},
                now=datetime(2026, 12, 9, 9, 30),
            )
            raise AssertionError("Early finalization was allowed.")
        except ValueError:
            print("PASS: Early absence finalization rejected.")

        # Test 8: Mark remaining students Absent after period ends
        absent = manager.finalize_period(
            CLASS_PERIODS[0],
            present_students={"4AL24CD038"},
            now=datetime(2026, 12, 9, 9, 51),
        )

        expected_absent = [
            student for student in STUDENTS
            if student != "4AL24CD038"
        ]

        assert set(absent) == set(expected_absent)
        print("PASS: Remaining students marked Absent.")

        # Test 9: Prevent duplicate absence records
        absent_again = manager.finalize_period(
            CLASS_PERIODS[0],
            present_students={"4AL24CD038"},
            now=datetime(2026, 12, 9, 9, 52),
        )

        assert absent_again == []
        print("PASS: Duplicate absence records prevented.")

        # Test 10: Verify final CSV records
        with test_csv.open(
            "r", newline="", encoding="utf-8"
        ) as file:
            rows = list(csv.DictReader(file))

        assert len(rows) == 4

        present_rows = [
            row for row in rows if row["Status"] == "Present"
        ]
        absent_rows = [
            row for row in rows if row["Status"] == "Absent"
        ]

        assert len(present_rows) == 1
        assert len(absent_rows) == 3

        print("PASS: Final CSV records verified.")

    print("\nALL ATTENDANCE MANAGER TESTS PASSED.")


if __name__ == "__main__":
    run_tests()