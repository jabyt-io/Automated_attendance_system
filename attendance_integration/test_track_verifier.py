
import time

from attendance_integration.track_verifier import TrackVerifier


def test_five_matching_observations():

    verifier = TrackVerifier()

    results = []

    for _ in range(5):
        results.append(verifier.update(1, "4AL24CD037"))

    assert results[-1] == "4AL24CD037"

    print("PASS: Five matching observations verify a student.")


def test_separate_track_histories():

    verifier = TrackVerifier()

    for _ in range(4):
        verifier.update(1, "4AL24CD037")
        verifier.update(2, "4AL24CD038")

    result1 = verifier.update(1, "4AL24CD037")

    assert result1 == "4AL24CD037"
    assert 2 in verifier.histories
    assert len(verifier.histories[2]) == 4

    print("PASS: Different tracks maintain independent histories.")


def test_unknown_identity():

    verifier = TrackVerifier()

    for _ in range(4):
        verifier.update(1, "4AL24CD037")

    result = verifier.update(1, "Unknown")

    assert result is None
    assert 1 not in verifier.histories

    print("PASS: Unknown identities are rejected and history is reset.")


def test_reset_one_track():

    verifier = TrackVerifier()

    verifier.update(1, "4AL24CD037")
    verifier.update(2, "4AL24CD038")

    verifier.reset(1)

    assert 1 not in verifier.histories
    assert 2 in verifier.histories

    print("PASS: Resetting one track does not affect another.")


def test_stale_track_cleanup():

    verifier = TrackVerifier(stale_timeout=1.0)

    verifier.update(1, "4AL24CD037")
    verifier.update(2, "4AL24CD038")

    # Simulate tracks last being seen 2 seconds ago
    old_time = time.monotonic() - 2.0

    verifier.last_seen[1] = old_time
    verifier.last_seen[2] = old_time

    removed = verifier.cleanup_stale_tracks()

    assert 1 in removed
    assert 2 in removed
    assert len(verifier.histories) == 0

    print("PASS: Stale track histories are removed.")


def main():

    print("\n========== TRACK VERIFIER TESTS ==========\n")

    test_five_matching_observations()
    test_separate_track_histories()
    test_unknown_identity()
    test_reset_one_track()
    test_stale_track_cleanup()

    print("\nALL TRACK VERIFIER TESTS PASSED.")


if __name__ == "__main__":
    main()
