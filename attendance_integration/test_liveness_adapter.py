from attendance_integration.liveness_adapter import (
    TrackLivenessAdapter,
    LivenessVote
)


def main():

    adapter = TrackLivenessAdapter()

    try:
        adapter.votes[1] = LivenessVote()
        adapter.votes[2] = LivenessVote()

        adapter.track_students[1] = "4AL24CD037"
        adapter.track_students[2] = "4AL24CD038"

        assert adapter.votes[1] is not adapter.votes[2]

        print("PASS: Independent voting histories created.")

        adapter.reset_track(1)

        assert 1 not in adapter.votes
        assert 2 in adapter.votes
        assert adapter.track_students[2] == "4AL24CD038"

        print("PASS: Resetting track 1 preserves track 2.")
        print("ALL LIVENESS ADAPTER TESTS PASSED.")

    finally:
        adapter.close()


if __name__ == "__main__":
    main()