
from collections import deque, Counter
import time


class TrackVerifier:

    def __init__(
        self,
        required_matches=5,
        window_size=7,
        stale_timeout=2.0
    ):

        self.required_matches = required_matches
        self.window_size = window_size
        self.stale_timeout = stale_timeout

        # Separate recognition history for each track ID
        self.histories = {}

        # Last time each track was observed
        self.last_seen = {}

    # ==========================================
    # 1. UPDATE TRACK HISTORY
    # ==========================================

    def update(self, track_id, student_id):

        if track_id is None:
            return None

        current_time = time.monotonic()

        self.last_seen[track_id] = current_time

        # Unknown identities must not be verified
        if student_id is None or student_id == "Unknown":
            self.reset(track_id)
            self.last_seen[track_id] = current_time
            return None

        # Create a history for a new track
        if track_id not in self.histories:

            self.histories[track_id] = deque(
                maxlen=self.window_size
            )

        history = self.histories[track_id]

        # Store the recognized student ID
        history.append(student_id)

        # Count matching identities
        counts = Counter(history)

        best_id, match_count = counts.most_common(1)[0]

        # Require sufficient matching observations
        if match_count >= self.required_matches:

            return best_id

        return None

    # ==========================================
    # 2. RESET ONE TRACK
    # ==========================================

    def reset(self, track_id):

        self.histories.pop(track_id, None)

        self.last_seen.pop(track_id, None)

    # ==========================================
    # 3. RESET ALL TRACKS
    # ==========================================

    def reset_all(self):

        self.histories.clear()

        self.last_seen.clear()

    # ==========================================
    # 4. REMOVE STALE TRACKS
    # ==========================================

    def cleanup_stale_tracks(self):

        current_time = time.monotonic()

        stale_tracks = [
            track_id
            for track_id, last_time in self.last_seen.items()
            if current_time - last_time > self.stale_timeout
        ]

        for track_id in stale_tracks:

            self.reset(track_id)

        return stale_tracks
