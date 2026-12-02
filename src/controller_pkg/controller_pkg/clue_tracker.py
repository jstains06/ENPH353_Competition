from collections import deque
from dataclasses import dataclass, field
import re
import time
from typing import Optional, Sequence
import numpy as np

CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

CLUE_KEYWORDS: dict[int, str] = {
    1: "SIZE",
    2: "VICTIM",
    3: "CRIME",
    4: "TIME",
    5: "PLACE",
    6: "MOTIVE",
    7: "WEAPON",
    8: "BANDIT",
}

MAX_CLUE_VALUE_LEN = 12


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance between two uppercase strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def match_clue_header(
    raw_header: str,
    char_confs: Optional[Sequence[float]] = None,
    min_mean_conf: float = 0.65,
) -> Optional[tuple[int, str, int]]:
    """
    Map a predicted top-row header string to Clue ID (1..8) via edit distance.
    Returns (clue_id, canonical_keyword, edit_distance) or None if ambiguous/noisy.
    """
    cleaned = re.sub(r"[^A-Z0-9]", "", raw_header.upper())
    if len(cleaned) < 3:
        return None

    if char_confs is not None and len(char_confs) > 0:
        if float(np.mean(char_confs)) < min_mean_conf:
            return None

    scored: list[tuple[int, int, str]] = []
    for clue_id, keyword in CLUE_KEYWORDS.items():
        dist = levenshtein_distance(cleaned, keyword)
        scored.append((dist, clue_id, keyword))

    scored.sort(key=lambda item: (item[0], item[1]))
    best_dist, best_id, best_kw = scored[0]
    second_dist = scored[1][0]

    # Tighter edit budget for 4-letter keywords (SIZE, TIME) vs 5-6 letter keywords
    max_allowed_dist = 1 if len(best_kw) <= 4 else 2
    if best_dist > max_allowed_dist:
        return None

    # Reject ties (e.g., "SIME" is distance 1 from both SIZE and TIME)
    if (second_dist - best_dist) < 1:
        return None

    return best_id, best_kw, best_dist


def sanitize_clue_value(
    raw_value: str,
    char_confs: Optional[Sequence[float]] = None,
    min_mean_conf: float = 0.70,
    min_char_conf: float = 0.45,
) -> Optional[str]:
    """
    Enforce uppercase alphanumeric characters, strip spaces, and clamp to <= 12 chars.
    Returns None if empty or below minimum character confidence thresholds.
    """
    cleaned = re.sub(r"[^A-Z0-9]", "", raw_value.upper())[:MAX_CLUE_VALUE_LEN]
    if not cleaned:
        return None

    if char_confs is not None and len(char_confs) > 0:
        confs = np.asarray(char_confs, dtype=np.float32)
        if float(confs.mean()) < min_mean_conf or float(confs.min()) < min_char_conf:
            return None

    return cleaned


def decode_softmax_row(probs: np.ndarray) -> tuple[str, list[float]]:
    """Convert an (N, 36) softmax array into a decoded string and top-1 confidences."""
    if probs.size == 0:
        return "", []
    indices = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    text = "".join(CLASSES[int(idx)] for idx in indices)
    return text, [float(c) for c in confs]


@dataclass
class FrameObservation:
    value: str
    mean_conf: float
    min_conf: float
    quality_score: float


@dataclass
class ClueSlot:
    clue_id: int
    keyword: str
    window: deque = field(default_factory=lambda: deque(maxlen=7))
    locked_value: Optional[str] = None
    locked_conf: float = 0.0
    overwrite_count: int = 0

    @property
    def is_locked(self) -> bool:
        return self.locked_value is not None

    @property
    def is_finalized(self) -> bool:
        return self.locked_value is not None and self.overwrite_count >= 1


class ClueTracker:
    """
    Multi-frame temporal consensus voter and deduplicator across Clue IDs 1..8.
    """

    def __init__(
        self,
        window_size: int = 7,
        min_votes: int = 3,
        fast_lock_votes: int = 2,
        fast_lock_conf: float = 0.97,
        min_lock_conf: float = 0.85,
        overwrite_conf_margin: float = 0.04,
        max_overwrites: int = 1,
    ):
        self.window_size = window_size
        self.min_votes = min_votes
        self.fast_lock_votes = fast_lock_votes
        self.fast_lock_conf = fast_lock_conf
        self.min_lock_conf = min_lock_conf
        self.overwrite_conf_margin = overwrite_conf_margin
        self.max_overwrites = max_overwrites

        self.slots: dict[int, ClueSlot] = {
            cid: ClueSlot(clue_id=cid, keyword=kw, window=deque(maxlen=window_size))
            for cid, kw in CLUE_KEYWORDS.items()
        }

    def observe(
        self,
        top_str: str,
        top_confs: Sequence[float],
        bot_str: str,
        bot_confs: Sequence[float],
        board_area: float = 15000.0,
    ) -> Optional[tuple[int, str]]:
        """
        Process one detected board read.
        Returns (clue_id, clue_value) if a new consensus lock or single overwrite occurs.
        """
        header_match = match_clue_header(top_str, top_confs)
        if header_match is None:
            return None

        clue_id, _, _ = header_match
        clean_val = sanitize_clue_value(bot_str, bot_confs)
        if clean_val is None:
            return None

        slot = self.slots[clue_id]
        if slot.is_finalized:
            return None

        confs_arr = np.asarray(bot_confs, dtype=np.float32) if len(bot_confs) > 0 else np.array([1.0])
        mean_c = float(confs_arr.mean())
        min_c = float(confs_arr.min())
        area_scale = min(1.5, max(0.8, board_area / 15000.0)) if board_area > 0 else 1.0
        q_score = (0.70 * mean_c + 0.30 * min_c) * area_scale

        slot.window.append(
            FrameObservation(
                value=clean_val,
                mean_conf=mean_c,
                min_conf=min_c,
                quality_score=q_score,
            )
        )

        # Aggregate votes and peak confidence per candidate in the active window
        stats: dict[str, dict[str, float]] = {}
        for obs in slot.window:
            entry = stats.setdefault(obs.value, {"count": 0.0, "weight": 0.0, "best_conf": 0.0})
            entry["count"] += 1.0
            entry["weight"] += obs.quality_score
            if obs.mean_conf > entry["best_conf"]:
                entry["best_conf"] = obs.mean_conf

        # Pick strongest candidate by weighted score, then vote count
        best_val, best_stat = max(
            stats.items(), key=lambda kv: (kv[1]["weight"], kv[1]["count"])
        )
        votes = int(best_stat["count"])
        best_conf = float(best_stat["best_conf"])

        # Case 1: Not yet locked -> check initial consensus thresholds
        if not slot.is_locked:
            standard_ready = votes >= self.min_votes and best_conf >= self.min_lock_conf
            fast_ready = votes >= self.fast_lock_votes and best_conf >= self.fast_lock_conf
            if standard_ready or fast_ready:
                slot.locked_value = best_val
                slot.locked_conf = best_conf
                return clue_id, best_val
            return None

        # Case 2: Already locked -> ignore matching reads, allow at most 1 higher-conf overwrite
        if best_val == slot.locked_value:
            if best_conf > slot.locked_conf:
                slot.locked_conf = best_conf
            return None

        if slot.overwrite_count >= self.max_overwrites:
            return None

        significantly_better = (
            best_conf >= slot.locked_conf + self.overwrite_conf_margin
            or (slot.locked_conf < 0.93 and best_conf >= 0.97)
        )
        if votes >= self.min_votes and significantly_better:
            slot.locked_value = best_val
            slot.locked_conf = best_conf
            slot.overwrite_count += 1
            return clue_id, best_val

        return None

    def observe_from_probs(
        self,
        top_probs: np.ndarray,
        bot_probs: np.ndarray,
        board_area: float = 15000.0,
    ) -> Optional[tuple[int, str]]:
        """Convenience wrapper accepting Phase 3 (N, 36) softmax arrays directly."""
        top_str, top_confs = decode_softmax_row(top_probs)
        bot_str, bot_confs = decode_softmax_row(bot_probs)
        return self.observe(top_str, top_confs, bot_str, bot_confs, board_area=board_area)

    @property
    def bandit_locked(self) -> bool:
        return self.slots[8].is_locked

    def summary(self) -> dict[int, Optional[str]]:
        return {cid: slot.locked_value for cid, slot in self.slots.items()}


class SubmissionQueue:
    """
    Non-blocking rate-limited /score_tracker message queue enforcing:
      1. >= 1.0 s startup delay after publisher initialization before sending 0,NA
      2. >= 150-200 ms cooldown between messages so queue-size-1 subscribers never drop
      3. In-place coalescing if an overwrite arrives before an older clue payload transmits
    """

    def __init__(
        self,
        team_id: str,
        password: str,
        startup_delay_sec: float = 1.05,
        cooldown_sec: float = 0.18,
    ):
        if not team_id or len(team_id) > 8 or " " in team_id or "," in team_id:
            raise ValueError(f"Invalid team_id '{team_id}': must be 1-8 chars with no spaces/commas")
        if not password or len(password) > 8 or " " in password or "," in password:
            raise ValueError(f"Invalid password '{password}': must be 1-8 chars with no spaces/commas")

        self.team_id = team_id
        self.password = password
        self.startup_delay_sec = startup_delay_sec
        self.cooldown_sec = cooldown_sec

        self._pub_ready_time: Optional[float] = None
        self._last_send_time: Optional[float] = None
        self._queue: deque[tuple[int, str]] = deque()
        self.sent_history: list[str] = []

    def mark_publisher_ready(self, now: Optional[float] = None) -> None:
        self._pub_ready_time = time.monotonic() if now is None else now

    def _format_msg(self, clue_id: int, value: str) -> str:
        return f"{self.team_id},{self.password},{clue_id},{value}"

    def enqueue_start(self, now: Optional[float] = None) -> None:
        if self._pub_ready_time is None:
            self.mark_publisher_ready(now)
        self._queue.append((0, "NA"))

    def enqueue_clue(self, clue_id: int, value: str) -> None:
        if clue_id not in CLUE_KEYWORDS:
            raise ValueError(f"Invalid clue_id {clue_id}; expected 1..8")
        # If an older prediction for the same clue_id is still waiting unsent, replace it
        for idx, (queued_id, _) in enumerate(self._queue):
            if queued_id == clue_id:
                self._queue[idx] = (clue_id, value)
                return
        self._queue.append((clue_id, value))

    def enqueue_stop(self) -> None:
        self._queue.append((-1, "NA"))

    def pop_ready(self, now: Optional[float] = None) -> Optional[str]:
        """Return the next formatted message if startup delay and cooldown are satisfied."""
        if not self._queue:
            return None

        t = time.monotonic() if now is None else now
        if self._pub_ready_time is None:
            self._pub_ready_time = t

        if (t - self._pub_ready_time) + 1e-9 < self.startup_delay_sec:
            return None

        if self._last_send_time is not None and (t - self._last_send_time) + 1e-9 < self.cooldown_sec:
            return None

        clue_id, val = self._queue.popleft()
        msg = self._format_msg(clue_id, val)
        self._last_send_time = t
        self.sent_history.append(msg)
        return msg

    @property
    def pending_count(self) -> int:
        return len(self._queue)


# ==============================================================================
# Offline Unit & Multi-Frame Replay Verification Suite
# ==============================================================================
def run_offline_tests() -> None:
    # 1. Fuzzy Header Matcher Tests
    assert match_clue_header("SIZE", [0.99] * 4) == (1, "SIZE", 0)
    assert match_clue_header("PLAGE", [0.92] * 5) == (5, "PLACE", 1)     # 1-char typo -> PLACE
    assert match_clue_header("W3AP0N", [0.90] * 6) == (7, "WEAPON", 2)   # 2-char lookalike -> WEAPON
    assert match_clue_header("SIME", [0.95] * 4) is None                 # Tie between SIZE & TIME rejected
    assert match_clue_header("IM", [0.99] * 2) is None                   # Partial fragment rejected
    assert match_clue_header("BANDIT", [0.50] * 6) is None               # Low header confidence rejected
    print("[PASS] Test 1: Fuzzy Levenshtein header matcher & ambiguity gating")

    # 2. Clue Value Sanitizer Tests
    assert sanitize_clue_value("  antimatter  ", [0.98] * 10) == "ANTIMATTER"
    assert sanitize_clue_value("ABC-123_XYZ_9999", [0.99] * 16) == "ABC123XYZ999"  # Clamped to 12
    assert sanitize_clue_value("---", [0.99] * 3) is None
    assert sanitize_clue_value("MARS", [0.99, 0.99, 0.40, 0.99]) is None  # Min char conf < 0.45 rejected
    print("[PASS] Test 2: Clue value alphanumeric sanitizer & length/confidence clamping")

    # 3. Multi-Frame Approach Replay (Noisy single-frame lookalike -> Clean 3-frame lock)
    tracker = ClueTracker()
    approach_place = [
        ("PLAGE", [0.82] * 5, "MAR5", [0.84, 0.85, 0.83, 0.78], 10200.0),  # Frame 1: 5/S glitch
        ("PLACE", [0.94] * 5, "MARS", [0.95, 0.96, 0.94, 0.93], 13500.0),  # Frame 2: clean
        ("PLACE", [0.98] * 5, "MARS", [0.99, 0.99, 0.98, 0.99], 17800.0),  # Frame 3: fast-lock >= 0.97!
        ("PLACE", [0.99] * 5, "MARS", [0.99, 0.99, 0.99, 0.99], 21000.0),  # Frame 4: duplicate suppressed
    ]
    emitted = []
    for top_s, top_c, bot_s, bot_c, area in approach_place:
        res = tracker.observe(top_s, top_c, bot_s, bot_c, board_area=area)
        if res is not None:
            emitted.append(res)
    assert emitted == [(5, "MARS")], f"Expected [(5, 'MARS')], got {emitted}"
    print("[PASS] Test 3: Multi-frame approach consensus & lookalike glitch suppression")

    # 4. Single Overwrite Policy (Distant lock improved once on close pass, then frozen)
    tracker2 = ClueTracker()
    overwrite_seq = [
        # 3 distant reads lock "0PT1C" at 0.87 confidence
        ("VICTIM", [0.95] * 6, "0PT1C", [0.87] * 5, 10500.0),
        ("VICTIM", [0.96] * 6, "0PT1C", [0.87] * 5, 11200.0),
        ("VICTIM", [0.96] * 6, "0PT1C", [0.87] * 5, 11900.0),
        # 3 close reads upgrade to "OPTIC" at 0.99 confidence -> 1 overwrite allowed
        ("VICTIM", [0.99] * 6, "OPTIC", [0.99] * 5, 22000.0),
        ("VICTIM", [0.99] * 6, "OPTIC", [0.99] * 5, 24500.0),
        ("VICTIM", [0.99] * 6, "OPTIC", [0.99] * 5, 27000.0),
        # Subsequent glitch frames must NOT trigger a 2nd overwrite
        ("VICTIM", [0.99] * 6, "0PTIC", [0.99] * 5, 28000.0),
        ("VICTIM", [0.99] * 6, "0PTIC", [0.99] * 5, 28500.0),
        ("VICTIM", [0.99] * 6, "0PTIC", [0.99] * 5, 29000.0),
    ]
    emitted2 = [
        res for s in overwrite_seq if (res := tracker2.observe(*s)) is not None
    ]
    assert emitted2 == [(2, "0PT1C"), (2, "OPTIC")], f"Unexpected overwrite sequence: {emitted2}"
    assert tracker2.slots[2].is_finalized
    print("[PASS] Test 4: Single high-confidence overwrite & permanent post-overwrite freeze")

    # 5. Second-Lap Duplicate Sighting Suppression
    for _ in range(5):
        assert tracker2.observe("VICTIM", [0.99] * 6, "OPTIC", [0.99] * 5, 25000.0) is None
    print("[PASS] Test 5: Second-lap duplicate board sighting produces zero spam")

    # 6. SubmissionQueue Startup Delay (1.05 s) & Cooldown (180 ms) Timing Gates
    sq = SubmissionQueue(team_id="FizzBot", password="pw123", startup_delay_sec=1.05, cooldown_sec=0.18)
    sq.mark_publisher_ready(now=100.0)
    sq.enqueue_start(now=100.0)

    assert sq.pop_ready(now=100.50) is None                           # Blocked before 1.05 s
    assert sq.pop_ready(now=101.05) == "FizzBot,pw123,0,NA"          # Sent at t=101.05

    sq.enqueue_clue(1, "TWO")
    sq.enqueue_clue(8, "GODZILA")
    sq.enqueue_stop()

    assert sq.pop_ready(now=101.15) is None                           # Blocked (only 100 ms elapsed)
    assert sq.pop_ready(now=101.23) == "FizzBot,pw123,1,TWO"         # Sent at t=101.23 (+180 ms)
    assert sq.pop_ready(now=101.35) is None                           # Blocked (only 120 ms elapsed)
    assert sq.pop_ready(now=101.41) == "FizzBot,pw123,8,GODZILA"     # Sent at t=101.41 (+180 ms)
    assert sq.pop_ready(now=101.59) == "FizzBot,pw123,-1,NA"         # Sent at t=101.59 (+180 ms)
    assert sq.pending_count == 0
    print("[PASS] Test 6: SubmissionQueue 1.05 s startup delay & 180 ms queue-size-1 cooldown")
    print("\nAll Phase 4A offline verification tests passed!")


if __name__ == "__main__":
    run_offline_tests()
