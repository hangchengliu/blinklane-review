from __future__ import annotations

from backend.app.analysis.signals import detect_turn_signal
from backend.app.analysis.trajectory import detect_lane_change_events
from backend.app.analysis.types import SignalSeries, TrackSample


def make_sample(idx: int, x: float) -> TrackSample:
    return TrackSample(
        track_id=7,
        frame_index=idx,
        timestamp_s=idx * 0.2,
        bbox_xyxy=(x - 30, 280, x + 30, 360),
        class_name="car",
        frame_width=640,
        frame_height=400,
    )


def test_flickering_lane_centers_do_not_invent_a_shift() -> None:
    samples = [make_sample(idx, 320) for idx in range(18)]
    series = SignalSeries(
        timestamps_s=[sample.timestamp_s for sample in samples],
        left_energy=[0.01] * len(samples),
        right_energy=[0.01] * len(samples),
    )
    # Lane geometry appears on only a few frames. Mixing those relative
    # positions with absolute ones used to invent a large lateral shift.
    centers = {samples[0].timestamp_s: 320.0, samples[1].timestamp_s: 318.0}

    events = detect_lane_change_events(
        samples,
        {7: series},
        lane_center_by_timestamp=centers,
    )

    assert events == []


def test_flat_bright_amber_is_inconclusive() -> None:
    series = SignalSeries(
        timestamps_s=[idx * 0.2 for idx in range(20)],
        left_energy=[0.7] * 20,
        right_energy=[0.7] * 20,
    )
    score, label = detect_turn_signal(series, 0, 4)
    assert label == "turn_signal_inconclusive"
    assert score == 0.5


def test_repeater_blink_without_front_blink_stays_reviewable() -> None:
    samples = [make_sample(idx, 180 + idx * 11) for idx in range(18)]
    series = SignalSeries()
    for idx in range(18):
        series.timestamps_s.append(idx * 0.2)
        series.left_energy.append(0.75 if idx % 5 in (1, 2) else 0.02)
        series.right_energy.append(0.01)
    series.front_energy = [0.02] * 18

    events = detect_lane_change_events(samples, {7: series})

    assert len(events) == 1
    assert "turn_signal_inconclusive" in events[0].reason_labels
    assert events[0].turn_signal_score < 0.7
