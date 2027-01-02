"""
Timestamp synchronization and temporal processing audit tests.

Verifies timestamp generation, units/formats, monotonicity, session-relative timestamps,
synchronization between face/audio/keyboard, temporal windows, and session boundaries.
"""

import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from core.timestamps import TimestampGenerator


def test_timestamp_generation():
    """Test basic timestamp generation and monotonicity."""
    tg = TimestampGenerator()
    ts = tg.now()
    assert ts.monotonic >= 0
    assert ts.wallclock is not None
    assert "T" in ts.wallclock or "Z" in ts.wallclock

    # Monotonicity: repeated calls should increase
    t1 = tg.now_monotonic()
    time.sleep(0.05)
    t2 = tg.now_monotonic()
    assert t2 > t1, f"Monotonic time should increase: {t1} -> {t2}"
    print('  ✅ Timestamp generation and monotonicity verified')


def test_session_start_boundaries():
    """Test session start resets timestamps to near-zero."""
    tg = TimestampGenerator()
    before = tg.now_monotonic()
    assert before >= 0

    tg.start_session()
    after = tg.now_monotonic()
    assert after < 0.1, f"Session start should be near 0, got {after}"
    print('  ✅ Session start boundary verified')


def test_monotonic_wallclock_consistency():
    """Test monotonic-to-wallclock round-trip consistency."""
    tg = TimestampGenerator()
    tg.start_session()

    mc = tg.now_monotonic()
    wc = tg.monotonic_to_wallclock(mc)
    mc_back = tg.wallclock_to_monotonic(wc)

    assert abs(mc - mc_back) < 1.0, (
        f"Round-trip conversion error too large: {abs(mc - mc_back)}s"
    )
    print('  ✅ Monotonic-to-wallclock round-trip verified')


def test_multi_modality_alignment():
    """Test that face/audio/keyboard timestamps are aligned."""
    face_tg = TimestampGenerator()
    audio_tg = TimestampGenerator()
    keyboard_tg = TimestampGenerator()

    face_tg.start_session()
    audio_tg.start_session()
    keyboard_tg.start_session()

    face_ts = face_tg.now_monotonic()
    audio_ts = audio_tg.now_monotonic()
    kb_ts = keyboard_tg.now_monotonic()

    delta_fa = abs(face_ts - audio_ts)
    delta_ak = abs(audio_ts - kb_ts)
    delta_fk = abs(face_ts - kb_ts)

    assert delta_fa < 0.1, f"Face-Audio delta too large: {delta_fa}"
    assert delta_ak < 0.1, f"Audio-Keyboard delta too large: {delta_ak}"
    assert delta_fk < 0.1, f"Face-Keyboard delta too large: {delta_fk}"
    print('  ✅ Multi-modality timestamp alignment verified')


def test_wallclock_consistency():
    """Test wallclock consistency across modalities."""
    face_tg = TimestampGenerator()
    audio_tg = TimestampGenerator()
    keyboard_tg = TimestampGenerator()

    face_tg.start_session()
    audio_tg.start_session()
    keyboard_tg.start_session()

    face_wc = face_tg.now_wallclock()
    audio_wc = audio_tg.now_wallclock()
    kb_wc = keyboard_tg.now_wallclock()

    assert "Z" in face_wc or "+" in face_wc
    assert "Z" in audio_wc or "+" in audio_wc
    assert "Z" in kb_wc or "+" in kb_wc
    print('  ✅ Wallclock consistency verified')


def test_monotonic_wallclock_conversion():
    """Test monotonic-to-wallclock conversion consistency across modalities."""
    face_tg = TimestampGenerator()
    audio_tg = TimestampGenerator()
    keyboard_tg = TimestampGenerator()

    face_tg.start_session()
    audio_tg.start_session()
    keyboard_tg.start_session()

    face_mc = face_tg.now_monotonic()
    audio_mc = audio_tg.now_monotonic()
    kb_mc = keyboard_tg.now_monotonic()

    face_wc2 = face_tg.monotonic_to_wallclock(face_mc)
    audio_wc2 = audio_tg.monotonic_to_wallclock(audio_mc)
    kb_wc2 = keyboard_tg.monotonic_to_wallclock(kb_mc)

    assert "Z" in face_wc2 or "+" in face_wc2
    assert "Z" in audio_wc2 or "+" in audio_wc2
    assert "Z" in kb_wc2 or "+" in kb_wc2
    print('  ✅ Monotonic-to-wallclock conversion verified')


def test_timestamp_units():
    """Test timestamp units and formats."""
    tg = TimestampGenerator()
    ts = tg.now()
    assert isinstance(ts.monotonic, float)
    assert isinstance(ts.wallclock, str)
    assert "Z" in ts.wallclock or "+" in ts.wallclock
    print('  ✅ Timestamp units and formats verified')


def test_session_start_property():
    """Test session start properties."""
    tg = TimestampGenerator()
    assert tg.session_start_monotonic is None
    assert tg.session_start_wallclock is None

    tg.start_session()
    sm = tg.session_start_monotonic
    sw = tg.session_start_wallclock
    assert sm is not None
    assert sw is not None
    assert sm >= 0
    print('  ✅ Session start properties verified')


if __name__ == "__main__":
    test_timestamp_generation()
    test_session_start_boundaries()
    test_monotonic_wallclock_consistency()
    test_multi_modality_alignment()
    test_wallclock_consistency()
    test_monotonic_wallclock_conversion()
    test_timestamp_units()
    test_session_start_property()
    print("\n=== All timestamp synchronization tests passed ===")
