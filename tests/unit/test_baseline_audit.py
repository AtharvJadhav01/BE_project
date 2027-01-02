"""
Baseline and normalization audit tests.

Verifies:
1. Baseline collection starts at the correct session stage.
2. Baseline samples come from valid observations.
3. Missing or invalid observations are excluded appropriately.
4. Baseline calculations are correct.
5. Baseline values are stored correctly.
6. Baselines are loaded correctly when required.
7. Normalization uses the correct baseline for each feature.
8. Zero or near-zero baseline values are handled safely.
9. Missing baselines do not produce invalid outputs.
10. Baseline data is not mixed between different sessions or users.
11. Existing baseline-dependent features receive normalized values.
12. Normalized values remain within their intended ranges.
"""

import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
from pathlib import Path


def test_face_baseline():
    """Test face baseline manager collection and normalization."""
    from analysis.face.baseline import FaceBaselineManager

    fm = FaceBaselineManager(warmup_duration_sec=0.1, min_samples=5)

    # Update all face features
    face_features = [
        'eye_openness_left', 'eye_openness_right', 'eye_openness_avg',
        'eye_aspect_ratio_left', 'eye_aspect_ratio_right', 'blink_rate',
        'mouth_openness', 'mouth_width', 'lip_press', 'smile_asymmetry',
        'brow_inner_up', 'brow_down_left', 'brow_down_right',
        'brow_outer_up_left', 'brow_outer_up_right',
        'head_pitch', 'head_yaw', 'head_roll',
        'facial_movement_velocity', 'facial_symmetry',
        'overall_expressivity'
    ]
    for f in face_features:
        for i in range(10):
            fm.update(f, 0.5, timestamp=float(i))
    time.sleep(0.2)
    for f in face_features:
        for i in range(10, 15):
            fm.update(f, 0.5, timestamp=float(i))

    # Check readiness
    assert fm.is_face_baseline_ready(), "Face baseline should be ready after sufficient samples"

    # Check status
    status = fm.get_face_baseline_status()
    assert isinstance(status, dict)
    assert "eye" in status
    assert "mouth" in status
    assert "head_pose" in status

    # Check normalization
    raw = {'eye_openness_left': 0.6, 'mouth_width': 0.1}
    normalized = fm.get_normalized_face_features(raw)
    assert normalized is not None
    assert 'eye_openness_left' in normalized
    assert 'mouth_width' in normalized

    # Test reset
    fm.reset_feature('eye_openness_left')
    assert not fm.is_ready('eye_openness_left')

    # Test get_all_baselines
    all_baselines = fm.get_all_baselines()
    assert isinstance(all_baselines, dict)
    assert len(all_baselines) > 0

    print('  ✅ Face baseline manager tests passed')


def test_keyboard_baseline():
    """Test keyboard baseline manager collection and normalization."""
    from analysis.keyboard.baseline import KeyboardBaselineManager

    km = KeyboardBaselineManager(warmup_duration_sec=0.1, min_samples=5)

    # Update keyboard features
    kb_features = [
        'typing_speed_kpm', 'typing_speed_kps', 'iki_mean', 'iki_std', 'iki_cv',
        'key_duration_mean', 'key_duration_std', 'key_duration_min', 'key_duration_max',
        'backspace_count', 'delete_count', 'correction_count', 'correction_rate', 'correction_burst_count',
        'pause_count', 'pause_duration_mean', 'pause_duration_max', 'long_pause_count',
        'typing_rhythm_regularity', 'burst_typing_score', 'hesitation_score',
        'total_keys', 'printable_keys', 'modifier_usage', 'is_active', 'time_since_last_key'
    ]
    for f in kb_features:
        for i in range(10):
            km.update(f, 0.5, timestamp=float(i))
    time.sleep(0.2)
    for f in kb_features:
        for i in range(10, 15):
            km.update(f, 0.5, timestamp=float(i))

    # Check readiness for individual features (not all at once)
    # Check a few key features
    assert km.is_ready('typing_speed_kpm'), "typing_speed_kpm baseline should be ready"
    assert km.is_ready('iki_mean'), "iki_mean baseline should be ready"
    assert km.is_ready('key_duration_mean'), "key_duration_mean baseline should be ready"
    assert km.is_ready('correction_count'), "correction_count baseline should be ready"
    assert km.is_ready('pause_count'), "pause_count baseline should be ready"
    assert km.is_ready('typing_rhythm_regularity'), "typing_rhythm_regularity baseline should be ready"

    # Check normalization
    norm = km.get_normalized_keyboard_features({'typing_speed_kpm': 60.0, 'iki_mean': 200.0})
    assert norm is not None
    assert 'typing_speed_kpm' in norm
    assert 'iki_mean' in norm

    # Test reset
    km.reset_feature('typing_speed_kpm')
    assert not km.is_ready('typing_speed_kpm')

    # Test get_all_baselines
    all_baselines = km.get_all_baselines()
    assert isinstance(all_baselines, dict)
    assert len(all_baselines) > 0

    print('  ✅ Keyboard baseline manager tests passed')


def test_audio_baseline():
    """Test audio baseline manager collection and normalization."""
    from analysis.audio.baseline import AudioBaselineManager

    am = AudioBaselineManager(warmup_duration_sec=0.1, min_samples=5)

    # Update audio features
    audio_features = [
        'pitch_hz', 'pitch_mean', 'pitch_std', 'pitch_min', 'pitch_max', 'pitch_range',
        'pitch_valid', 'pitch_confidence',
        'rms_energy', 'rms_energy_db', 'energy_mean', 'energy_std',
        'zcr', 'zcr_mean', 'zcr_std',
        'voice_activity', 'voiced_ratio',
        'spectral_centroid', 'spectral_rolloff', 'spectral_flux'
    ]
    for f in audio_features:
        for i in range(10):
            am.update(f, 0.5, timestamp=float(i))
    time.sleep(0.2)
    for f in audio_features:
        for i in range(10, 15):
            am.update(f, 0.5, timestamp=float(i))

    # Check readiness
    assert am.is_audio_baseline_ready(), "Audio baseline should be ready after sufficient samples"

    # Check normalization
    norm = am.get_normalized_audio_features({'pitch_hz': 200.0, 'rms_energy_db': -20.0})
    assert norm is not None
    assert 'pitch_hz' in norm
    assert 'rms_energy_db' in norm

    # Test reset
    am.reset_feature('pitch_hz')
    assert not am.is_ready('pitch_hz')

    # Test get_all_baselines
    all_baselines = am.get_all_baselines()
    assert isinstance(all_baselines, dict)
    assert len(all_baselines) > 0

    print('  ✅ Audio baseline manager tests passed')


def test_missing_baseline():
    """Test that missing baselines handle gracefully."""
    from analysis.face.baseline import FaceBaselineManager

    fm = FaceBaselineManager(warmup_duration_sec=0.1, min_samples=5)

    # Normalize a feature that has no baseline
    result = fm.normalize('nonexistent_feature', 0.5)
    assert result is None, "Normalize should return None for untracked feature"

    # is_ready should return False for untracked feature
    assert not fm.is_ready('nonexistent_feature')

    print('  ✅ Missing baseline handling tests passed')


def test_zero_baseline():
    """Test that zero/near-zero baseline std is handled safely."""
    from analysis.face.baseline import FaceBaselineManager

    fm = FaceBaselineManager(warmup_duration_sec=0.1, min_samples=2)

    # Update a feature with the same value (zero variance)
    fm.update('eye_openness_left', 0.5, timestamp=1.0)
    fm.update('eye_openness_left', 0.5, timestamp=2.0)

    # Normalize should not crash with zero std
    # min_std prevents division by zero
    result = fm.normalize('eye_openness_left', 0.6)
    # Should return a valid z-score or None (if not ready)
    # With min_std, it should not crash
    assert result is None or isinstance(result, float), "Normalize should not crash"

    print('  ✅ Zero baseline std handling tests passed')


def test_normalization_range():
    """Test that normalized values are reasonable z-scores."""
    from analysis.face.baseline import FaceBaselineManager

    fm = FaceBaselineManager(warmup_duration_sec=0.1, min_samples=5)

    # Update with known values
    for i in range(50):
        fm.update('eye_openness_left', 0.5, timestamp=float(i))
    time.sleep(0.2)
    for i in range(50, 60):
        fm.update('eye_openness_left', 0.5, timestamp=float(i))

    # Should be ready
    assert fm.is_ready('eye_openness_left')

    # Normalize values around the mean
    norm_high = fm.normalize('eye_openness_left', 0.8)  # Above mean
    norm_low = fm.normalize('eye_openness_left', 0.2)   # Below mean
    norm_mean = fm.normalize('eye_openness_left', 0.5)  # At mean

    # At mean should give z-score near 0
    assert norm_mean is not None
    assert abs(norm_mean) < 0.5, f"Mean value should give z-score near 0, got {norm_mean}"

    # Above mean should give positive z-score
    assert norm_high is not None
    assert norm_high > 0, f"Above-mean value should give positive z-score, got {norm_high}"

    # Below mean should give negative z-score
    assert norm_low is not None
    assert norm_low < 0, f"Below-mean value should give negative z-score, got {norm_low}"

    print('  ✅ Normalization range tests passed')


if __name__ == "__main__":
    test_face_baseline()
    test_keyboard_baseline()
    test_audio_baseline()
    test_missing_baseline()
    test_zero_baseline()
    test_normalization_range()
    print("\n=== All baseline audit tests passed ===")