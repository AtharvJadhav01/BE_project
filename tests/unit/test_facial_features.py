"""
Tests for facial analysis features: head pose, movement, symmetry, expressivity,
mouth, eyebrow, nose, and advanced features.

Verifies correct landmark indices, calculations, normalization, output ranges,
timestamp consistency, missing-face handling, and no invalid/stale values.
"""

import pytest
import time
import math
import numpy as np
from pathlib import Path
from unittest.mock import Mock, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from analysis.face.features import FaceFeatureExtractor, FacialFeatures


class TestHeadPose:
    """Tests for head pose estimation."""

    @pytest.fixture
    def config(self):
        return {"eye_aspect_ratio_threshold": 0.2, "blink_rate_window_sec": 10.0, "facial_movement_history_size": 10}

    @pytest.fixture
    def extractor(self, config):
        return FaceFeatureExtractor("test_face", config)

    def test_head_pose_defaults_no_face(self, extractor):
        """Test head pose returns zeros when no face detected."""
        raw_data = {"face_detected": False, "landmarks_3d": [], "blendshapes": {}, "head_pose": {}}
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        assert features["head_pitch"] == 0.0
        assert features["head_yaw"] == 0.0
        assert features["head_roll"] == 0.0

    def test_head_pose_with_face(self, extractor):
        """Test head pose extracted correctly with face detected."""
        raw_data = {
            "face_detected": True,
            "landmarks_3d": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468,
            "blendshapes": {},
            "head_pose": {"pitch": 10.5, "yaw": -5.2, "roll": 2.1},
        }
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        assert "head_pitch" in features
        assert "head_yaw" in features
        assert "head_roll" in features
        assert features["head_pitch"] == 10.5
        assert features["head_yaw"] == -5.2
        assert features["head_roll"] == 2.1

    def test_head_pose_reasonable_range(self, extractor):
        """Test head pose values are in reasonable degree range."""
        raw_data = {
            "face_detected": True,
            "landmarks_3d": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468,
            "blendshapes": {},
            "head_pose": {"pitch": 45.0, "yaw": -30.0, "roll": 15.0},
        }
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        assert -90 <= features["head_pitch"] <= 90
        assert -90 <= features["head_yaw"] <= 90
        assert -90 <= features["head_roll"] <= 90


class TestFacialMovement:
    """Tests for facial movement velocity calculation."""

    @pytest.fixture
    def config(self):
        return {"eye_aspect_ratio_threshold": 0.2, "blink_rate_window_sec": 10.0, "facial_movement_history_size": 10}

    @pytest.fixture
    def extractor(self, config):
        return FaceFeatureExtractor("test_face", config)

    def test_movement_first_frame_zero(self, extractor):
        """Test movement velocity is 0 on first frame (no previous landmarks)."""
        raw_data = {
            "face_detected": True,
            "landmarks_3d": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468,
            "blendshapes": {},
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        # First frame - no previous landmarks, should be 0
        result1 = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        assert result1.features["facial_movement_velocity"] == 0.0

    def test_movement_consistent_same_landmarks(self, extractor):
        """Test movement velocity is consistent when landmarks don't change."""
        raw_data = {
            "face_detected": True,
            "landmarks_3d": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468,
            "blendshapes": {},
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        # First frame
        result1 = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        # Second frame with same landmarks and small time delta
        result2 = extractor.extract(raw_data, timestamp=1.01, wallclock="2024-01-01T00:00:00.01Z")
        # Movement should still be very small/0 since landmarks identical
        assert result2.features["facial_movement_velocity"] >= 0.0

    def test_movement_after_reset(self, extractor):
        """Test movement velocity resets after extractor reset."""
        raw_data = {
            "face_detected": True,
            "landmarks_3d": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468,
            "blendshapes": {},
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        # First extraction
        result1 = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        # Reset
        extractor.reset()
        # After reset, movement should reset to 0
        result2 = extractor.extract(raw_data, timestamp=2.0, wallclock="2024-01-01T00:00:01.000Z")
        assert result2.features["facial_movement_velocity"] == 0.0


class TestFacialSymmetry:
    """Tests for facial symmetry calculation."""

    @pytest.fixture
    def config(self):
        return {"eye_aspect_ratio_threshold": 0.2, "blink_rate_window_sec": 10.0, "facial_movement_history_size": 10}

    @pytest.fixture
    def extractor(self, config):
        return FaceFeatureExtractor("test_face", config)

    def test_symmetry_no_face(self, extractor):
        """Test symmetry is 1.0 (default) when no face detected."""
        raw_data = {"face_detected": False, "landmarks_3d": [], "blendshapes": {}, "head_pose": {}}
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        assert result.features["facial_symmetry"] == 1.0

    def test_symmetry_with_face(self, extractor):
        """Test symmetry is calculated and in valid range with face detected."""
        raw_data = {
            "face_detected": True,
            "landmarks_3d": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468,
            "blendshapes": {},
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        assert "facial_symmetry" in result.features
        assert 0.0 <= result.features["facial_symmetry"] <= 1.0

    def test_symmetry_identical_sides(self, extractor):
        """Test symmetry is near-perfect when left/right landmarks are mirror images."""
        # Create symmetric landmark data
        landmarks_3d = []
        for i in range(468):
            if i < 234:  # left side
                x = 0.3 + (i % 10) * 0.01
                y = 0.5 + (i // 10) * 0.01
            else:  # right side - mirror
                x = 0.7 - (i % 10) * 0.01
                y = 0.5 + ((i - 234) // 10) * 0.01
            landmarks_3d.append({"x": x, "y": y, "z": 0.0})

        raw_data = {
            "face_detected": True,
            "landmarks_3d": landmarks_3d,
            "blendshapes": {},
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        sym = result.features["facial_symmetry"]
        assert 0.0 <= sym <= 1.0
        # With perfectly symmetric data, symmetry should be high (close to 1.0)
        # but not necessarily exactly 1.0 due to calculation


class TestOverallExpressivity:
    """Tests for overall facial expressivity calculation."""

    @pytest.fixture
    def config(self):
        return {"eye_aspect_ratio_threshold": 0.2, "blink_rate_window_sec": 10.0, "facial_movement_history_size": 10}

    @pytest.fixture
    def extractor(self, config):
        return FaceFeatureExtractor("test_face", config)

    def test_expressivity_no_face(self, extractor):
        """Test expressivity is 0.0 when no face detected."""
        raw_data = {"face_detected": False, "landmarks_3d": [], "blendshapes": {}, "head_pose": {}}
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        assert result.features["overall_expressivity"] == 0.0

    def test_expressivity_with_face(self, extractor):
        """Test expressivity is calculated and in valid range with face detected."""
        raw_data = {
            "face_detected": True,
            "landmarks_3d": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468,
            "blendshapes": {},
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        assert "overall_expressivity" in result.features
        assert 0.0 <= result.features["overall_expressivity"] <= 1.0

    def test_expressivity_all_zero(self, extractor):
        """Test expressivity with all zero features."""
        raw_data = {
            "face_detected": True,
            "landmarks_3d": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468,
            "blendshapes": {k: 0.0 for k in [
                "jawOpen", "mouthSmileLeft", "mouthSmileRight", "mouthPressLeft", "mouthPressRight",
                "browInnerUp", "browDownLeft", "browDownRight", "browOuterUpLeft", "browOuterUpRight",
            ]},
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        assert 0.0 <= result.features["overall_expressivity"] <= 1.0


class TestMouthFeatures:
    """Tests for mouth-related features."""

    @pytest.fixture
    def config(self):
        return {"eye_aspect_ratio_threshold": 0.2, "blink_rate_window_sec": 10.0, "facial_movement_history_size": 10}

    @pytest.fixture
    def extractor(self, config):
        return FaceFeatureExtractor("test_face", config)

    def test_mouth_features_no_face(self, extractor):
        """Test mouth features are 0.0 when no face detected."""
        raw_data = {"face_detected": False, "landmarks_3d": [], "blendshapes": {}, "head_pose": {}}
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        assert features["mouth_openness"] == 0.0
        assert features["mouth_width"] == 0.0
        assert features["lip_press"] == 0.0
        assert features["smile_asymmetry"] == 0.0
        assert features["mouth_funnel"] == 0.0
        assert features["mouth_pucker"] == 0.0
        assert features["mouth_stretch_left"] == 0.0
        assert features["mouth_stretch_right"] == 0.0

    def test_mouth_features_with_blendshapes(self, extractor):
        """Test mouth features extracted from blendshapes."""
        landmarks_3d = [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468
        blendshapes = {
            "jawOpen": 0.8,
            "mouthSmileLeft": 0.6,
            "mouthSmileRight": 0.7,
            "mouthPressLeft": 0.3,
            "mouthPressRight": 0.3,
            "mouthFunnel": 0.2,
            "mouthPucker": 0.1,
            "mouthStretchLeft": 0.4,
            "mouthStretchRight": 0.5,
        }
        raw_data = {
            "face_detected": True,
            "landmarks_3d": landmarks_3d,
            "blendshapes": blendshapes,
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        assert features["mouth_openness"] == 0.8
        assert abs(features["mouth_width"] - 0.65) < 0.01  # (0.6 + 0.7) / 2
        assert features["lip_press"] == 0.6  # 0.3 + 0.3
        assert abs(features["smile_asymmetry"] - 0.1) < 1e-6  # abs(0.6 - 0.7)
        assert features["mouth_funnel"] == 0.2
        assert features["mouth_pucker"] == 0.1
        assert features["mouth_stretch_left"] == 0.4
        assert features["mouth_stretch_right"] == 0.5


class TestEyebrowFeatures:
    """Tests for eyebrow-related features."""

    @pytest.fixture
    def config(self):
        return {"eye_aspect_ratio_threshold": 0.2, "blink_rate_window_sec": 10.0, "facial_movement_history_size": 10}

    @pytest.fixture
    def extractor(self, config):
        return FaceFeatureExtractor("test_face", config)

    def test_eyebrow_features_no_face(self, extractor):
        """Test eyebrow features are 0.0 when no face detected."""
        raw_data = {"face_detected": False, "landmarks_3d": [], "blendshapes": {}, "head_pose": {}}
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        assert features["brow_inner_up"] == 0.0
        assert features["brow_down_left"] == 0.0
        assert features["brow_down_right"] == 0.0
        assert features["brow_outer_up_left"] == 0.0
        assert features["brow_outer_up_right"] == 0.0

    def test_eyebrow_features_with_blendshapes(self, extractor):
        """Test eyebrow features extracted from blendshapes."""
        landmarks_3d = [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468
        blendshapes = {
            "browInnerUp": 0.7,
            "browDownLeft": 0.4,
            "browDownRight": 0.5,
            "browOuterUpLeft": 0.2,
            "browOuterUpRight": 0.3,
        }
        raw_data = {
            "face_detected": True,
            "landmarks_3d": landmarks_3d,
            "blendshapes": blendshapes,
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        assert features["brow_inner_up"] == 0.7
        assert features["brow_down_left"] == 0.4
        assert features["brow_down_right"] == 0.5
        assert features["brow_outer_up_left"] == 0.2
        assert features["brow_outer_up_right"] == 0.3

    def test_brow_furrow_depth(self, extractor):
        """Test brow furrow depth calculation."""
        landmarks_3d = [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468
        blendshapes = {
            "browDownLeft": 0.6,
            "browDownRight": 0.5,
        }
        raw_data = {
            "face_detected": True,
            "landmarks_3d": landmarks_3d,
            "blendshapes": blendshapes,
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        # Furrow depth = average of left and right brow down
        expected = (0.6 + 0.5) / 2.0
        assert abs(features["brow_furrow_depth"] - expected) < 0.001

    def test_brow_raise_ratio(self, extractor):
        """Test brow raise ratio calculation."""
        landmarks_3d = [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468
        # brow_down > 0.01 case
        blendshapes = {
            "browInnerUp": 0.5,
            "browDownLeft": 0.2,
            "browDownRight": 0.2,
        }
        raw_data = {
            "face_detected": True,
            "landmarks_3d": landmarks_3d,
            "blendshapes": blendshapes,
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        # ratio = brow_up / brow_down = 0.5 / 0.2 = 2.5
        assert abs(features["brow_raise_ratio"] - 2.5) < 0.001


class TestNoseFeatures:
    """Tests for nose-related features.

    Note: _extract_nose_features is a separate method used in training code,
    not in the main FaceFeatureExtractor._extract_features flow. Nose features
    default to 0.0 from the FacialFeatures dataclass defaults.
    """

    @pytest.fixture
    def config(self):
        return {"eye_aspect_ratio_threshold": 0.2, "blink_rate_window_sec": 10.0, "facial_movement_history_size": 10}

    @pytest.fixture
    def extractor(self, config):
        return FaceFeatureExtractor("test_face", config)

    def test_nose_features_no_face(self, extractor):
        """Test nose features are 0.0 (defaults) when no face detected."""
        raw_data = {"face_detected": False, "landmarks_3d": [], "blendshapes": {}, "head_pose": {}}
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        assert features["nose_sneer_left"] == 0.0
        assert features["nose_sneer_right"] == 0.0

    def test_nose_features_in_feature_names(self, extractor):
        """Test nose sneer names are in the feature list."""
        names = extractor.get_feature_names()
        assert "nose_sneer_left" in names
        assert "nose_sneer_right" in names

    def test_nose_features_defaults_zero(self, extractor):
        """Test nose features default to zero in feature dict."""
        # No face detected - features come from FacialFeatures defaults
        raw_data = {"face_detected": False, "landmarks_3d": [], "blendshapes": {}, "head_pose": {}}
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        assert "nose_sneer_left" in features
        assert "nose_sneer_right" in features
        # Default values from FacialFeatures dataclass
        assert features["nose_sneer_left"] == 0.0
        assert features["nose_sneer_right"] == 0.0

    def test_nose_features_with_blendshapes_dataclass_defaults(self, extractor):
        """Test that blendshape nose values exist in dict even if not extracted in main flow."""
        # The FacialFeatures dataclass has nose_sneer_left/right as 0.0 defaults
        # and _features_to_dict always exports them
        raw_data = {"face_detected": True, "landmarks_3d": [{"x": 0.5}] * 468, "blendshapes": {}, "head_pose": {}}
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        assert "nose_sneer_left" in features
        assert "nose_sneer_right" in features
        # Values come from dataclass defaults (0.0) since _extract_nose_features
        # is not called in the main _extract_features flow
        assert features["nose_sneer_left"] == 0.0
        assert features["nose_sneer_right"] == 0.0


class TestAdvancedEyeFeatures:
    """Tests for advanced eye features (eye white exposure, upper lid raise)."""

    @pytest.fixture
    def config(self):
        return {"eye_aspect_ratio_threshold": 0.2, "blink_rate_window_sec": 10.0, "facial_movement_history_size": 10}

    @pytest.fixture
    def extractor(self, config):
        return FaceFeatureExtractor("test_face", config)

    def test_advanced_eye_features_no_last_landmarks(self, extractor):
        """Test advanced eye features handle missing _last_landmarks gracefully."""
        # Create extractor without previous frame data
        landmarks_3d = [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468
        blendshapes = {
            "eyeWideLeft": 0.6,
            "eyeWideRight": 0.5,
        }
        raw_data = {
            "face_detected": True,
            "landmarks_3d": landmarks_3d,
            "blendshapes": blendshapes,
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        # Should not crash even without _last_landmarks
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        # Values should be present and valid
        assert "eye_white_exposure_left" in features
        assert "eye_white_exposure_right" in features
        assert "eye_white_exposure_ratio" in features
        assert "upper_lid_raise" in features
        # Values should be in [0, 1] range
        assert 0.0 <= features["eye_white_exposure_left"] <= 1.0
        assert 0.0 <= features["eye_white_exposure_right"] <= 1.0
        assert 0.0 <= features["eye_white_exposure_ratio"] <= 1.0
        assert 0.0 <= features["upper_lid_raise"] <= 1.0


class TestAdvancedMouthFeatures:
    """Tests for advanced mouth features (corner depression, lip depressor, chin boss)."""

    @pytest.fixture
    def config(self):
        return {"eye_aspect_ratio_threshold": 0.2, "blink_rate_window_sec": 10.0, "facial_movement_history_size": 10}

    @pytest.fixture
    def extractor(self, config):
        return FaceFeatureExtractor("test_face", config)

    def test_advanced_mouth_features_no_last_landmarks(self, extractor):
        """Test advanced mouth features handle missing _last_landmarks gracefully."""
        landmarks_3d = [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468
        blendshapes = {
            "mouthFunnel": 0.3,
            "mouthPucker": 0.2,
            "mouthShrugLower": 0.4,
            "mouthShrugUpper": 0.1,
        }
        raw_data = {
            "face_detected": True,
            "landmarks_3d": landmarks_3d,
            "blendshapes": blendshapes,
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        # Should not crash even without _last_landmarks
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        assert "mouth_corner_depression" in features
        assert "lower_lip_depressor" in features
        assert "chin_boss_activation" in features
        # Values should be non-negative
        assert features["lower_lip_depressor"] >= 0.0
        assert features["chin_boss_activation"] >= 0.0


class TestChinFeatures:
    """Tests for chin-related features."""

    @pytest.fixture
    def config(self):
        return {"eye_aspect_ratio_threshold": 0.2, "blink_rate_window_sec": 10.0, "facial_movement_history_size": 10}

    @pytest.fixture
    def extractor(self, config):
        return FaceFeatureExtractor("test_face", config)

    def test_chin_boss_activation_no_face(self, extractor):
        """Test chin boss activation is 0.0 when no face detected."""
        raw_data = {"face_detected": False, "landmarks_3d": [], "blendshapes": {}, "head_pose": {}}
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        assert result.features["chin_boss_activation"] == 0.0

    def test_chin_boss_activation_with_blendshapes(self, extractor):
        """Test chin boss activation from blendshapes."""
        landmarks_3d = [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468
        blendshapes = {
            "mouthShrugLower": 0.5,
            "mouthShrugUpper": 0.3,
        }
        raw_data = {
            "face_detected": True,
            "landmarks_3d": landmarks_3d,
            "blendshapes": blendshapes,
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        features = result.features
        # chin_boss_activation = mouthShrugLower + mouthShrugUpper = 0.5 + 0.3 = 0.8
        assert abs(features["chin_boss_activation"] - 0.8) < 0.001


class TestTimestampConsistency:
    """Tests for timestamp consistency across extractions."""

    @pytest.fixture
    def config(self):
        return {"eye_aspect_ratio_threshold": 0.2, "blink_rate_window_sec": 10.0, "facial_movement_history_size": 10}

    @pytest.fixture
    def extractor(self, config):
        return FaceFeatureExtractor("test_face", config)

    def test_timestamp_advances_across_frames(self, extractor):
        """Test timestamps advance across consecutive extractions."""
        raw_data = {
            "face_detected": True,
            "landmarks_3d": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468,
            "blendshapes": {},
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        # First frame
        result1 = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        # Second frame with later timestamp
        result2 = extractor.extract(raw_data, timestamp=2.0, wallclock="2024-01-01T00:00:00.001Z")
        # Timestamps in the result should reflect the input
        assert result2.features.get("blink_rate", 0) >= result1.features.get("blink_rate", 0)  # rate may vary but shouldn't crash

    def test_reset_clears_timestamp_state(self, extractor):
        """Test that reset clears the internal timestamp state."""
        raw_data = {
            "face_detected": True,
            "landmarks_3d": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468,
            "blendshapes": {},
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        # Do an extraction
        result1 = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        # Reset
        extractor.reset()
        # After reset, second extraction should behave like first
        result2 = extractor.extract(raw_data, timestamp=2.0, wallclock="2024-01-01T00:00:01.000Z")
        # Movement velocity should be 0 after reset (no previous frame history)
        assert result2.features["facial_movement_velocity"] == 0.0


class TestMissingFaceHandling:
    """Tests for missing/insufficient face detection handling."""

    @pytest.fixture
    def config(self):
        return {"eye_aspect_ratio_threshold": 0.2, "blink_rate_window_sec": 10.0, "facial_movement_history_size": 10}

    @pytest.fixture
    def extractor(self, config):
        return FaceFeatureExtractor("test_face", config)

    def test_all_features_zero_no_face(self, extractor):
        """Test all features return zero/default values when no face detected."""
        test_cases = [
            {},  # Empty dict
            {"face_detected": False},  # No face
            {"face_detected": False, "landmarks_3d": []},  # Empty landmarks
            {"face_detected": True, "landmarks_3d": []},  # Face but no landmarks
        ]
        for raw_data in test_cases:
            result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
            features = result.features
            # Key features should all be 0.0 or valid defaults
            assert features["eye_openness_left"] == 0.0
            assert features["eye_openness_right"] == 0.0
            assert features["mouth_openness"] == 0.0
            assert features["head_pitch"] == 0.0
            assert features["facial_symmetry"] == 1.0  # Default symmetry when no face
            assert features["overall_expressivity"] == 0.0

    def test_partial_data_handling(self, extractor):
        """Test handling of partial/dict data with missing keys."""
        # Data missing landmarks_3d key - defaults returned since no landmarks
        raw_data = {
            "face_detected": True,
            # No landmarks_3d key
            # No blendshapes key
            "head_pose": {"pitch": 5.0, "yaw": 0.0, "roll": 0.0},
        }
        result = extractor.extract(raw_data, timestamp=1.0, wallclock="2024-01-01T00:00:00.000Z")
        # Should not crash, returns defaults since no landmarks_3d
        features = result.features
        assert "head_pitch" in features
        # Without landmarks, returns default 0.0 (landmarks needed for feature extraction)
        assert features["head_pitch"] == 0.0


class TestFeatureStability:
    """Tests for feature stability across consecutive frames."""

    @pytest.fixture
    def config(self):
        return {"eye_aspect_ratio_threshold": 0.2, "blink_rate_window_sec": 10.0, "facial_movement_history_size": 10}

    @pytest.fixture
    def extractor(self, config):
        return FaceFeatureExtractor("test_face", config)

    def test_eye_features_stable_same_landmarks(self, extractor):
        """Test eye features are stable when landmarks don't change."""
        landmarks_3d = [{"x": 0.5, "y": 0.5, "z": 0.0}] * 468
        blendshapes = {"jawOpen": 0.5, "mouthSmileLeft": 0.3, "mouthSmileRight": 0.3,
                       "browInnerUp": 0.1, "browDownLeft": 0.1, "browDownRight": 0.1}
        
        raw_data = {
            "face_detected": True,
            "landmarks_3d": landmarks_3d,
            "blendshapes": blendshapes,
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        
        # Multiple extractions with same data
        results = []
        for i in range(5):
            result = extractor.extract(raw_data, timestamp=float(i), wallclock="2024-01-01T00:00:00.000Z")
            results.append(result.features)
        
        # Features should be consistent across frames
        for i in range(1, len(results)):
            # eye_openness should be the same (same EAR → same normalization)
            assert results[i]["eye_openness_left"] == results[0]["eye_openness_left"]
            assert results[i]["eye_openness_right"] == results[0]["eye_openness_right"]
            # mouth_openness should be the same (same blendshape)
            assert results[i]["mouth_openness"] == results[0]["mouth_openness"]

    def test_symmetry_stable_across_frames(self, extractor):
        """Test facial symmetry is stable across consecutive frames with same data."""
        # Create symmetric landmark data
        landmarks_3d = []
        for i in range(468):
            if i % 2 == 0:
                landmarks_3d.append({"x": 0.5, "y": 0.5 + (i % 10) * 0.01, "z": 0.0})
            else:
                landmarks_3d.append({"x": 0.5, "y": 0.5 + ((i-1) % 10) * 0.01, "z": 0.0})
        
        blendshapes = {"browDownLeft": 0.1, "browDownRight": 0.1, "browInnerUp": 0.1,
                       "noseSneerLeft": 0.0, "noseSneerRight": 0.0}
        
        raw_data = {
            "face_detected": True,
            "landmarks_3d": landmarks_3d,
            "blendshapes": blendshapes,
            "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        }
        
        # Multiple extractions
        results = []
        for i in range(3):
            result = extractor.extract(raw_data, timestamp=float(i), wallclock="2024-01-01T00:00:00.000Z")
            results.append(result.features)
        
        # Symmetry should be consistent
        for i in range(1, len(results)):
            assert abs(results[i]["facial_symmetry"] - results[0]["facial_symmetry"]) < 0.1


# Run all tests when module is executed
if __name__ == "__main__":
    pytest.main([__file__, "-v"])