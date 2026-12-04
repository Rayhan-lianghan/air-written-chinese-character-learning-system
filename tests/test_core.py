"""Focused tests for authentication, AI parsing, camera, and UI helpers."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import threading
import unittest
from collections import deque
from dataclasses import replace
from types import SimpleNamespace
from typing import Awaitable, Callable, cast
from unittest.mock import Mock, patch

import flet as ft
import numpy as np
from PIL import Image, ImageDraw

from ai_engine import AIEngine, AIEngineError, Evaluation
from auth import AuthService, AuthenticationError, hash_password, verify_password
from config import get_settings
from camera_vision import CameraStatus, CameraVision
from db import Database
import main as app_main
from main import (
    _drawing_preview_base64,
    _median_face_embedding,
    _placeholder_image_base64,
)


class AuthenticationTests(unittest.TestCase):
    # Confirm bcrypt hashes are stored and that only the matching password verifies.
    def test_password_hash_is_bcrypt_and_verifies(self) -> None:
        password_hash = hash_password("ChineseStudy!42")
        self.assertTrue(password_hash.startswith("$2b$"))
        self.assertTrue(verify_password("ChineseStudy!42", password_hash))
        self.assertFalse(verify_password("incorrect", password_hash))

    # Check both the minimum account-password length and bcrypt's UTF-8 byte limit.
    def test_password_limits_match_bcrypt_byte_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 8"):
            hash_password("short")
        with self.assertRaisesRegex(ValueError, "72 UTF-8 bytes"):
            hash_password("界" * 25)

    # Ensure only equal-length vectors within the configured distance threshold match.
    def test_face_match_checks_vector_length_and_distance(self) -> None:
        vector = [0.0] * 300
        database = Mock()
        database.get_user_face_embeddings.return_value = [vector]
        service = AuthService(database, get_settings())
        self.assertTrue(service.verify_face(7, vector))
        self.assertFalse(service.verify_face(7, [1.0] * 300))
        database.get_user_face_embeddings.return_value = [[0.0] * 299]
        self.assertFalse(service.verify_face(7, vector))

    # Verify a face update replaces only the selected account's templates after validation.
    def test_replace_face_validates_and_replaces_account_templates(self) -> None:
        database = Mock()
        service = AuthService(database, get_settings())
        vector = [0.1] * 300

        service.replace_face(7, vector)

        database.replace_face_embeddings.assert_called_once_with(7, vector)
        with self.assertRaisesRegex(ValueError, "Face vector is incomplete"):
            service.replace_face(7, [0.1] * 299)
        database.replace_face_embeddings.assert_called_once()

    # Require one unique nearest account so overlapping face templates cannot log in ambiguously.
    def test_identify_face_returns_only_a_unique_matching_account(self) -> None:
        vector = [0.0] * 300
        database = Mock()
        database.get_face_login_candidates.return_value = [
            {"user_id": 7, "username": "learner", "embedding": vector},
            {"user_id": 8, "username": "other", "embedding": [1.0] + vector[1:]},
        ]
        service = AuthService(database, get_settings())
        self.assertEqual(service.identify_face(vector), {"id": 7, "username": "learner"})

        database.get_face_login_candidates.return_value.append(
            {"user_id": 9, "username": "ambiguous", "embedding": vector}
        )
        self.assertIsNone(service.identify_face(vector))

    # Empty enrollment data must not identify any account.
    def test_identify_face_rejects_unmatched_face(self) -> None:
        database = Mock()
        database.get_face_login_candidates.return_value = []
        service = AuthService(database, get_settings())
        self.assertIsNone(service.identify_face([0.0] * 300))

    # Rotate a synthetic landmark set and confirm canonicalization keeps the account match stable.
    def test_face_login_normalizes_camera_roll(self) -> None:
        landmarks = [
            SimpleNamespace(
                x=0.5 + 0.28 * math.cos(index * 0.071),
                y=0.5 + 0.36 * math.sin(index * 0.071),
                z=0.04 * math.sin(index * 0.037),
            )
            for index in range(468)
        ]
        landmarks[33] = SimpleNamespace(x=0.4, y=0.44, z=0.01)
        landmarks[263] = SimpleNamespace(x=0.6, y=0.44, z=-0.01)
        angle = math.radians(28)
        cosine = math.cos(angle)
        sine = math.sin(angle)
        rotated_landmarks = [
            SimpleNamespace(
                x=0.5 + (point.x - 0.5) * cosine - (point.y - 0.5) * sine,
                y=0.5 + (point.x - 0.5) * sine + (point.y - 0.5) * cosine,
                z=point.z,
            )
            for point in landmarks
        ]
        enrolled = CameraVision._face_vector(landmarks)
        current = CameraVision._face_vector(rotated_landmarks)
        database = Mock()
        database.get_face_login_candidates.return_value = [
            {"user_id": 7, "username": "learner", "embedding": enrolled}
        ]
        service = AuthService(
            database,
            replace(get_settings(), face_match_threshold=0.55),
        )

        self.assertEqual(service.identify_face(current), {"id": 7, "username": "learner"})

    # Unknown usernames use the same authentication failure path as invalid passwords.
    def test_login_does_not_accept_unknown_username(self) -> None:
        database = Mock()
        database.get_user_by_username.return_value = None
        service = AuthService(database)
        with self.assertRaises(AuthenticationError):
            service.login("missing", "a password")


class AIParsingTests(unittest.TestCase):
    # Nested PaddleOCR output should return the recognized text with the strongest confidence.
    def test_paddle_ocr_text_is_selected_by_confidence(self) -> None:
        result = [
            [
                [[0, 0], [1, 0], [1, 1], [0, 1]],
                ("字", 0.72),
            ],
            [
                [[2, 0], [3, 0], [3, 1], [2, 1]],
                ("学", 0.94),
            ],
        ]
        self.assertEqual(AIEngine._first_recognized_text(result), "学")

    # An empty drawing is rejected before optional OCR dependencies are initialized.
    def test_empty_submission_is_rejected_before_model_loading(self) -> None:
        engine = AIEngine()
        with self.assertRaisesRegex(ValueError, "drawing is empty"):
            engine.evaluate(b"", "学", mode="offline")

    # Missing OCR results produce an explicit empty recognition rather than an exception.
    def test_empty_ocr_result_is_explicit(self) -> None:
        self.assertEqual(AIEngine._first_recognized_text(None), "")

    # A configured, reachable cloud path should be called once and return its evaluation.
    def test_auto_mode_uses_dashscope_when_configured_and_reachable(self) -> None:
        engine = AIEngine(
            replace(
                get_settings(),
                ai_mode="auto",
                dashscope_api_key="test-key",
            )
        )
        expected = Evaluation("学", "Online feedback", True, "Online Qwen2.5-VL")
        with (
            patch.object(engine, "is_internet_available", return_value=True),
            patch.object(engine, "_evaluate_online", return_value=expected) as online,
        ):
            result = engine.evaluate(b"submitted image", "学")

        self.assertEqual(result, expected)
        online.assert_called_once_with(b"submitted image", "学")

    # An online engine error in automatic mode should invoke the offline fallback.
    def test_auto_mode_falls_back_to_paddle_after_dashscope_error(self) -> None:
        engine = AIEngine(
            replace(
                get_settings(),
                ai_mode="auto",
                dashscope_api_key="test-key",
            )
        )
        expected = Evaluation("学", "Offline feedback", True, "Offline PaddleOCR")
        with (
            patch.object(engine, "is_internet_available", return_value=True),
            patch.object(
                engine,
                "_evaluate_online",
                side_effect=AIEngineError("DashScope request timed out."),
            ),
            patch.object(engine, "_evaluate_offline", return_value=expected) as offline,
        ):
            result = engine.evaluate(b"submitted image", "学")

        self.assertEqual(result, expected)
        offline.assert_called_once_with(b"submitted image", "学")


class UIPlaceholderTests(unittest.TestCase):
    # Verify the generated camera fallback is a decodable PNG with the expected dimensions.
    def test_camera_placeholder_is_a_valid_png(self) -> None:
        image_bytes = base64.b64decode(_placeholder_image_base64("No camera"))
        with Image.open(io.BytesIO(image_bytes)) as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.size, (480, 340))

    # A full, consistent face sample window should produce a coordinate-wise median vector.
    def test_face_descriptor_uses_median_of_consistent_samples(self) -> None:
        sample_count = app_main.FACE_SAMPLE_COUNT
        samples = [
            (float(index), 10.0, 3.0)
            for index in range(sample_count)
        ]
        samples[0] = (100.0, 100.0, 3.0)
        self.assertIsNone(_median_face_embedding(samples[:-1]))
        self.assertEqual(
            _median_face_embedding(samples),
            (float(sample_count // 2 + 1), 10.0, 3.0),
        )
        self.assertIsNone(_median_face_embedding([*samples[:-1], (1.0, 2.0)]))

    # The live cursor belongs to the preview only and must not alter saved drawing bytes.
    def test_canvas_cursor_is_visible_but_not_added_to_saved_drawing(self) -> None:
        canvas = Image.new("RGB", (80, 60), "#111827")
        source = io.BytesIO()
        canvas.save(source, format="PNG")
        drawing = source.getvalue()

        preview = Image.open(
            io.BytesIO(base64.b64decode(_drawing_preview_base64(drawing, (0.5, 0.5), True)))
        )
        saved = Image.open(io.BytesIO(drawing))

        self.assertEqual(preview.getpixel((40, 30)), (37, 99, 235))
        self.assertEqual(saved.getpixel((40, 30)), (17, 24, 39))
        self.assertEqual(
            _drawing_preview_base64(drawing, None, False),
            base64.b64encode(drawing).decode("ascii"),
        )


class LoginFlowTests(unittest.TestCase):
    # Disconnect cleanup is awaited because it stops the async camera task.
    def test_disconnect_cleanup_uses_async_flet_handler(self) -> None:
        page, _controls = self._render_login(Mock())

        self.assertTrue(asyncio.iscoroutinefunction(page.on_disconnect))

    class FakePage:
        # Provide only the Flet page surface exercised by route and login callbacks.
        on_route_change: Callable[[object], None]

        def __init__(self) -> None:
            self.window = SimpleNamespace()
            self.views = []
            self.route = "/"
            self.tasks: list[
                tuple[Callable[..., object], tuple[object, ...], dict[str, object]]
            ] = []

        def go(self, route: str) -> None:
            self.route = route
            self.on_route_change(None)

        def update(self) -> None:
            pass

        def open(self, _control) -> None:
            pass

        def run_task(
            self,
            handler: Callable[..., object],
            *args: object,
            **kwargs: object,
        ) -> None:
            self.tasks.append((handler, args, kwargs))

    @staticmethod
    def _collect_controls(root: object) -> list[object]:
        # Walk nested Flet content once, guarding against shared controls and cycles.
        controls: list[object] = []
        stack: list[object] = [root]
        seen: set[int] = set()
        while stack:
            control = stack.pop()
            if id(control) in seen:
                continue
            seen.add(id(control))
            controls.append(control)
            content = getattr(control, "content", None)
            if isinstance(content, ft.Control):
                stack.append(content)
            stack.extend(getattr(control, "controls", []) or [])
        return controls

    @staticmethod
    def _render_login(
        auth_service: Mock,
        database: Mock | None = None,
    ) -> tuple["LoginFlowTests.FakePage", list[object]]:
        # Replace external services with mocks, then build the real login route.
        page = LoginFlowTests.FakePage()
        database_service = database if database is not None else Mock()
        with (
            patch.object(app_main, "Database", return_value=database_service),
            patch.object(app_main, "AuthService", return_value=auth_service),
            patch.object(app_main, "AIEngine", return_value=Mock()),
            patch.object(app_main, "get_settings", return_value=get_settings()),
        ):
            app_main.main(cast(ft.Page, page))

        return page, LoginFlowTests._collect_controls(page.views[-1])

    @staticmethod
    def _find_button(
        controls: list[object],
        label: str,
    ) -> ft.ElevatedButton | ft.TextButton | ft.OutlinedButton:
        # Resolve controls by visible label so flow tests exercise user-facing actions.
        for control in controls:
            if isinstance(control, (ft.ElevatedButton, ft.OutlinedButton)) and control.text == label:
                return control
            if isinstance(control, ft.TextButton) and control.text == label:
                return control
        raise AssertionError(f"Button {label!r} was not found.")

    @staticmethod
    def _click(button: ft.ElevatedButton | ft.TextButton | ft.OutlinedButton) -> None:
        # Invoke a synchronous control callback with the event shape used by Flet.
        callback = button.on_click
        if callback is None:
            raise AssertionError("Expected button callback.")
        cast(Callable[..., object], callback)(None)

    @staticmethod
    def _submit(button: ft.ElevatedButton | ft.TextButton | ft.OutlinedButton) -> None:
        # Run async button callbacks to completion in the test's event loop.
        callback = button.on_click
        if callback is None:
            raise AssertionError("Expected button callback.")

        async def submit() -> None:
            result = cast(Callable[..., object], callback)(None)
            await cast(Awaitable[None], result)

        asyncio.run(submit())

    # Signup should expose the expected fields, register the user, and require face enrollment.
    def test_login_landing_page_exposes_face_password_and_signup(self) -> None:
        auth_service = Mock()
        auth_service.register.return_value = 23
        page, controls = self._render_login(auth_service)

        face_button = self._find_button(controls, "Look at camera to sign in")
        password_button = self._find_button(controls, "Use password instead")
        create_button = self._find_button(controls, "Create new account")
        self.assertTrue(face_button.visible)
        self.assertTrue(password_button.visible)
        self.assertTrue(create_button.visible)

        self._click(create_button)
        fields = {
            control.label: control
            for control in controls
            if isinstance(control, ft.TextField)
        }
        self.assertTrue(fields["Confirm password"].visible)
        fields["Username"].value = "rayhan"
        fields["Password"].value = "StudyPass!42"
        fields["Confirm password"].value = "StudyPass!42"

        create_action = self._find_button(controls, "Create account and enroll face")
        self._submit(create_action)
        auth_service.register.assert_called_once_with("rayhan", "StudyPass!42")
        self.assertEqual(page.route, "/face")

    # Password login should authenticate, mount the workspace, and expose its camera controls.
    def test_password_sign_in_opens_workspace(self) -> None:
        auth_service = Mock()
        auth_service.login.return_value = {"id": 9, "username": "rayhan"}
        page, controls = self._render_login(auth_service)

        password_choice = self._find_button(controls, "Use password instead")
        self._click(password_choice)
        fields = {
            control.label: control
            for control in controls
            if isinstance(control, ft.TextField)
        }
        fields["Username"].value = "rayhan"
        fields["Password"].value = "StudyPass!42"

        sign_in_button = self._find_button(controls, "Sign in with password")
        self._submit(sign_in_button)
        auth_service.login.assert_called_once_with("rayhan", "StudyPass!42")
        self.assertEqual(page.route, "/workspace")
        rendered_text = []
        stack: list[object] = [page.views[-1]]
        seen: set[int] = set()
        while stack:
            control = stack.pop()
            if id(control) in seen:
                continue
            seen.add(id(control))
            if isinstance(control, ft.Text):
                rendered_text.append(control.value or "")
            content = getattr(control, "content", None)
            if isinstance(content, ft.Control):
                stack.append(content)
            stack.extend(getattr(control, "controls", []) or [])
        self.assertTrue(any("TOUCH 3 FINGERTIPS TO WRITE" in value for value in rendered_text))
        self.assertTrue(
            any(
                "Thumb: orange · Index: blue · Middle: magenta" in value
                for value in rendered_text
            )
        )
        self.assertFalse(any("PEACE TO SUBMIT" in value for value in rendered_text))
        self.assertFalse(any("FLAT HAND TO CLEAR" in value for value in rendered_text))
        workspace_controls = self._collect_controls(page.views[-1])
        self._find_button(workspace_controls, "Submit drawing")
        self._find_button(workspace_controls, "Clear canvas")
        workspace = page.views[-1].controls[0]
        self.assertEqual(
            workspace.horizontal_alignment,
            ft.CrossAxisAlignment.STRETCH,
        )
        writing_stack = next(
            control for control in workspace_controls if isinstance(control, ft.Stack)
        )
        self.assertTrue(
            any(
                isinstance(control, ft.Container)
                and control.right == 16
                and control.bottom == 16
                for control in writing_stack.controls
            )
        )
        camera_panel = next(
            control
            for control in writing_stack.controls
            if isinstance(control, ft.Container) and control.right == 16
        )
        self.assertEqual(camera_panel.width, 300)
        self._click(self._find_button(workspace_controls, "Enlarge preview"))
        self.assertEqual(camera_panel.width, 420)
        self.assertEqual(camera_panel.height, 340)
        self._click(self._find_button(workspace_controls, "Compact preview"))
        self.assertEqual(camera_panel.width, 300)

        self._click(self._find_button(workspace_controls, "Face setup"))
        face_controls = self._collect_controls(page.views[-1])
        self._find_button(face_controls, "Update / replace face profile")

    # Dashboard navigation should mount first, then load one page of records asynchronously.
    def test_dashboard_loads_after_mount_and_pages_history(self) -> None:
        auth_service = Mock()
        auth_service.login.return_value = {"id": 9, "username": "rayhan"}
        database = Mock()
        database.get_practice_records.return_value = []
        database.get_dashboard_stats.return_value = {
            "summary": {"total": 0, "correct": 0, "wrong": 0},
            "trend": [],
        }
        database.list_artworks.return_value = []
        page, controls = self._render_login(auth_service, database)
        mounted_during_load: list[bool] = []
        first_page = [
            {
                "id": index,
                "target_char": "学",
                "recognized_char": "学",
                "ai_feedback": "Good work",
                "is_correct": True,
                "timestamp": "2026-12-01",
            }
            for index in range(51)
        ]

        def read_history(*_args, **kwargs):
            mounted_during_load.append(
                page.route == "/dashboard" and bool(page.views)
            )
            return first_page if kwargs["offset"] == 0 else []

        database.get_practice_records.side_effect = read_history

        self._click(self._find_button(controls, "Use password instead"))
        fields = {
            control.label: control
            for control in controls
            if isinstance(control, ft.TextField)
        }
        fields["Username"].value = "rayhan"
        fields["Password"].value = "StudyPass!42"
        self._submit(self._find_button(controls, "Sign in with password"))

        workspace_controls = self._collect_controls(page.views[-1])
        page.tasks.clear()
        self._click(self._find_button(workspace_controls, "Dashboard"))

        self.assertEqual(page.route, "/dashboard")
        self.assertEqual(len(page.tasks), 1)
        loader, args, kwargs = page.tasks[0]

        async def run_loader() -> None:
            await cast(Awaitable[None], loader(*args, **kwargs))

        asyncio.run(run_loader())
        self.assertEqual(mounted_during_load, [True])
        database.get_practice_records.assert_called_once_with(
            9,
            date_from=None,
            date_to=None,
            target_search=None,
            limit=51,
            offset=0,
        )
        database.list_artworks.assert_called_once_with(9, limit=21, offset=0)

        dashboard_controls = self._collect_controls(page.views[-1])
        next_page = self._find_button(dashboard_controls, "Next records")
        self.assertFalse(next_page.disabled)
        self._submit(next_page)
        self.assertEqual(mounted_during_load, [True, True])
        self.assertEqual(database.get_practice_records.call_count, 2)
        self.assertEqual(
            database.get_practice_records.call_args_list[1].kwargs["offset"],
            50,
        )
        self.assertTrue(self._find_button(dashboard_controls, "Next records").disabled)

    # Face login should retry a miss with later stable samples before accepting a match.
    def test_face_sign_in_retries_a_miss_before_timing_out(self) -> None:
        matched_user = {"id": 9, "username": "rayhan"}
        auth_service = Mock()
        auth_service.identify_face.side_effect = [None, matched_user]
        page, controls = self._render_login(auth_service)

        class FakeCamera:
            status = CameraStatus.CONNECTED

            def process_frame(self) -> SimpleNamespace:
                return SimpleNamespace(
                    camera_base64=None,
                    face_embedding=tuple(float(index) for index in range(300)),
                )

            def close(self) -> None:
                pass

        face_button = self._find_button(controls, "Look at camera to sign in")
        with patch.object(app_main, "CameraVision", return_value=FakeCamera()):
            self._submit(face_button)

        self.assertEqual(auth_service.identify_face.call_count, 2)
        self.assertEqual(page.route, "/workspace")


class CameraDependencyTests(unittest.TestCase):
    # Missing optional MediaPipe solutions should surface as a clear unavailable status.
    def test_missing_solutions_modules_are_reported_as_unavailable(self) -> None:
        with (
            patch("camera_vision.hands", None),
            patch("camera_vision.face_mesh", None),
            patch("camera_vision._IMPORT_ERROR", None),
        ):
            camera = CameraVision(camera_index=0)
        self.assertEqual(camera.status, CameraStatus.UNAVAILABLE)


class CameraDrawingTests(unittest.TestCase):
    # Construct only the pen-filter state needed for drawing unit tests.
    @staticmethod
    def _tracker_for_tip_tests() -> tuple[CameraVision, Mock]:
        camera = CameraVision.__new__(CameraVision)
        camera._pinch_active = False
        camera._last_tip_position = None
        camera._tip_samples = deque(maxlen=CameraVision.TIP_FILTER_WINDOW)
        draw_tip = Mock()
        camera._draw_tip = draw_tip
        camera._last_point = None
        return camera, draw_tip

    # Generate a deterministic 21-point hand skeleton with adjustable grip and finger pose.
    @staticmethod
    def _hand_landmarks(*, pinch_distance: float = 0.04, extended: tuple[int, ...] = ()):
        landmarks = [SimpleNamespace(x=0.5, y=0.6, z=0.0) for _ in range(21)]
        landmarks[5].x = 0.4
        landmarks[5].y = 0.5
        landmarks[17].x = 0.6
        landmarks[17].y = 0.5
        for finger_index, tip_index, joint_index in [
            (0, 8, 6),
            (1, 12, 10),
            (2, 16, 14),
            (3, 20, 18),
        ]:
            landmarks[tip_index].y = 0.4 if finger_index in extended else 0.6
            landmarks[joint_index].y = 0.5
        landmarks[4].x = landmarks[12].x - pinch_distance
        landmarks[4].y = landmarks[12].y
        landmarks[4].z = landmarks[12].z
        return landmarks

    # Low-confidence landmarks must be ignored, while a confident handedness score is accepted.
    def test_low_confidence_hand_detections_are_ignored(self) -> None:
        class Classification:
            score: float

            def __init__(self, score: float) -> None:
                self.score = score

        class Handedness:
            classification: list[Classification]

            def __init__(self, score: float) -> None:
                self.classification = [Classification(score)]

        class Result:
            multi_hand_landmarks = None
            multi_handedness: list[Handedness]

            def __init__(self, score: float) -> None:
                self.multi_handedness = [Handedness(score)]

        self.assertFalse(CameraVision._has_confident_hand(Result(0.60)))
        self.assertTrue(CameraVision._has_confident_hand(Result(0.90)))

    # Workspace tracking should skip face inference when face data is not needed.
    def test_workspace_frame_skips_face_mesh_to_prioritize_hand_tracking(self) -> None:
        camera = CameraVision.__new__(CameraVision)
        camera._status = CameraStatus.CONNECTED
        camera._capture = Mock()
        camera._capture.read.return_value = (True, np.zeros((32, 48, 3), dtype=np.uint8))
        camera._hands = Mock()
        camera._hands.process.return_value = SimpleNamespace(multi_hand_landmarks=None)
        camera._face_mesh = Mock()
        camera._lock = threading.RLock()
        camera._has_drawing = False
        camera._tip_samples = deque(maxlen=CameraVision.TIP_FILTER_WINDOW)

        frame = camera.process_frame(include_preview=False, track_face=False)

        camera._face_mesh.process.assert_not_called()
        self.assertEqual(frame.status, CameraStatus.CONNECTED)
        self.assertIsNone(frame.camera_base64)
        self.assertEqual(frame.drawing_png, b"")
        self.assertIsNone(frame.face_embedding)

    # Three-tip contact activates the pen, and the index fingertip supplies the writing point.
    def test_three_fingertip_contact_activates_pen_and_index_tip_writes(self) -> None:
        camera, draw_tip = self._tracker_for_tip_tests()
        pinched = self._hand_landmarks(pinch_distance=0.04)
        pinched[8].x = 0.51
        separated = self._hand_landmarks(pinch_distance=0.16)

        self.assertEqual(CameraVision._classify_hand_pose(pinched), "pinch")
        self.assertTrue(camera._is_pen_down(pinched))
        self.assertTrue(camera._track_tip((pinched[8].x, pinched[8].y)))
        self.assertEqual(draw_tip.call_args.args[0], (pinched[8].x, pinched[8].y))
        self.assertFalse(camera._is_pen_down(separated))
        camera._reset_tip_tracking()
        self.assertFalse(camera._pinch_active)
        self.assertEqual(draw_tip.call_count, 1)

    # Separating any member of the thumb/index/middle grip must immediately lift the pen.
    def test_removing_any_fingertip_from_grip_lifts_pen(self) -> None:
        for removed_tip in (4, 8, 12):
            camera, _draw_tip = self._tracker_for_tip_tests()
            grip = self._hand_landmarks(pinch_distance=0.04)
            separated = self._hand_landmarks(pinch_distance=0.04)
            separated[removed_tip].x = 0.85

            self.assertTrue(camera._is_pen_down(grip))
            self.assertFalse(camera._is_pen_down(separated))
            self.assertFalse(camera._pinch_active)

    # A triangular fingertip cluster should pass the normalized contact threshold.
    def test_clustered_triangle_of_fingertips_activates_pen(self) -> None:
        camera, _draw_tip = self._tracker_for_tip_tests()
        landmarks = self._hand_landmarks(pinch_distance=0.05)
        landmarks[4].x, landmarks[4].y = 0.45, 0.5
        landmarks[8].x, landmarks[8].y = 0.55, 0.5
        landmarks[12].x, landmarks[12].y = 0.5, 0.5866025403784438

        contact_ratio = CameraVision._pen_contact_ratio(landmarks)

        self.assertAlmostEqual(contact_ratio, 0.1 / (math.sqrt(3) * 0.2))
        self.assertTrue(camera._is_pen_down(landmarks))

    # Rotating the hand in 3D should preserve the relative three-tip contact measurement.
    def test_three_fingertip_contact_ratio_is_stable_when_hand_rotates(self) -> None:
        landmarks = self._hand_landmarks(pinch_distance=0.05)
        expected_ratio = CameraVision._pen_contact_ratio(landmarks)
        angle = math.radians(55)
        cosine = math.cos(angle)
        sine = math.sin(angle)
        rotated = [
            SimpleNamespace(
                x=point.x * cosine + point.z * sine,
                y=point.y,
                z=-point.x * sine + point.z * cosine,
            )
            for point in landmarks
        ]

        self.assertAlmostEqual(CameraVision._pen_contact_ratio(rotated), expected_ratio)

    # Hysteresis keeps a near-threshold grip active until the wider release boundary is crossed.
    def test_pinch_hysteresis_avoids_pen_flicker_near_touch_threshold(self) -> None:
        camera, _draw_tip = self._tracker_for_tip_tests()
        first = self._hand_landmarks(pinch_distance=0.08)
        second = self._hand_landmarks(pinch_distance=0.10)
        self.assertTrue(camera._is_pen_down(first))
        self.assertTrue(camera._is_pen_down(second))
        self.assertFalse(camera._is_pen_down(self._hand_landmarks(pinch_distance=0.14)))

    # Open-palm and peace poses remain informational and do not clear or submit the canvas.
    def test_open_palm_and_peace_do_not_control_pen_or_canvas(self) -> None:
        open_palm = self._hand_landmarks(pinch_distance=0.16, extended=(0, 1, 2, 3))
        peace = self._hand_landmarks(pinch_distance=0.16, extended=(0, 1))
        peace[8].y = 0.4
        closed_hand = self._hand_landmarks(pinch_distance=0.16)

        self.assertEqual(CameraVision._classify_hand_pose(open_palm), "hand")
        self.assertEqual(CameraVision._classify_hand_pose(peace), "hand")
        self.assertEqual(CameraVision._classify_hand_pose(closed_hand), "closed_hand")

        pinched_open_hand = self._hand_landmarks(extended=(0, 1, 2, 3))
        self.assertEqual(CameraVision._classify_hand_pose(pinched_open_hand), "pinch")

        pinched_with_middle_extended = self._hand_landmarks(
            pinch_distance=0.04,
            extended=(1,),
        )
        pinched_with_middle_extended[8].y = 0.4
        self.assertEqual(
            CameraVision._classify_hand_pose(pinched_with_middle_extended),
            "pinch",
        )

        camera = CameraVision.__new__(CameraVision)
        for pose in (open_palm, peace, closed_hand):
            camera._pinch_active = False
            self.assertFalse(camera._is_pen_down(pose))
            self.assertFalse(camera._pinch_active)

    # Lifting the pen breaks the next segment without removing previously drawn ink.
    def test_lifting_between_strokes_keeps_existing_canvas_ink(self) -> None:
        camera = CameraVision.__new__(CameraVision)
        camera._canvas = Image.new("RGB", (40, 40), "#111827")
        camera._canvas_draw = ImageDraw.Draw(camera._canvas)
        camera._last_point = None
        camera._has_drawing = False

        camera._draw_point((5, 5))
        camera._last_point = None
        camera._draw_point((30, 30))

        self.assertTrue(camera._has_drawing)
        self.assertEqual(camera._canvas.getpixel((5, 5)), (37, 99, 235))
        self.assertEqual(camera._canvas.getpixel((30, 30)), (37, 99, 235))

    # Export should downsample the high-resolution anti-aliased surface to logical canvas size.
    def test_canvas_export_downsamples_antialiased_render_to_logical_size(self) -> None:
        camera = CameraVision.__new__(CameraVision)
        camera._lock = threading.RLock()
        camera._canvas = Image.new(
            "RGB",
            (
                CameraVision.CANVAS_WIDTH * CameraVision.CANVAS_RENDER_SCALE,
                CameraVision.CANVAS_HEIGHT * CameraVision.CANVAS_RENDER_SCALE,
            ),
            CameraVision.CANVAS_BACKGROUND,
        )

        with Image.open(io.BytesIO(camera.export_canvas())) as exported:
            self.assertEqual(
                exported.size,
                (CameraVision.CANVAS_WIDTH, CameraVision.CANVAS_HEIGHT),
            )

    # Repeated active frames continue drawing without a stillness timeout.
    def test_pinched_tip_movement_draws_without_stillness_timeout(self) -> None:
        camera, draw_tip = self._tracker_for_tip_tests()
        self.assertTrue(camera._track_tip((0.50, 0.50)))
        self.assertTrue(camera._track_tip((0.54, 0.50)))
        self.assertTrue(camera._track_tip((0.54, 0.50)))
        self.assertEqual(draw_tip.call_count, 3)

    # The adaptive filter dampens small jitter but follows a large intentional motion quickly.
    def test_adaptive_tip_filter_smooths_jitter_and_tracks_fast_motion(self) -> None:
        slow_camera, slow_draw_tip = self._tracker_for_tip_tests()
        slow_camera._track_tip((0.5, 0.5))
        slow_camera._track_tip((0.51, 0.5))
        slow_position = slow_draw_tip.call_args_list[-1].args[0]
        self.assertAlmostEqual(slow_position[0], 0.5044)
        self.assertAlmostEqual(slow_position[1], 0.5)

        fast_camera, fast_draw_tip = self._tracker_for_tip_tests()
        fast_camera._track_tip((0.5, 0.5))
        fast_camera._track_tip((0.7, 0.5))
        fast_position = fast_draw_tip.call_args_list[-1].args[0]
        self.assertAlmostEqual(fast_position[0], 0.67)
        self.assertAlmostEqual(fast_position[1], 0.5)

    # A single extreme coordinate should be rejected by the short median filter.
    def test_tip_filter_rejects_an_isolated_tracking_spike(self) -> None:
        camera, draw_tip = self._tracker_for_tip_tests()
        camera._track_tip((0.5, 0.5))
        camera._track_tip((0.51, 0.5))
        camera._track_tip((0.95, 0.5))

        filtered_position = draw_tip.call_args_list[-1].args[0]

        self.assertLess(filtered_position[0], 0.52)
        self.assertEqual(filtered_position[1], 0.5)

    # Starting a new pinch begins a disconnected stroke while preserving both endpoints.
    def test_releasing_pinch_separates_strokes_without_clearing_ink(self) -> None:
        camera, draw_tip = self._tracker_for_tip_tests()
        camera._track_tip((0.50, 0.50))
        camera._track_tip((0.54, 0.50))
        camera._reset_tip_tracking()
        camera._track_tip((0.70, 0.50))
        self.assertEqual(draw_tip.call_count, 3)

    # The live preview maps thumb, index, and middle landmarks to their distinct marker colors.
    def test_live_preview_marks_thumb_index_and_middle_tips_by_color(self) -> None:
        fake_cv2 = Mock()
        fake_cv2.LINE_AA = 16
        frame = SimpleNamespace(shape=(100, 200, 3))
        landmarks = self._hand_landmarks()
        landmarks[4].x, landmarks[4].y = 0.25, 0.2
        landmarks[8].x, landmarks[8].y = 0.5, 0.4
        landmarks[12].x, landmarks[12].y = 0.75, 0.6

        with patch("camera_vision.cv2", fake_cv2):
            CameraVision._draw_fingertip_markers(frame, landmarks)

        colored_markers = fake_cv2.circle.call_args_list[-3:]
        self.assertEqual(
            [
                (call.args[1], call.args[3])
                for call in colored_markers
            ],
            [
                ((50, 20), CameraVision.THUMB_MARKER_BGR),
                ((100, 40), CameraVision.PEN_COLOR_BGR),
                ((150, 60), CameraVision.MIDDLE_MARKER_BGR),
            ],
        )
        fake_cv2.putText.assert_not_called()

    # The face preview bounds normalized landmark coordinates to the camera frame.
    def test_live_preview_outlines_detected_face(self) -> None:
        class Landmark:
            x: float
            y: float
            z: float = 0.0

            def __init__(self, x: float, y: float) -> None:
                self.x = x
                self.y = y

        fake_cv2 = Mock()
        fake_cv2.FONT_HERSHEY_SIMPLEX = 0
        frame = SimpleNamespace(shape=(100, 200, 3))

        with patch("camera_vision.cv2", fake_cv2):
            CameraVision._draw_face_outline(
                frame,
                [Landmark(0.2, 0.1), Landmark(0.7, 0.8)],
            )

        fake_cv2.rectangle.assert_called_once()
        self.assertEqual(
            fake_cv2.rectangle.call_args.args[1:3],
            ((40, 10), (140, 80)),
        )
        self.assertEqual(fake_cv2.putText.call_args.args[1], "FACE")


class DatabaseOwnershipTests(unittest.TestCase):
    # Replacing a face vector must delete and insert for one user in a single transaction.
    def test_face_replacement_is_user_scoped_and_committed_atomically(self) -> None:
        class Cursor:
            def __init__(self) -> None:
                self.calls = []
                self.lastrowid = 41

            def execute(self, statement, params):
                self.calls.append((statement, params))

            def close(self):
                pass

        class Connection:
            def __init__(self):
                self.test_cursor = Cursor()
                self.commits = 0
                self.rollbacks = 0

            def cursor(self):
                return self.test_cursor

            def commit(self):
                self.commits += 1

            def rollback(self):
                self.rollbacks += 1

            def close(self):
                pass

        connection = Connection()
        with patch("mysql.connector.connect", return_value=connection):
            embedding_id = Database(get_settings()).replace_face_embeddings(17, [0.1, 0.2])

        delete_statement, delete_params = connection.test_cursor.calls[0]
        insert_statement, insert_params = connection.test_cursor.calls[1]
        self.assertIn("DELETE FROM face_embeddings WHERE user_id = %s", delete_statement)
        self.assertEqual(delete_params, (17,))
        self.assertIn("INSERT INTO face_embeddings", insert_statement)
        self.assertEqual(insert_params[0], 17)
        self.assertEqual(json.loads(insert_params[1]), [0.1, 0.2])
        self.assertEqual(embedding_id, 41)
        self.assertEqual(connection.commits, 1)
        self.assertEqual(connection.rollbacks, 0)

    # History filters and pagination must retain the authenticated user's SQL predicate.
    def test_history_filter_query_is_scoped_to_authenticated_user(self) -> None:
        class Cursor:
            statement = ""
            params = ()

            def execute(self, statement, params):
                self.statement = statement
                self.params = params

            def fetchall(self):
                return []

            def close(self):
                pass

        class Connection:
            def __init__(self):
                self.test_cursor = Cursor()

            def cursor(self, **_kwargs):
                return self.test_cursor

            def close(self):
                pass

        connection = Connection()
        with patch("mysql.connector.connect", return_value=connection):
            Database(get_settings()).get_practice_records(
                17,
                date_from="2026-12-01",
                target_search="学",
                limit=51,
                offset=50,
            )
        self.assertIn("WHERE user_id = %s", connection.test_cursor.statement)
        self.assertIn("LIMIT %s OFFSET %s", connection.test_cursor.statement)
        self.assertEqual(
            connection.test_cursor.params,
            (17, "2026-12-01 00:00:00", "%学%", 51, 50),
        )

    # Artwork pagination should bind owner, page size, and offset as SQL parameters.
    def test_artwork_page_query_is_scoped_and_uses_bound_pagination(self) -> None:
        class Cursor:
            statement = ""
            params = ()

            def execute(self, statement, params):
                self.statement = statement
                self.params = params

            def fetchall(self):
                return []

            def close(self):
                pass

        class Connection:
            def __init__(self):
                self.test_cursor = Cursor()

            def cursor(self, **_kwargs):
                return self.test_cursor

            def close(self):
                pass

        connection = Connection()
        with patch("mysql.connector.connect", return_value=connection):
            Database(get_settings()).list_artworks(17, limit=21, offset=20)

        self.assertIn("WHERE user_id = %s", connection.test_cursor.statement)
        self.assertIn("LIMIT %s OFFSET %s", connection.test_cursor.statement)
        self.assertEqual(connection.test_cursor.params, (17, 21, 20))

    # Face-login lookup returns only usernames and vectors, never password hashes.
    def test_face_login_candidates_return_only_joined_face_data(self) -> None:
        class Cursor:
            statement = ""

            def execute(self, statement, _params=()):
                self.statement = statement

            def fetchall(self):
                return [
                    {
                        "user_id": 17,
                        "username": "learner",
                        "embedding_json": json.dumps([0.1, 0.2]),
                    }
                ]

            def close(self):
                pass

        class Connection:
            def __init__(self):
                self.test_cursor = Cursor()

            def cursor(self, **_kwargs):
                return self.test_cursor

            def close(self):
                pass

        connection = Connection()
        with patch("mysql.connector.connect", return_value=connection):
            candidates = Database(get_settings()).get_face_login_candidates()

        self.assertIn("INNER JOIN users", connection.test_cursor.statement)
        self.assertNotIn("hashed_password", connection.test_cursor.statement)
        self.assertEqual(
            candidates,
            [{"user_id": 17, "username": "learner", "embedding": [0.1, 0.2]}],
        )


if __name__ == "__main__":
    unittest.main()
