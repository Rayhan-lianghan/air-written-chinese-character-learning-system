"""Flet desktop application entry point and page routing.

The UI keeps one authenticated user id in process memory. All history,
artwork, and face-vector database calls use that id; no dashboard query accepts
an arbitrary owner id from a control. Camera work is asynchronous and model
inference runs only after the learner presses the submit button.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import statistics
import time
from datetime import date
from typing import Any, Sequence

import flet as ft
from PIL import Image as PILImage
from PIL import ImageDraw

from ai_engine import AIEngine, AIEngineError
from auth import AuthService, AuthenticationError
from camera_vision import CameraStatus, CameraVision
from config import get_settings, logger
from db import Database, DatabaseError, RecordNotFound, UnauthorizedDataAccess


BG = "#F5F7FB"
INK = "#17233B"
MUTED = "#65738B"
TEAL = "#12A88A"
PURPLE = "#6B63D9"
CORAL = "#F18069"
CARD = "#FFFFFF"
FACE_SAMPLE_COUNT = 15
FACE_MATCH_RETRY_FRAMES = 12
CAMERA_FRAME_INTERVAL_SECONDS = 0.05
DASHBOARD_HISTORY_PAGE_SIZE = 50
DASHBOARD_ARTWORK_PAGE_SIZE = 20


def _image_src(blob: bytes) -> str:
    """Convert stored drawing bytes to the Flet data-URI source format."""
    # Encode stored PNG bytes because Flet image controls consume a base64 data URI.
    return "data:image/png;base64," + base64.b64encode(blob).decode("ascii")


def _placeholder_image_base64(label: str, width: int = 480, height: int = 340) -> str:
    """Create a valid local image source while a camera frame is unavailable."""
    # Draw a neutral fallback image so the UI remains valid before camera startup.
    image = PILImage.new("RGB", (width, height), "#E9EEF6")
    draw = ImageDraw.Draw(image)
    bounds = draw.textbbox((0, 0), label)
    text_width = bounds[2] - bounds[0]
    text_height = bounds[3] - bounds[1]
    draw.text(
        ((width - text_width) / 2, (height - text_height) / 2),
        label,
        fill="#65738B",
    )
    # Keep the generated placeholder in memory rather than writing a temporary file.
    output = io.BytesIO()
    image.save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def _median_face_embedding(samples: Sequence[Sequence[float]]) -> tuple[float, ...] | None:
    """Create a stable face-landmark vector after enough same-sized samples."""
    # Require a full, dimension-consistent sample window before enrollment or login.
    if len(samples) < FACE_SAMPLE_COUNT:
        return None
    dimension = len(samples[0])
    if not dimension or any(len(sample) != dimension for sample in samples):
        return None
    # Use coordinate-wise medians to dampen occasional landmark jitter.
    recent_samples = samples[-FACE_SAMPLE_COUNT:]
    return tuple(
        statistics.median(sample[index] for sample in recent_samples)
        for index in range(dimension)
    )


def _drawing_preview_base64(
    drawing_png: bytes,
    pen_position: tuple[float, float] | None,
    pen_down: bool,
) -> str:
    """Render a temporary cursor over the canvas without changing saved ink."""
    # Without a tracked fingertip, return the original drawing unchanged.
    if pen_position is None:
        return base64.b64encode(drawing_png).decode("ascii")
    with PILImage.open(io.BytesIO(drawing_png)) as source:
        preview = source.convert("RGB")
    width, height = preview.size
    x = max(0, min(width - 1, int(pen_position[0] * width)))
    y = max(0, min(height - 1, int(pen_position[1] * height)))
    cursor_draw = ImageDraw.Draw(preview)
    radius = max(4, round(min(width, height) * 0.01))
    # Distinguish active writing from a hovering pen while keeping the saved canvas pure.
    cursor_color = CameraVision.PEN_COLOR if pen_down else "#93C5FD"
    cursor_draw.ellipse(
        (
            x - radius - 1,
            y - radius - 1,
            x + radius + 1,
            y + radius + 1,
        ),
        fill="#FFFFFF",
    )
    cursor_draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=cursor_color,
    )
    output = io.BytesIO()
    preview.save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def main(page: ft.Page) -> None:
    """Configure the desktop window and register the application's routes."""
    # Establish the desktop window dimensions, theme, and base background once at startup.
    page.title = "AirWrite | Chinese Character Learning"
    page.theme_mode = ft.ThemeMode.LIGHT
    page.bgcolor = BG
    page.padding = 0
    page.window.width = 1280
    page.window.height = 820
    page.window.min_width = 800
    page.window.min_height = 600

    # Construct one shared service set for this page session.
    settings = get_settings()
    database = Database(settings)
    auth = AuthService(database, settings)
    ai_engine = AIEngine(settings)
    # Keep session and live-control references together for route callbacks and async tasks.
    state: dict[str, Any] = {
        "user": None,
        "enrollment_required": False,
        "mode": settings.ai_mode,
        "learning_mode": True,
        "camera": None,
        "camera_task": False,
        "face_embedding": None,
        "face_enrollment_samples": [],
        "face_capture_status": None,
        "live_image": None,
        "canvas_image": None,
        "camera_status": None,
        "pen_status_label": None,
        "target_input": None,
        "startup_error": None,
        "submit_busy": False,
        "face_login_busy": False,
        "dashboard_loader": None,
    }

    # Let the login screen render even when MySQL is down, and expose the startup failure there.
    try:
        database.initialize()
    except DatabaseError as exc:
        state["startup_error"] = str(exc)
        logger.exception("Application started without a database connection.")

    def notify(message: str, *, error: bool = False) -> None:
        """Display a concise actionable notification."""
        # Use a short-lived snackbar for both success and recoverable error feedback.
        snack_bar = ft.SnackBar(
            content=ft.Text(message, color="#FFFFFF"),
            bgcolor=CORAL if error else INK,
            duration=4500,
        )
        page.open(snack_bar)

    def run_action(action, success_message: str | None = None) -> bool:
        """Surface expected operational errors while logging unexpected ones."""
        # Centralize synchronous database/auth actions so expected errors reach the learner.
        try:
            action()
            if success_message:
                notify(success_message)
            return True
        except (ValueError, AuthenticationError, AIEngineError, DatabaseError, PermissionError) as exc:
            logger.warning("User action could not be completed: %s", exc)
            notify(str(exc), error=True)
            return False
        except Exception as exc:
            logger.exception("Unexpected application action failure.")
            notify(f"Something went wrong: {exc}", error=True)
            return False

    def panel(content: ft.Control, *, padding: int = 22) -> ft.Container:
        # Reuse one card treatment for dashboard, login, and settings sections.
        return ft.Container(
            content=content,
            bgcolor=CARD,
            padding=padding,
            border_radius=18,
            border=ft.border.all(1, "#E7EAF1"),
        )

    def heading(title: str, subtitle: str) -> ft.Column:
        # Keep page titles visually consistent across the app's separate routes.
        return ft.Column(
            [
                ft.Text(title, size=28, weight=ft.FontWeight.BOLD, color=INK),
                ft.Text(subtitle, size=13, color=MUTED),
            ],
            spacing=4,
        )

    def primary_button(label: str, handler, *, color: str = TEAL) -> ft.ElevatedButton:
        # Standardize primary actions while allowing one semantic accent color override.
        return ft.ElevatedButton(
            label,
            on_click=handler,
            bgcolor=color,
            color="#FFFFFF",
            height=44,
            style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=12)),
        )

    def nav_bar() -> ft.Container:
        """Render compact page navigation for an authenticated session."""
        # Hide account navigation entirely until a user has authenticated.
        user = state["user"]
        if not user:
            return ft.Container()

        def navigate(route: str) -> None:
            # Stop the camera worker before navigating to pages that do not use the camera.
            if route not in {"/workspace", "/art", "/face"}:
                state["camera_task"] = False
            page.go(route)

        # Keep route labels and destinations in one list to build the compact nav uniformly.
        routes = [
            ("Workspace", "/workspace"),
            ("Free air art", "/art"),
            ("Dashboard", "/dashboard"),
            ("Face setup", "/face"),
            ("Settings", "/settings"),
        ]
        return ft.Container(
            content=ft.Row(
                [
                    ft.Text("AIRWRITE", size=16, weight=ft.FontWeight.BOLD, color=TEAL),
                    ft.Row(
                        [
                            ft.TextButton(
                                label,
                                on_click=lambda _event, route=route: navigate(route),
                                style=ft.ButtonStyle(color=INK),
                            )
                            for label, route in routes
                        ],
                        spacing=1,
                        scroll=ft.ScrollMode.AUTO,
                    ),
                    ft.Text(f"Hi, {user['username']}", color=MUTED, size=12),
                    ft.TextButton("Sign out", on_click=sign_out),
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                wrap=True,
            ),
            padding=ft.padding.symmetric(horizontal=26, vertical=10),
            bgcolor="#FFFFFF",
            border=ft.border.only(bottom=ft.BorderSide(1, "#E7EAF1")),
        )

    def page_shell(content: ft.Control) -> ft.Column:
        # Wrap every signed-in route with shared navigation and a stretchable body.
        return ft.Column(
            [nav_bar(), content],
            spacing=0,
            expand=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )

    def sign_out(_event=None) -> None:
        # Clear session-only identity and camera state before returning to login.
        state["user"] = None
        state["enrollment_required"] = False
        state["face_embedding"] = None
        close_camera()
        page.go("/login")

    def close_camera() -> None:
        # Make cleanup idempotent and clear references so route changes can reopen devices.
        camera = state.get("camera")
        if camera is not None:
            camera.close()
        state["camera"] = None
        state["camera_task"] = False
        state["live_image"] = None
        state["canvas_image"] = None
        state["camera_status"] = None
        state["pen_status_label"] = None

    def ensure_camera() -> CameraVision:
        # Lazily open the webcam only when a camera-enabled page starts.
        if state.get("camera") is None:
            state["camera"] = CameraVision(settings)
        return state["camera"]

    def start_camera_loop() -> None:
        # Avoid creating duplicate frame workers when controls rebuild during navigation.
        if state["camera_task"]:
            return
        state["camera_task"] = True
        page.run_task(camera_loop)

    async def camera_loop() -> None:
        """Update live previews and track the pen without per-frame AI."""
        # Track the active camera routes and throttle expensive preview encoding separately.
        last_preview_at = 0.0
        camera_routes = {"/workspace", "/art", "/face"}
        while state["camera_task"] and page.route in camera_routes and state["user"]:
            try:
                loop_started = time.monotonic()
                preview_due = (
                    loop_started - last_preview_at >= CAMERA_FRAME_INTERVAL_SECONDS
                )
                if preview_due:
                    last_preview_at = loop_started
                # Move camera and MediaPipe work off the UI event loop.
                camera = ensure_camera()
                frame = await asyncio.to_thread(
                    camera.process_frame,
                    include_preview=preview_due,
                    track_face=page.route == "/face",
                )
                if not state["camera_task"] or page.route not in camera_routes:
                    break
                should_update = False
                # Face enrollment aggregates stable samples; other routes use the latest vector only.
                if page.route == "/face":
                    samples = state["face_enrollment_samples"]
                    if frame.face_embedding:
                        if samples and len(frame.face_embedding) != len(samples[0]):
                            samples.clear()
                        samples.append(frame.face_embedding)
                        del samples[:-FACE_SAMPLE_COUNT]
                        state["face_embedding"] = _median_face_embedding(samples)
                        if state["face_capture_status"] is not None:
                            sample_count = min(len(samples), FACE_SAMPLE_COUNT)
                            capture_status = (
                                f"Face samples {sample_count}/{FACE_SAMPLE_COUNT} · "
                                "hold still in even lighting"
                                if state["face_embedding"] is None
                                else "Face ready · stable sample collected"
                            )
                            if state["face_capture_status"].value != capture_status:
                                state["face_capture_status"].value = capture_status
                                should_update = True
                    elif state["face_capture_status"] is not None:
                        capture_status = (
                            "No face detected · center your face in the camera"
                        )
                        if state["face_capture_status"].value != capture_status:
                            state["face_capture_status"].value = capture_status
                            should_update = True
                else:
                    state["face_embedding"] = frame.face_embedding
                # Update the image control only when a new encoded preview is available.
                if (
                    state["live_image"] is not None
                    and frame.camera_base64
                    and state["live_image"].src_base64 != frame.camera_base64
                ):
                    state["live_image"].src_base64 = frame.camera_base64
                    should_update = True
                if state["canvas_image"] is not None and frame.drawing_png:
                    canvas_base64 = _drawing_preview_base64(
                        frame.drawing_png,
                        frame.pen_position,
                        frame.pen_down,
                    )
                    if state["canvas_image"].src_base64 != canvas_base64:
                        state["canvas_image"].src_base64 = canvas_base64
                        should_update = True
                # Surface device state and current writing grip without changing the route.
                if state["camera_status"] is not None:
                    if state["camera_status"].value != frame.status.value:
                        state["camera_status"].value = frame.status.value
                        state["camera_status"].color = (
                            TEAL if frame.status == CameraStatus.CONNECTED else CORAL
                        )
                        should_update = True
                if state["pen_status_label"] is not None:
                    mode_name = "Learning" if state["learning_mode"] else "Free art"
                    hand_pose = (frame.hand_pose or "no hand detected").replace("_", " ")
                    if frame.pen_down:
                        pen_state = "pen active · writing"
                    elif frame.hand_pose == "pinch":
                        pen_state = "three fingertips detected · bring them closer"
                    else:
                        pen_state = "pen lifted · touch thumb, middle, and index together"
                    pen_status = f"{mode_name} mode · {pen_state} · {hand_pose}"
                    if state["pen_status_label"].value != pen_status:
                        state["pen_status_label"].value = pen_status
                        should_update = True
                # Batch related control changes into a single Flet repaint.
                if should_update:
                    page.update()
                if frame.status == CameraStatus.CONNECTED:
                    remaining = CAMERA_FRAME_INTERVAL_SECONDS - (
                        time.monotonic() - loop_started
                    )
                    await asyncio.sleep(max(0.0, remaining))
                else:
                    await asyncio.sleep(0.8)
            # Keep camera errors visible while allowing the worker to recover on later frames.
            except Exception:
                logger.exception("Camera update failed.")
                if state["camera_status"] is not None:
                    error_text = "Camera error — check permissions and device"
                    if state["camera_status"].value != error_text:
                        state["camera_status"].value = error_text
                        state["camera_status"].color = CORAL
                        page.update()
                await asyncio.sleep(0.5)
        # Release camera resources when the loop ends or the user leaves camera pages.
        state["camera_task"] = False
        close_camera()

    async def evaluate_practice_drawing(drawing_png: bytes, target: str) -> None:
        """Evaluate a drawing after the learner explicitly submits it."""
        # Ignore duplicate submissions while a prior model/database operation is running.
        camera = state.get("camera")
        if state["submit_busy"]:
            return
        state["submit_busy"] = True
        notify("Evaluating this submitted drawing…")
        # Run model inference and persistence in worker threads to keep the UI responsive.
        try:
            evaluation = await asyncio.to_thread(
                ai_engine.evaluate,
                drawing_png,
                target,
                mode=state["mode"],
            )
            # Save the feedback and exact submitted image under the authenticated account.
            await asyncio.to_thread(
                database.create_practice_record,
                state["user"]["id"],
                target,
                evaluation.recognized_char,
                f"{evaluation.feedback}\n\nEvaluation mode: {evaluation.mode}",
                evaluation.is_correct,
                drawing_png,
            )
            notify(
                f"{'Correct' if evaluation.is_correct else 'Keep practicing'} · "
                f"{evaluation.recognized_char or 'No character recognized'} · {evaluation.feedback}"
            )
            # Clear only after a successful save so failed evaluations remain recoverable.
            if camera is not None:
                camera.clear_canvas()
        except (ValueError, AIEngineError, DatabaseError) as exc:
            logger.warning("Practice submission failed: %s", exc)
            notify(str(exc), error=True)
        except Exception as exc:
            logger.exception("Unexpected practice submission failure.")
            notify(f"Could not save this practice: {exc}", error=True)
        finally:
            state["submit_busy"] = False

    def build_login() -> ft.Control:
        # Keep the selected authentication flow local to this newly built login page.
        setup_mode = {"value": "face"}
        username = ft.TextField(label="Username", prefix_text="@")
        password = ft.TextField(label="Password", password=True, can_reveal_password=True)
        confirm = ft.TextField(label="Confirm password", password=True, can_reveal_password=True)
        title = ft.Text("Face sign-in", size=25, weight=ft.FontWeight.BOLD, color=INK)
        login_status = ft.Text("Look at the camera to sign in to your account.", size=12, color=MUTED)

        async def submit_auth(_event=None) -> None:
            # Validate signup fields, authenticate passwords, or defer to face setup by mode.
            try:
                mode = setup_mode["value"]
                if mode == "new":
                    if password.value != confirm.value:
                        raise ValueError("The passwords do not match.")
                    normalized_username = (username.value or "").strip()
                    user_id = auth.register(normalized_username, password.value or "")
                    user = {"id": user_id, "username": normalized_username}
                elif mode == "password":
                    user = auth.login(username.value or "", password.value or "")
                    # Signup requires face enrollment before the account can use face sign-in.
                    state["user"] = user
                    state["enrollment_required"] = False
                    close_camera()
                    page.go("/workspace")
                    notify(f"Signed in. Welcome, {user['username']}.")
                    return
                else:
                    return

                state["user"] = user
                state["enrollment_required"] = True
                close_camera()
                page.go("/face")
                notify("Verify the account face to finish setup. Face enrollment is required for future sign-in.")
            # Show expected validation/auth/database failures inline and in a notification.
            except (ValueError, AuthenticationError, DatabaseError) as exc:
                logger.warning("Authentication failed: %s", exc)
                notify(str(exc), error=True)
                login_status.value = str(exc)
                page.update()
            except Exception as exc:
                logger.exception("Authentication failed unexpectedly.")
                notify(f"Could not sign in: {exc}", error=True)
                login_status.value = "Could not continue account setup."
                page.update()

        def set_setup_mode(mode: str) -> None:
            # Toggle only the controls relevant to face login, password login, or signup.
            setup_mode["value"] = mode
            is_face_login = mode == "face"
            is_new_account = mode == "new"
            username.visible = not is_face_login
            password.visible = not is_face_login
            confirm.visible = is_new_account
            create_account_button.visible = mode in {"face", "password"}
            password_login_button.visible = is_face_login
            face_login_button.visible = is_face_login
            face_login_preview.visible = is_face_login and state["face_login_busy"]
            action_button.visible = not is_face_login
            back_button.visible = not is_face_login
            # Keep the heading and guidance text synchronized with the selected flow.
            title.value = {
                "face": "Face sign-in",
                "password": "Password sign-in",
                "new": "Create a new account",
            }[mode]
            action_button.text = (
                "Create account and enroll face"
                if is_new_account
                else "Sign in with password"
            )
            login_status.value = (
                "Look at the camera to sign in to your account."
                if is_face_login
                else (
                    "Create an account, then enroll your face before using the workspace."
                    if is_new_account
                    else "Enter your username and password to open your account."
                )
            )
            page.update()

        async def face_sign_in(_event=None) -> None:
            # Prevent overlapping webcam sessions and disable the action during matching.
            if state["face_login_busy"]:
                return
            state["face_login_busy"] = True
            face_login_button.disabled = True
            face_login_preview.visible = True
            camera = None
            matched_user = None
            failure_message = None
            samples: list[tuple[float, ...]] = []
            last_match_frame = -FACE_MATCH_RETRY_FRAMES
            # Open a temporary camera and collect stable frames without saving any images.
            try:
                login_status.value = "Starting camera…"
                face_login_preview.src_base64 = _placeholder_image_base64(
                    "Starting camera…",
                    480,
                    270,
                )
                page.update()
                camera = CameraVision(settings)
                if camera.status != CameraStatus.CONNECTED:
                    raise AuthenticationError(
                        f"Face sign-in needs a working camera ({camera.status.value})."
                    )

                login_status.value = (
                    "Center your face in the camera and hold still. "
                    "Keep your face well lit; you can use password sign-in if needed."
                )
                page.update()
                # Retry matching on a stabilized window so a single noisy frame cannot decide login.
                for frame_number in range(120):
                    frame = await asyncio.to_thread(camera.process_frame)
                    if frame.camera_base64 and frame_number % 3 == 0:
                        face_login_preview.src_base64 = frame.camera_base64
                        page.update()
                    if frame.face_embedding:
                        if samples and len(frame.face_embedding) != len(samples[0]):
                            samples.clear()
                        samples.append(frame.face_embedding)
                        del samples[:-FACE_SAMPLE_COUNT]
                        login_status.value = (
                            f"Face detected · stabilizing "
                            f"{len(samples)}/{FACE_SAMPLE_COUNT}"
                        )
                        page.update()
                        if (
                            len(samples) == FACE_SAMPLE_COUNT
                            and frame_number - last_match_frame >= FACE_MATCH_RETRY_FRAMES
                        ):
                            last_match_frame = frame_number
                            stable_vector = _median_face_embedding(samples)
                            # Reject inconsistent sample windows, otherwise try the identity match.
                            if stable_vector is None:
                                samples.clear()
                                login_status.value = (
                                    "Face landmarks changed shape. Hold still and retry."
                                )
                            else:
                                matched_user = await asyncio.to_thread(
                                    auth.identify_face,
                                    stable_vector,
                                )
                                if matched_user is not None:
                                    break
                                login_status.value = (
                                    "Not matched yet · keep your face centered and still."
                                )
                            page.update()
                    elif frame_number % 12 == 0:
                        login_status.value = "Looking for a face… center your face in the camera."
                        page.update()
                    await asyncio.sleep(0.06)
                if matched_user is None and not samples and failure_message is None:
                    failure_message = (
                        "No face was detected. Improve the lighting, center your face, "
                        "or use password sign-in."
                    )
            # Always release the temporary tracker and re-enable the face-login button.
            except (ValueError, AuthenticationError, DatabaseError) as exc:
                logger.warning("Face sign-in failed: %s", exc)
                failure_message = str(exc)
            except Exception as exc:
                logger.exception("Face sign-in failed.")
                failure_message = f"Face sign-in failed: {exc}"
            finally:
                if camera is not None:
                    camera.close()
                state["face_login_busy"] = False
                face_login_button.disabled = False

            # A miss returns to the same login screen with password sign-in still available.
            if matched_user is None:
                message = failure_message or (
                    "No enrolled face matched. Try better lighting or sign in with your password."
                )
                notify(message, error=True)
                login_status.value = message
                page.update()
                return

            # Store only the matched account identity in this in-memory session.
            state["user"] = matched_user
            state["enrollment_required"] = False
            page.go("/workspace")
            notify(f"Face recognized. Welcome, {matched_user['username']}.")

        face_login_button = primary_button("Look at camera to sign in", face_sign_in)
        face_login_preview = ft.Image(
            src_base64=_placeholder_image_base64(
                "Camera preview appears during face sign-in",
                480,
                270,
            ),
            width=360,
            height=200,
            visible=False,
            fit=ft.ImageFit.CONTAIN,
            border_radius=12,
        )
        action_button = primary_button("Continue to face setup", submit_auth)
        action_button.visible = False
        create_account_button = ft.TextButton(
            "Create new account",
            on_click=lambda _event: set_setup_mode("new"),
        )
        password_login_button = ft.TextButton(
            "Use password instead",
            on_click=lambda _event: set_setup_mode("password"),
        )
        back_button = ft.TextButton(
            "Back to sign-in choices",
            on_click=lambda _event: set_setup_mode("face"),
        )
        for control in (username, password, confirm, back_button):
            control.visible = False
        action_button.visible = False
        startup_notice = (
            ft.Container(
                content=ft.Text(
                    f"Database unavailable: {state['startup_error']} "
                    "Configure MySQL in .env and restart.",
                    color="#9B3D32",
                    size=12,
                ),
                bgcolor="#FFF0EC",
                padding=12,
                border_radius=10,
            )
            if state["startup_error"]
            else ft.Container()
        )
        return ft.Container(
            expand=True,
            alignment=ft.alignment.center,
            padding=24,
            content=ft.Row(
                [
                    ft.Container(
                        content=ft.Column(
                            [
                                ft.Text("AIRWRITE", size=15, weight=ft.FontWeight.BOLD, color="#B5FFF0"),
                                ft.Text(
                                    "Write Chinese\nbeyond the page.",
                                    size=40,
                                    weight=ft.FontWeight.BOLD,
                                    color="#FFFFFF",
                                ),
                                ft.Text(
                                    "Practice with motion, feedback, and a private record of your progress.",
                                    size=16,
                                    color="#D6E4F2",
                                    width=400,
                                ),
                                ft.Container(height=18),
                                ft.Text("Face sign-in  ·  Air writing  ·  Private progress", color="#C8D7E8"),
                            ],
                            spacing=16,
                        ),
                        expand=6,
                        padding=48,
                        bgcolor="#182B4A",
                        border_radius=24,
                    ),
                    ft.Container(
                        content=panel(
                            ft.Column(
                                [
                                    title,
                                    ft.Text("Choose face sign-in, password sign-in, or create an account.", color=MUTED),
                                    startup_notice,
                                    login_status,
                                    face_login_preview,
                                    face_login_button,
                                    ft.Row(
                                        [password_login_button, create_account_button],
                                        alignment=ft.MainAxisAlignment.CENTER,
                                        wrap=True,
                                    ),
                                    username,
                                    password,
                                    confirm,
                                    action_button,
                                    back_button,
                                    ft.Divider(),
                                    ft.Text(
                                        "Demo face matching compares normalized face landmarks. It is not "
                                        "liveness detection and is not suitable for sensitive accounts.",
                                        size=11,
                                        color=MUTED,
                                    ),
                                ],
                                spacing=14,
                                tight=True,
                            ),
                            padding=30,
                        ),
                        expand=5,
                        alignment=ft.alignment.center,
                    ),
                ],
                expand=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=32,
            ),
        )

    def build_camera_page(*, free_art: bool = False) -> ft.Control:
        # Reuse the same drawing surface for learning and free-art modes with mode-specific labels.
        title = "Free air art studio" if free_art else "Chinese character workspace"
        description = (
            "Create freely in the air, then save your drawing with the button."
            if free_art
            else "Touch thumb, middle, and index fingertips together to write."
        )
        # The target is needed only for learning-mode evaluation.
        target = ft.TextField(
            label="Target character (e.g. 学)",
            width=260,
            visible=not free_art,
            value="学" if not free_art else "",
        )
        # Keep the live camera preview separate from the persistent virtual canvas.
        live_image = ft.Image(
            src_base64=_placeholder_image_base64("Camera feed unavailable"),
            height=150,
            expand=True,
            fit=ft.ImageFit.CONTAIN,
            border_radius=14,
        )
        canvas_image = ft.Image(
            src_base64=_placeholder_image_base64("Touch 3 fingertips to write"),
            expand=True,
            fit=ft.ImageFit.CONTAIN,
            border_radius=14,
        )
        status = ft.Text("Checking camera…", color=MUTED)
        pen_status_label = ft.Text(
            "Learning mode · pen lifted",
            color=PURPLE,
            weight=ft.FontWeight.BOLD,
        )
        # Register controls for the camera worker to update as new frames arrive.
        state["live_image"] = live_image
        state["canvas_image"] = canvas_image
        state["camera_status"] = status
        state["pen_status_label"] = pen_status_label
        state["target_input"] = target

        # Explain the three-fingertip grip and its release behavior directly above the canvas.
        instructions = ft.Row(
            [
                ft.Text(
                    "TOUCH 3 FINGERTIPS TO WRITE",
                    size=11,
                    weight=ft.FontWeight.BOLD,
                    color=TEAL,
                ),
                ft.Text("·", color=MUTED),
                ft.Text("SEPARATE TO LIFT", size=11, weight=ft.FontWeight.BOLD, color=PURPLE),
            ],
            wrap=True,
            spacing=8,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
        # Submit/save and clear remain explicit buttons rather than hand-sign commands.
        controls = ft.Row(
            [
                target,
                primary_button(
                    "Submit drawing" if not free_art else "Save artwork",
                    lambda _event: submit_current_drawing(free_art),
                ),
                ft.OutlinedButton("Clear canvas", on_click=lambda _event: clear_current_canvas()),
            ],
            wrap=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
        camera_preview_frame = ft.Container(
            content=live_image,
            height=155,
            alignment=ft.alignment.center,
            bgcolor="#080E18",
            border_radius=12,
        )
        camera_panel: ft.Container | None = None
        preview_expanded = False

        # Resize the floating preview together with its image to preserve the layout.
        def toggle_camera_preview(_event=None) -> None:
            nonlocal preview_expanded
            preview_expanded = not preview_expanded
            camera_preview_frame.height = 235 if preview_expanded else 155
            live_image.height = 230 if preview_expanded else 150
            camera_size_button.text = (
                "Compact preview" if preview_expanded else "Enlarge preview"
            )
            if camera_panel is not None:
                camera_panel.width = 420 if preview_expanded else 300
                camera_panel.height = 340 if preview_expanded else 240
            page.update()

        camera_size_button = ft.TextButton(
            "Enlarge preview",
            on_click=toggle_camera_preview,
        )
        # Overlay the camera on the canvas so the learner can monitor both without losing space.
        camera_panel = ft.Container(
            content=ft.Column(
                [
                    ft.Row(
                        [
                            ft.Text(
                                "FACE + HAND CAMERA",
                                size=10,
                                weight=ft.FontWeight.BOLD,
                                color="#FFFFFF",
                            ),
                            camera_size_button,
                        ],
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    ),
                    camera_preview_frame,
                    ft.Text(
                        "Thumb: orange · Index: blue · Middle: magenta",
                        size=9,
                        color="#C8D7E8",
                    ),
                ],
                spacing=5,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
            width=300,
            height=240,
            right=16,
            bottom=16,
            padding=10,
            bgcolor="#111827",
            border=ft.border.all(1, "#52617A"),
            border_radius=16,
        )
        # Clip the camera overlay to the bounds of the drawing surface.
        writing_surface = ft.Stack(
            controls=[
                ft.Container(
                    content=canvas_image,
                    expand=True,
                    alignment=ft.alignment.center,
                    bgcolor="#111827",
                    border=ft.border.all(1, "#34425A"),
                    border_radius=18,
                    padding=8,
                ),
                camera_panel,
            ],
            expand=True,
            fit=ft.StackFit.EXPAND,
            alignment=ft.alignment.top_left,
            clip_behavior=ft.ClipBehavior.HARD_EDGE,
        )
        body = ft.Container(
            expand=True,
            padding=18,
            content=ft.Column(
                [
                    heading(title, description),
                    ft.Row(
                        [pen_status_label, status],
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        wrap=True,
                    ),
                    instructions,
                    controls,
                    writing_surface,
                ],
                spacing=10,
                expand=True,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
        )
        # Start live tracking only after this camera route has been built.
        start_camera_loop()
        return page_shell(body)

    def clear_current_canvas() -> None:
        # Preserve the camera session while resetting only its drawn strokes.
        camera = state.get("camera")
        if camera is not None:
            camera.clear_canvas()
        notify("Canvas cleared.")

    def submit_current_drawing(free_art: bool) -> None:
        # Export once and validate before saving artwork or starting model inference.
        camera = state.get("camera")
        if camera is None:
            notify("Camera is not ready yet.", error=True)
            return
        image = camera.export_canvas()
        if not camera.has_drawing:
            notify("The canvas is empty.", error=True)
            return
        # Free art is stored directly; learning drawings are evaluated against a target.
        if free_art:
            saved = run_action(
                lambda: database.save_artwork(state["user"]["id"], image),
                "Artwork saved.",
            )
            if saved:
                camera.clear_canvas()
            return
        # Read the target from the current learning-page control and reject empty input.
        target_control = state.get("target_input")
        target = target_control.value.strip() if target_control and target_control.value else ""
        if not target:
            notify("Enter a target Chinese character before submitting.", error=True)
            return
        page.run_task(evaluate_practice_drawing, image, target)

    def build_face_page() -> ft.Control:
        # Reset page-specific sampling state so stale face vectors cannot be reused.
        image = ft.Image(
            src_base64=_placeholder_image_base64("Camera feed unavailable", 560, 360),
            width=560,
            height=360,
            fit=ft.ImageFit.CONTAIN,
        )
        status = ft.Text("Checking camera…", color=MUTED)
        capture_status = ft.Text(
            f"Center your face; collecting {FACE_SAMPLE_COUNT} steady samples…",
            color=PURPLE,
            size=12,
        )
        state["face_enrollment_samples"] = []
        state["face_embedding"] = None
        state["face_capture_status"] = capture_status
        state["live_image"] = image
        state["canvas_image"] = None
        state["camera_status"] = status
        state["pen_status_label"] = None

        # Save a stable vector only after enough face frames have been collected.
        def enroll_face(_event=None) -> None:
            embedding = state.get("face_embedding")
            if not embedding:
                notify(
                    f"Face is still stabilizing. Keep your face centered until "
                    f"{FACE_SAMPLE_COUNT} samples are collected.",
                    error=True,
                )
                return
            saved = run_action(
                lambda: auth.register_face(state["user"]["id"], embedding),
            )
            if not saved:
                return
            # First-time enrollment returns to login; profile updates keep the session active.
            if state["enrollment_required"]:
                username_for_message = state["user"]["username"]
                state["user"] = None
                state["enrollment_required"] = False
                state["face_embedding"] = None
                close_camera()
                page.go("/login")
                notify(f"Face setup complete for {username_for_message}. Sign in using your face.")
            else:
                notify("Face landmark vector saved as JSON. No camera image was stored.")

        # Replacing biometrics is explicitly confirmed before stored vectors are overwritten.
        def replace_face(_event=None) -> None:
            embedding = state.get("face_embedding")
            if not embedding:
                notify(
                    f"Face is still stabilizing. Keep your face centered until "
                    f"{FACE_SAMPLE_COUNT} samples are collected.",
                    error=True,
                )
                return

            def close_dialog(_close_event=None) -> None:
                dialog.open = False
                page.update()

            # Close the confirmation first, then replace only this user's existing vector.
            def confirm_replace(_confirm_event=None) -> None:
                close_dialog()
                run_action(
                    lambda: auth.replace_face(state["user"]["id"], embedding),
                    "Face profile updated. Previous face vectors were replaced.",
                )

            dialog = ft.AlertDialog(
                modal=True,
                title=ft.Text("Replace saved face profile?"),
                content=ft.Text(
                    "This replaces all face vectors for your account. "
                    "Your password sign-in and learning records are unchanged."
                ),
                actions=[
                    ft.TextButton(
                        "Cancel",
                        on_click=close_dialog,
                    ),
                    ft.ElevatedButton(
                        "Replace face",
                        on_click=confirm_replace,
                    ),
                ],
                actions_alignment=ft.MainAxisAlignment.END,
            )
            page.open(dialog)

        # Present camera status, privacy explanation, and enrollment actions side by side.
        content = ft.Container(
            expand=True,
            padding=28,
            content=ft.Column(
                [
                    heading(
                        "Face registration",
                        (
                            "Required to finish account setup. Only the face landmark vector is saved."
                            if state["enrollment_required"]
                            else "Enroll a new sample or replace your saved face profile. Camera frames are never saved."
                        ),
                    ),
                    capture_status,
                    ft.Row(
                        [
                            panel(ft.Column([image, status], spacing=10)),
                            panel(
                                ft.Column(
                                    [
                                        ft.Text("Privacy by design", size=19, weight=ft.FontWeight.BOLD, color=INK),
                                        ft.Text(
                                            "Only a normalized MediaPipe face-landmark vector is stored as JSON. "
                                            "It is not a trained face-recognition embedding and should not be used "
                                            "as the sole proof of identity.",
                                            color=MUTED,
                                            width=350,
                                        ),
                                        primary_button(
                                            "Save face and finish setup"
                                            if state["enrollment_required"]
                                            else "Enroll another face sample",
                                            enroll_face,
                                        ),
                                        ft.OutlinedButton(
                                            "Update / replace face profile",
                                            on_click=replace_face,
                                            visible=not state["enrollment_required"],
                                        ),
                                        ft.Text(
                                            "Face sign-in is a demo convenience, not secure identity verification.",
                                            size=12,
                                            color=MUTED,
                                        ),
                                    ],
                                    spacing=16,
                                ),
                            ),
                        ],
                        wrap=True,
                        vertical_alignment=ft.CrossAxisAlignment.START,
                        spacing=16,
                    ),
                ],
                scroll=ft.ScrollMode.AUTO,
                spacing=20,
                expand=True,
            ),
        )
        # Face routes enable face tracking in the shared camera worker.
        start_camera_loop()
        return page_shell(content)

    def build_dashboard() -> ft.Control:
        # Capture the authenticated account once; every dashboard query uses this owner id.
        user_id = state["user"]["id"]
        start_date = ft.TextField(label="From date (YYYY-MM-DD)", width=190)
        end_date = ft.TextField(label="To date (YYYY-MM-DD)", width=190)
        search = ft.TextField(label="Search target character", width=220)
        history_list = ft.Column(spacing=8, scroll=ft.ScrollMode.AUTO, height=330)
        trend_chart = ft.Row(alignment=ft.MainAxisAlignment.SPACE_AROUND, vertical_alignment=ft.CrossAxisAlignment.END)
        stat_row = ft.ResponsiveRow(spacing=12, run_spacing=12)
        gallery = ft.Row(wrap=True, spacing=12, run_spacing=12)
        # Keep independent page offsets and "has more" flags for history and artwork.
        history_offset = 0
        artwork_offset = 0
        has_more_history = {"value": False}
        has_more_artworks = {"value": False}
        history_page_label = ft.Text("Page 1", size=11, color=MUTED)
        artwork_page_label = ft.Text("Page 1", size=11, color=MUTED)

        def show_record(record_id: int) -> None:
            # Fetch the owner-scoped record and show its saved drawing with original feedback.
            try:
                record = database.get_practice_record(user_id, record_id)
                dialog = ft.AlertDialog(
                    modal=True,
                    title=ft.Text(f"Practice · {record['target_char']}"),
                    content=ft.Column(
                        [
                            ft.Image(src=_image_src(record["drawing_blob"]), width=460, height=300, fit=ft.ImageFit.CONTAIN),
                            ft.Text(f"Recognized: {record['recognized_char'] or '—'}"),
                            ft.Text(str(record["ai_feedback"]), selectable=True),
                            ft.Text(str(record["timestamp"]), size=11, color=MUTED),
                        ],
                        tight=True,
                        scroll=ft.ScrollMode.AUTO,
                    ),
                    actions=[ft.TextButton("Close", on_click=lambda _event: page.close(dialog))],
                )
                page.open(dialog)
            except (DatabaseError, UnauthorizedDataAccess, RecordNotFound) as exc:
                notify(str(exc), error=True)

        def delete_record(record_id: int) -> None:
            # Delete through the ownership-checked repository, then rebuild the dashboard.
            run_action(lambda: database.delete_practice_record(user_id, record_id), "Practice record deleted.")
            page.go("/dashboard")

        dashboard_loading = {"active": False}

        def fetch_dashboard_data(
            from_value: str | None,
            to_value: str | None,
            target_search: str | None,
            current_history_offset: int,
            current_artwork_offset: int,
        ) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
            # Group the page's three data requests so they can run off the UI event loop.
            records = database.get_practice_records(
                user_id,
                date_from=from_value,
                date_to=to_value,
                target_search=target_search,
                limit=DASHBOARD_HISTORY_PAGE_SIZE + 1,
                offset=current_history_offset,
            )
            stats = database.get_dashboard_stats(user_id)
            artworks = database.list_artworks(
                user_id,
                limit=DASHBOARD_ARTWORK_PAGE_SIZE + 1,
                offset=current_artwork_offset,
            )
            return records, stats, artworks

        async def load_dashboard(_event=None) -> None:
            # Ignore a second refresh until the current filter/page request has completed.
            if dashboard_loading["active"]:
                return
            try:
                logger.info("Dashboard data load started.")
                # Normalize empty filters and validate ISO dates before database access.
                from_value = (start_date.value or "").strip() or None
                to_value = (end_date.value or "").strip() or None
                if from_value:
                    date.fromisoformat(from_value)
                if to_value:
                    date.fromisoformat(to_value)
                if from_value and to_value and from_value > to_value:
                    raise ValueError("The start date must not be after the end date.")
                # Show an immediate loading state while the database calls run in a worker.
                dashboard_loading["active"] = True
                apply_filters_button.disabled = True
                history_list.controls = [ft.Text("Loading your progress…", color=MUTED)]
                page.update()
                # Do not block Flet's event loop while fetching history, stats, and gallery rows.
                records, data, artworks = await asyncio.to_thread(
                    fetch_dashboard_data,
                    from_value,
                    to_value,
                    (search.value or "").strip() or None,
                    history_offset,
                    artwork_offset,
                )
                # A user may navigate away during the query; do not paint stale results.
                if page.route != "/dashboard":
                    return
                # Fetch one extra row to decide whether the next-page control should be enabled.
                has_more_history["value"] = len(records) > DASHBOARD_HISTORY_PAGE_SIZE
                has_more_artworks["value"] = len(artworks) > DASHBOARD_ARTWORK_PAGE_SIZE
                records = records[:DASHBOARD_HISTORY_PAGE_SIZE]
                artworks = artworks[:DASHBOARD_ARTWORK_PAGE_SIZE]
                logger.info(
                    "Dashboard data loaded: %d history rows and %d artworks on this page.",
                    len(records),
                    len(artworks),
                )
                # Rebuild history cards from the bounded page of owner-scoped results.
                history_list.controls.clear()
                if not records:
                    history_list.controls.append(ft.Text("No practice entries match these filters.", color=MUTED))
                for record in records:
                    correct = bool(record["is_correct"])
                    history_list.controls.append(
                        panel(
                            ft.Row(
                                [
                                    ft.Container(
                                        content=ft.Text("✓" if correct else "↻", color="#FFFFFF"),
                                        bgcolor=TEAL if correct else CORAL,
                                        padding=10,
                                        border_radius=12,
                                    ),
                                    ft.Column(
                                        [
                                            ft.Text(
                                                f"Target {record['target_char']}  ·  recognized "
                                                f"{record['recognized_char'] or '—'}",
                                                weight=ft.FontWeight.BOLD,
                                                color=INK,
                                            ),
                                            ft.Text(str(record["timestamp"]), size=11, color=MUTED),
                                            ft.Text(str(record["ai_feedback"])[:180], size=12, color=MUTED),
                                        ],
                                        expand=True,
                                        spacing=3,
                                    ),
                                    ft.TextButton("Preview", on_click=lambda _e, rid=record["id"]: show_record(rid)),
                                    ft.TextButton(
                                        "Delete",
                                        on_click=lambda _e, rid=record["id"]: delete_record(rid),
                                        style=ft.ButtonStyle(color=CORAL),
                                    ),
                                ],
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            ),
                            padding=13,
                        )
                    )

                # Calculate accuracy from aggregate counts, treating an empty account as 0%.
                summary = data["summary"]
                total = int(summary["total"] or 0)
                correct_count = int(summary["correct"] or 0)
                wrong_count = int(summary["wrong"] or 0)
                accuracy = (correct_count / total * 100) if total else 0
                stat_row.controls = [
                    statistic_card("Total attempts", str(total), PURPLE),
                    statistic_card("Correct", str(correct_count), TEAL),
                    statistic_card("Needs practice", str(wrong_count), CORAL),
                    statistic_card("Accuracy", f"{accuracy:.1f}%", "#3B82C4"),
                ]

                # Render a fixed 14-day chart so dates without practice appear as zero-height bars.
                trend = {str(item["practice_day"]): int(item["attempts"]) for item in data["trend"]}
                max_count = max(trend.values(), default=1)
                from datetime import timedelta
                trend_chart.controls = [
                    ft.Column(
                        [
                            ft.Container(
                                width=28,
                                height=max(8, int(95 * trend.get((date.today() - timedelta(days=offset)).isoformat(), 0) / max_count)),
                                bgcolor=TEAL if offset == 0 else "#9DE8D9",
                                border_radius=6,
                                tooltip=str(trend.get((date.today() - timedelta(days=offset)).isoformat(), 0)) + " attempts",
                            ),
                            ft.Text((date.today() - timedelta(days=offset)).strftime("%d"), size=9, color=MUTED),
                        ],
                        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                        alignment=ft.MainAxisAlignment.END,
                        spacing=5,
                    )
                    for offset in reversed(range(14))
                ]

                # Replace the gallery with previews from the current user's requested page.
                gallery.controls.clear()
                if not artworks:
                    gallery.controls.append(ft.Text("No saved artworks yet.", color=MUTED))
                for artwork in artworks:
                    gallery.controls.append(
                        panel(
                            ft.Column(
                                [
                                    ft.Image(
                                        src=_image_src(artwork["artwork_blob"]),
                                        width=170,
                                        height=120,
                                        fit=ft.ImageFit.CONTAIN,
                                    ),
                                    ft.Text(str(artwork["created_at"]), size=10, color=MUTED),
                                    ft.TextButton(
                                        "Delete artwork",
                                        on_click=lambda _e, aid=artwork["id"]: delete_artwork(aid),
                                    ),
                                ],
                                tight=True,
                                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                            ),
                            padding=10,
                        )
                    )
                # Keep pagination labels and controls synchronized with the current offsets.
                history_previous_button.disabled = history_offset == 0
                history_next_button.disabled = not has_more_history["value"]
                history_page_label.value = (
                    f"Page {history_offset // DASHBOARD_HISTORY_PAGE_SIZE + 1}"
                )
                artwork_previous_button.disabled = artwork_offset == 0
                artwork_next_button.disabled = not has_more_artworks["value"]
                artwork_page_label.value = (
                    f"Page {artwork_offset // DASHBOARD_ARTWORK_PAGE_SIZE + 1}"
                )
                page.update()
            # Report invalid filters separately from database failures and unexpected errors.
            except ValueError as exc:
                notify(f"Invalid filter: {exc}", error=True)
            except DatabaseError as exc:
                notify(str(exc), error=True)
            except Exception as exc:
                logger.exception("Dashboard refresh failed.")
                notify(f"Could not refresh dashboard: {exc}", error=True)
            # Restore refresh and page controls regardless of request success or failure.
            finally:
                dashboard_loading["active"] = False
                apply_filters_button.disabled = False
                if page.route == "/dashboard":
                    history_previous_button.disabled = history_offset == 0
                    history_next_button.disabled = not has_more_history["value"]
                    artwork_previous_button.disabled = artwork_offset == 0
                    artwork_next_button.disabled = not has_more_artworks["value"]

        async def apply_filters(_event=None) -> None:
            # New filters always start both history and artwork at their first pages.
            nonlocal history_offset, artwork_offset
            history_offset = 0
            artwork_offset = 0
            await load_dashboard()

        async def change_history_page(direction: int) -> None:
            # Move by one fixed page and prevent offsets from becoming negative.
            nonlocal history_offset
            history_offset = max(
                0,
                history_offset + direction * DASHBOARD_HISTORY_PAGE_SIZE,
            )
            await load_dashboard()

        async def change_artwork_page(direction: int) -> None:
            # Gallery paging uses its own offset so history navigation is unaffected.
            nonlocal artwork_offset
            artwork_offset = max(
                0,
                artwork_offset + direction * DASHBOARD_ARTWORK_PAGE_SIZE,
            )
            await load_dashboard()

        async def previous_history(_event=None) -> None:
            await change_history_page(-1)

        async def next_history(_event=None) -> None:
            await change_history_page(1)

        async def previous_artworks(_event=None) -> None:
            await change_artwork_page(-1)

        async def next_artworks(_event=None) -> None:
            await change_artwork_page(1)

        def statistic_card(label: str, value: str, color: str) -> ft.Control:
            # Use a compact responsive card for each summary metric.
            return ft.Container(
                content=ft.Column(
                    [
                        ft.Text(label, size=12, color=MUTED),
                        ft.Text(value, size=27, weight=ft.FontWeight.BOLD, color=color),
                    ],
                    spacing=5,
                ),
                bgcolor=CARD,
                padding=18,
                border_radius=16,
                border=ft.border.all(1, "#E7EAF1"),
                col={"sm": 6, "md": 3},
            )

        def delete_artwork(artwork_id: int) -> None:
            # Remove only the selected account's artwork, then refresh visible data.
            run_action(lambda: database.delete_artwork(user_id, artwork_id), "Artwork deleted.")
            page.go("/dashboard")

        # Wire controls only after callbacks exist so each button has a concrete handler.
        apply_filters_button = primary_button("Apply filters", apply_filters)
        history_previous_button = ft.TextButton(
            "Previous records",
            on_click=previous_history,
            disabled=True,
        )
        history_next_button = ft.TextButton(
            "Next records",
            on_click=next_history,
            disabled=True,
        )
        artwork_previous_button = ft.TextButton(
            "Previous art",
            on_click=previous_artworks,
            disabled=True,
        )
        artwork_next_button = ft.TextButton(
            "Next art",
            on_click=next_artworks,
            disabled=True,
        )
        # Keep the dashboard sections scrollable while preserving clear visual grouping.
        content = ft.Container(
            expand=True,
            padding=26,
            content=ft.Column(
                [
                    heading("Your learning dashboard", "Private progress, history, and saved art for this account."),
                    stat_row,
                    panel(
                        ft.Column(
                            [
                                ft.Text("Daily practice trend · last 14 days", size=16, weight=ft.FontWeight.BOLD, color=INK),
                                trend_chart,
                            ],
                            spacing=14,
                        )
                    ),
                    panel(
                        ft.Column(
                            [
                                ft.Text("Practice history", size=18, weight=ft.FontWeight.BOLD, color=INK),
                                ft.Row(
                                    [
                                        start_date,
                                        end_date,
                                        search,
                                        apply_filters_button,
                                    ],
                                    wrap=True,
                                ),
                                history_list,
                                ft.Row(
                                    [
                                        history_previous_button,
                                        history_page_label,
                                        history_next_button,
                                    ],
                                    alignment=ft.MainAxisAlignment.CENTER,
                                ),
                            ],
                            spacing=14,
                        )
                    ),
                    panel(
                        ft.Column(
                            [
                                ft.Text("Saved air art", size=18, weight=ft.FontWeight.BOLD, color=INK),
                                gallery,
                                ft.Row(
                                    [
                                        artwork_previous_button,
                                        artwork_page_label,
                                        artwork_next_button,
                                    ],
                                    alignment=ft.MainAxisAlignment.CENTER,
                                ),
                            ],
                            spacing=14,
                        )
                    ),
                ],
                scroll=ft.ScrollMode.AUTO,
                spacing=16,
                expand=True,
            ),
        )
        state["dashboard_loader"] = load_dashboard
        return page_shell(content)

    def build_settings() -> ft.Control:
        # Initialize the selector from the active session's evaluation mode.
        mode_selector = ft.Dropdown(
            label="AI evaluation mode",
            value=state["mode"],
            options=[
                ft.dropdown.Option(key="auto", text="Automatic — online with offline fallback"),
                ft.dropdown.Option(key="offline", text="Force Offline — PaddleOCR CPU"),
                ft.dropdown.Option(key="online", text="Force Online — DashScope Qwen2.5-VL"),
            ],
            width=430,
        )

        def save_settings(_event=None) -> None:
            # Apply the choice in memory; subsequent submissions use this mode immediately.
            state["mode"] = mode_selector.value or "auto"
            notify(f"Evaluation mode set to {state['mode']}.")

        # Explain the online/offline path and privacy boundaries beside the mode selector.
        content = ft.Container(
            expand=True,
            padding=28,
            content=ft.Column(
                [
                    heading("Application settings", "Choose how submitted drawings are evaluated."),
                    panel(
                        ft.Column(
                            [
                                ft.Text("Recognition pipeline", size=18, weight=ft.FontWeight.BOLD, color=INK),
                                ft.Text(
                                    "Automatic checks internet connectivity when you submit a drawing. It uses "
                                    "DashScope when available and falls back to local PaddleOCR. Local OCR is "
                                    "CPU-only; no vision language model is downloaded or run locally.",
                                    color=MUTED,
                                    width=740,
                                ),
                                mode_selector,
                                primary_button("Save mode", save_settings),
                            ],
                            spacing=16,
                        )
                    ),
                    panel(
                        ft.Column(
                            [
                                ft.Text("Privacy & device", size=18, weight=ft.FontWeight.BOLD, color=INK),
                                ft.Text(
                                    "Webcam frames are processed in memory. Face registration stores only JSON "
                                    "landmark vectors. Practice images and saved art are stored in MySQL under "
                                    "your account. Cloud evaluation sends only the submitted drawing and target "
                                    "character to DashScope.",
                                    color=MUTED,
                                    width=740,
                                ),
                                ft.Text(
                                    "Camera tracking uses MediaPipe Hands model_complexity=0. "
                                    "DASHSCOPE_API_KEY is required for online evaluation.",
                                    size=12,
                                    color=PURPLE,
                                ),
                            ],
                            spacing=12,
                        )
                    ),
                ],
                spacing=18,
                scroll=ft.ScrollMode.AUTO,
                expand=True,
            ),
        )
        return page_shell(content)

    def on_route_change(_event=None) -> None:
        # Rebuild route views from current auth state rather than keeping stale page controls.
        route = page.route or "/login"
        logger.info("Route change requested: %s", route)
        page.views.clear()
        # Redirect signed-in users away from login and protect every private route.
        if route == "/login":
            if state["user"]:
                page.go("/face" if state["enrollment_required"] else "/workspace")
                return
            page.views.append(ft.View(route, [build_login()], bgcolor=BG, padding=0))
        elif not state["user"]:
            page.go("/login")
            return
        elif state["enrollment_required"] and route != "/face":
            page.go("/face")
            return
        # Set the drawing mode before building the camera controls for its route.
        elif route == "/workspace":
            state["learning_mode"] = True
            page.views.append(ft.View(route, [build_camera_page()], bgcolor=BG, padding=0))
        elif route == "/art":
            state["learning_mode"] = False
            page.views.append(ft.View(route, [build_camera_page(free_art=True)], bgcolor=BG, padding=0))
        elif route == "/dashboard":
            page.views.append(ft.View(route, [build_dashboard()], bgcolor=BG, padding=0))
        elif route == "/face":
            page.views.append(ft.View(route, [build_face_page()], bgcolor=BG, padding=0))
        elif route == "/settings":
            page.views.append(ft.View(route, [build_settings()], bgcolor=BG, padding=0))
        else:
            page.go("/workspace")
            return
        # Paint the new route before starting its initial asynchronous dashboard fetch.
        page.update()
        if route == "/dashboard":
            logger.info("Dashboard view mounted.")
            dashboard_loader = state.pop("dashboard_loader", None)
            if dashboard_loader is not None:
                page.run_task(dashboard_loader)

    async def on_disconnect(_event=None) -> None:
        state["camera_task"] = False
        close_camera()

    page.on_route_change = on_route_change
    page.on_disconnect = on_disconnect
    page.go("/login")


if __name__ == "__main__":
    ft.app(target=main)
