"""Low-resolution, CPU-friendly webcam tracking and virtual air-writing canvas.

The camera module performs hand landmark tracking only. OCR or cloud
AI is deliberately not called here; the UI submits a drawing only when the
learner presses the submit button. Camera frames are held in memory and never
persisted.
"""

from __future__ import annotations

import base64
import io
import logging
import math
import threading
from collections import deque
from dataclasses import dataclass
from enum import Enum
from statistics import median
from typing import TYPE_CHECKING, Protocol, Sequence, cast

try:
    # Keep optional camera packages from preventing the non-camera UI from importing.
    import cv2
    from mediapipe.python.solutions import face_mesh, hands
    from PIL import Image, ImageDraw
except ImportError as exc:  # Keep the application importable when camera extras are absent.
    cv2 = None
    face_mesh = None
    hands = None
    Image = None
    ImageDraw = None
    _IMPORT_ERROR: Exception | None = exc
else:
    _IMPORT_ERROR = None

if TYPE_CHECKING:
    from mediapipe.python.solutions.face_mesh import FaceMesh as FaceMeshTracker
    from mediapipe.python.solutions.hands import Hands as HandsTracker

from config import Settings, get_settings


logger = logging.getLogger(__name__)


class CameraStatus(str, Enum):
    CONNECTED = "Camera Connected"
    NOT_DETECTED = "Camera Not Detected"
    PERMISSION_DENIED = "Permission Denied"
    UNAVAILABLE = "Camera dependencies unavailable"


@dataclass(frozen=True)
class VisionFrame:
    """A camera preview frame and its hand-tracking state."""

    status: CameraStatus
    camera_base64: str | None
    drawing_png: bytes
    hand_pose: str | None
    pen_down: bool
    pen_position: tuple[float, float] | None
    face_embedding: tuple[float, ...] | None
    has_drawing: bool


class _Landmark(Protocol):
    """Coordinates exposed by MediaPipe's normalized landmark objects."""

    x: float
    y: float
    z: float


class _HandLandmarkList(Protocol):
    """The hand landmark collection consumed by tracking and drawing."""

    landmark: Sequence[_Landmark]


class _HandResult(Protocol):
    """Typed view of the hand result fields omitted from MediaPipe's stubs."""

    multi_hand_landmarks: Sequence[_HandLandmarkList] | None
    multi_handedness: Sequence[_Handedness] | None


class _HandClassification(Protocol):
    """Confidence score attached to MediaPipe's handedness classification."""

    score: float


class _Handedness(Protocol):
    """Typed view of a MediaPipe hand classification group."""

    classification: Sequence[_HandClassification]


class _FaceResult(Protocol):
    """Typed view of the face result fields omitted from MediaPipe's stubs."""

    multi_face_landmarks: Sequence[_HandLandmarkList] | None


class CameraVision:
    """Manage a webcam, MediaPipe landmarks, and a persistent virtual canvas."""

    CANVAS_WIDTH = 720
    CANVAS_HEIGHT = 480
    CANVAS_RENDER_SCALE = 2
    CANVAS_BACKGROUND = "#1D2842"
    PEN_COLOR = "#2563EB"
    PEN_COLOR_BGR = (235, 99, 37)
    THUMB_MARKER_BGR = (0, 140, 255)
    MIDDLE_MARKER_BGR = (220, 0, 220)
    CONTACT_ENGAGE_RATIO = 0.30
    CONTACT_RELEASE_RATIO = 0.45
    HAND_PRESENCE_CONFIDENCE = 0.75
    TIP_SMOOTHING_BASE_ALPHA = 0.38
    TIP_SMOOTHING_SPEED_GAIN = 6.0
    TIP_SMOOTHING_MAX_ALPHA = 0.85
    TIP_FILTER_WINDOW = 3
    MIN_TIP_MOVEMENT = 0.0003

    def __init__(self, settings: Settings | None = None, camera_index: int | None = None) -> None:
        # Initialize synchronized camera, tracker, pen, and canvas state for this session.
        self.settings = settings or get_settings()
        self.camera_index = self.settings.camera_index if camera_index is None else camera_index
        self._lock = threading.RLock()
        self._capture = None
        self._hands: HandsTracker | None = None
        self._face_mesh: FaceMeshTracker | None = None
        self._last_point: tuple[int, int] | None = None
        self._pinch_active = False
        self._last_tip_position: tuple[float, float] | None = None
        self._tip_samples: deque[tuple[float, float]] = deque(
            maxlen=self.TIP_FILTER_WINDOW
        )
        self._has_drawing = False
        self._canvas = None
        self._canvas_draw = None
        self._status = CameraStatus.UNAVAILABLE if _IMPORT_ERROR else CameraStatus.NOT_DETECTED

        # Allocate the high-resolution drawing surface only when its image dependencies exist.
        image_module = Image
        draw_module = ImageDraw
        if _IMPORT_ERROR is None and image_module is not None and draw_module is not None:
            render_size = (
                self.CANVAS_WIDTH * self.CANVAS_RENDER_SCALE,
                self.CANVAS_HEIGHT * self.CANVAS_RENDER_SCALE,
            )
            self._canvas = image_module.new("RGB", render_size, self.CANVAS_BACKGROUND)
            self._canvas_draw = draw_module.Draw(self._canvas)
            self._start_camera()
        else:
            self._status = CameraStatus.UNAVAILABLE

    @property
    def status(self) -> CameraStatus:
        return self._status

    @property
    def has_drawing(self) -> bool:
        return self._has_drawing

    def _start_camera(self) -> None:
        """Open a modest-resolution capture stream and CPU MediaPipe trackers."""
        # Resolve optional modules locally so missing packages produce a clear status.
        cv2_module = cv2
        hand_module = hands
        face_module = face_mesh
        if cv2_module is None or hand_module is None or face_module is None:
            self._status = CameraStatus.UNAVAILABLE
            logger.error(
                "OpenCV or MediaPipe Solutions is unavailable; "
                "reinstall dependencies from requirements.txt."
            )
            return
        try:
            # Use a small, single-buffer stream to reduce latency and memory use.
            self._capture = cv2_module.VideoCapture(self.camera_index)
            self._capture.set(cv2_module.CAP_PROP_FRAME_WIDTH, 640)
            self._capture.set(cv2_module.CAP_PROP_FRAME_HEIGHT, 480)
            self._capture.set(cv2_module.CAP_PROP_BUFFERSIZE, 1)
            if not self._capture.isOpened():
                self._status = CameraStatus.NOT_DETECTED
                self._capture.release()
                self._capture = None
                return

            # Configure one low-complexity hand tracker and one lightweight face tracker.
            self._hands = hand_module.Hands(
                static_image_mode=False,
                max_num_hands=1,
                model_complexity=0,
                min_detection_confidence=0.70,
                min_tracking_confidence=0.55,
            )
            self._face_mesh = face_module.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.55,
                min_tracking_confidence=0.55,
            )
            self._status = CameraStatus.CONNECTED
        except Exception as exc:
            message = str(exc).lower()
            self._status = (
                CameraStatus.PERMISSION_DENIED
                if "permission" in message or "access denied" in message
                else CameraStatus.NOT_DETECTED
            )
            logger.exception("Could not initialize webcam or MediaPipe.")
            self.close()

    def process_frame(
        self,
        *,
        include_preview: bool = True,
        track_face: bool = True,
    ) -> VisionFrame:
        """Track one frame, optionally encoding display images for the UI."""
        # Return a stable empty result if camera or MediaPipe setup is unavailable.
        cv2_module = cv2
        hands_tracker = self._hands
        face_tracker = self._face_mesh
        if (
            self._status != CameraStatus.CONNECTED
            or self._capture is None
            or cv2_module is None
            or hands_tracker is None
            or face_tracker is None
        ):
            return self._empty_frame(include_preview=include_preview)
        with self._lock:
            # Serialize capture, landmark processing, and canvas updates across UI tasks.
            try:
                ok, frame = self._capture.read()
            except Exception:
                logger.exception("Webcam frame read failed.")
                self._status = CameraStatus.NOT_DETECTED
                return self._empty_frame(include_preview=include_preview)
            if not ok or frame is None:
                self._status = CameraStatus.NOT_DETECTED
                return self._empty_frame(include_preview=include_preview)

            # Mirror the view for natural interaction, then convert it for MediaPipe.
            frame = cv2_module.flip(frame, 1)
            rgb_frame = cv2_module.cvtColor(frame, cv2_module.COLOR_BGR2RGB)
            # The legacy Solutions runtime exposes these fields, but its stubs type
            # process() as a bare NamedTuple without the result-field declarations.
            # Run hand tracking every frame but face tracking only when the caller requests it.
            hand_result = cast(_HandResult, hands_tracker.process(rgb_frame))
            face_result = (
                cast(_FaceResult, face_tracker.process(rgb_frame))
                if track_face
                else None
            )
            hand_pose = None
            pen_down = False
            pen_position = None

            # Accept only confident hand results; the index tip drives the virtual pen.
            if hand_result.multi_hand_landmarks and self._has_confident_hand(hand_result):
                landmarks = hand_result.multi_hand_landmarks[0].landmark
                hand_pose = self._classify_hand_pose(landmarks)
                tip = landmarks[8]
                pen_position = (float(tip.x), float(tip.y))
                if self._is_pen_down(landmarks):
                    pen_down = self._track_tip((float(tip.x), float(tip.y)))
                    if self._last_tip_position is not None:
                        pen_position = self._last_tip_position
                else:
                    self._reset_tip_tracking()
                self._draw_fingertip_markers(frame, landmarks)
            else:
                self._reset_tip_tracking()

            # Create an in-memory face descriptor only on routes that requested face tracking.
            face_embedding = None
            if face_result is not None and face_result.multi_face_landmarks:
                face_landmarks = face_result.multi_face_landmarks[0].landmark
                face_embedding = self._face_vector(face_landmarks)
                self._draw_face_outline(frame, face_landmarks)

            # Overlay concise tracking status before encoding an optional preview image.
            label = f"{self._status.value}  |  {hand_pose or 'Show a hand'}"
            cv2_module.putText(
                frame,
                label,
                (12, 28),
                cv2_module.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 240, 240),
                2,
            )
            encoded = None
            drawing_png = b""
            # JPEG camera preview and PNG drawing snapshots are skipped on fast UI-only frames.
            if include_preview:
                success, buffer = cv2_module.imencode(
                    ".jpg",
                    frame,
                    [int(cv2_module.IMWRITE_JPEG_QUALITY), 72],
                )
                encoded = (
                    base64.b64encode(buffer.tobytes()).decode("ascii")
                    if success
                    else None
                )
            if include_preview:
                drawing_png = self.export_canvas()
            return VisionFrame(
                status=self._status,
                camera_base64=encoded,
                drawing_png=drawing_png,
                hand_pose=hand_pose,
                pen_down=pen_down,
                pen_position=pen_position,
                face_embedding=tuple(face_embedding) if face_embedding is not None else None,
                has_drawing=self._has_drawing,
            )

    @classmethod
    def _has_confident_hand(cls, result: _HandResult) -> bool:
        """Ignore hand landmarks unless MediaPipe also reports a confident hand."""
        # Require a usable handedness score to reduce false detections in the background.
        handedness = result.multi_handedness
        if not handedness or not handedness[0].classification:
            return False
        confidence = float(handedness[0].classification[0].score)
        return math.isfinite(confidence) and confidence >= cls.HAND_PRESENCE_CONFIDENCE

    def _track_tip(self, position: tuple[float, float]) -> bool:
        """Reject isolated landmark spikes and smooth active pen motion."""
        # A short median window suppresses isolated spikes without adding a long delay.
        self._tip_samples.append(position)
        if len(self._tip_samples) == self.TIP_FILTER_WINDOW:
            position = (
                median(sample[0] for sample in self._tip_samples),
                median(sample[1] for sample in self._tip_samples),
            )
        if self._last_tip_position is None:
            self._last_tip_position = position
            self._draw_tip(position)
            return True

        previous = self._last_tip_position
        raw_movement = math.hypot(
            position[0] - previous[0],
            position[1] - previous[1],
        )
        # Move the filter faster for large deliberate motions and slower for small jitter.
        alpha = min(
            self.TIP_SMOOTHING_MAX_ALPHA,
            self.TIP_SMOOTHING_BASE_ALPHA
            + raw_movement * self.TIP_SMOOTHING_SPEED_GAIN,
        )
        smoothed = (
            previous[0] + alpha * (position[0] - previous[0]),
            previous[1] + alpha * (position[1] - previous[1]),
        )
        movement = math.hypot(
            smoothed[0] - previous[0],
            smoothed[1] - previous[1],
        )
        self._last_tip_position = smoothed
        # Ignore sub-pixel movement so sensor noise does not thicken stationary strokes.
        if movement >= self.MIN_TIP_MOVEMENT:
            self._draw_tip(smoothed)
        return True

    def _draw_tip(self, position: tuple[float, float]) -> None:
        # Map normalized camera coordinates to the high-resolution canvas and clamp edges.
        point = (
            max(
                0,
                min(
                    self.CANVAS_WIDTH * self.CANVAS_RENDER_SCALE - 1,
                    int(position[0] * self.CANVAS_WIDTH * self.CANVAS_RENDER_SCALE),
                ),
            ),
            max(
                0,
                min(
                    self.CANVAS_HEIGHT * self.CANVAS_RENDER_SCALE - 1,
                    int(position[1] * self.CANVAS_HEIGHT * self.CANVAS_RENDER_SCALE),
                ),
            ),
        )
        self._draw_point(point)

    def _reset_tip_tracking(self) -> None:
        """Lift the virtual pen and break the line between separate pinches."""
        self._last_point = None
        self._last_tip_position = None
        self._tip_samples.clear()
        self._pinch_active = False

    def _is_pen_down(self, landmarks) -> bool:
        """Require thumb, middle, and index fingertip contact to lower the pen."""
        # Use a wider release threshold than engage threshold to prevent grip flicker.
        contact_ratio = self._pen_contact_ratio(landmarks)
        threshold = (
            self.CONTACT_RELEASE_RATIO
            if self._pinch_active
            else self.CONTACT_ENGAGE_RATIO
        )
        self._pinch_active = contact_ratio <= threshold
        return self._pinch_active

    @staticmethod
    def _pen_contact_ratio(landmarks) -> float:
        """Measure the cluster radius of the three writing fingertips in 3D."""
        # Compare fingertip spread with palm width so the grip threshold scales per hand.
        tips = (landmarks[4], landmarks[8], landmarks[12])
        center = (
            sum(float(tip.x) for tip in tips) / len(tips),
            sum(float(tip.y) for tip in tips) / len(tips),
            sum(float(tip.z) for tip in tips) / len(tips),
        )
        contact_radius = max(
            math.sqrt(
                (float(tip.x) - center[0]) ** 2
                + (float(tip.y) - center[1]) ** 2
                + (float(tip.z) - center[2]) ** 2
            )
            for tip in tips
        )
        index_mcp = landmarks[5]
        pinky_mcp = landmarks[17]
        palm_width = CameraVision._landmark_distance(index_mcp, pinky_mcp)
        return contact_radius / max(palm_width, 1e-6)

    @staticmethod
    def _landmark_distance(first: _Landmark, second: _Landmark) -> float:
        """Return the Euclidean distance between two normalized 3D landmarks."""
        return math.sqrt(
            (float(first.x) - float(second.x)) ** 2
            + (float(first.y) - float(second.y)) ** 2
            + (float(first.z) - float(second.z)) ** 2
        )

    @staticmethod
    def _classify_hand_pose(landmarks) -> str:
        """Classify pen grip and general hand presence, without control signs."""
        # MediaPipe image coordinates increase downwards; extended fingertips
        # sit above their corresponding PIP joints for these four fingers.
        # Hand labels are informational; only three-tip contact activates the pen.
        extended = [
            landmarks[8].y < landmarks[6].y,
            landmarks[12].y < landmarks[10].y,
            landmarks[16].y < landmarks[14].y,
            landmarks[20].y < landmarks[18].y,
        ]
        contact_ratio = CameraVision._pen_contact_ratio(landmarks)
        if contact_ratio <= CameraVision.CONTACT_RELEASE_RATIO:
            return "pinch"
        if not any(extended):
            return "closed_hand"
        return "hand"

    def _draw_point(self, point: tuple[int, int]) -> None:
        if self._canvas_draw is not None:
            # Join consecutive points with a rounded blue stroke and fill its endpoint.
            if self._last_point is not None:
                self._canvas_draw.line(
                    (self._last_point, point),
                    fill=self.PEN_COLOR,
                    width=10 * self.CANVAS_RENDER_SCALE,
                    joint="curve",
                )
            radius = 5 * self.CANVAS_RENDER_SCALE
            self._canvas_draw.ellipse(
                (point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius),
                fill=self.PEN_COLOR,
            )
            self._has_drawing = True
        self._last_point = point

    @staticmethod
    def _draw_fingertip_markers(
        frame,
        landmarks: Sequence[_Landmark],
    ) -> None:
        """Mark thumb, index, and middle fingertips with distinct colors."""
        # Convert normalized landmarks to frame pixels before drawing outlined markers.
        cv2_module = cv2
        if cv2_module is None:
            return
        height, width = frame.shape[:2]
        markers = (
            (4, CameraVision.THUMB_MARKER_BGR, 10),
            (8, CameraVision.PEN_COLOR_BGR, 7),
            (12, CameraVision.MIDDLE_MARKER_BGR, 4),
        )
        visible_markers = []
        for landmark_index, color, radius in markers:
            landmark = landmarks[landmark_index]
            point = (
                max(0, min(width - 1, int(float(landmark.x) * width))),
                max(0, min(height - 1, int(float(landmark.y) * height))),
            )
            visible_markers.append((point, color, radius))
            cv2_module.circle(
                frame,
                point,
                radius + 2,
                (18, 24, 39),
                4,
                lineType=cv2_module.LINE_AA,
            )
        for point, color, radius in visible_markers:
            cv2_module.circle(
                frame,
                point,
                radius,
                color,
                2,
                lineType=cv2_module.LINE_AA,
            )

    @staticmethod
    def _draw_face_outline(frame, landmarks: Sequence[_Landmark]) -> None:
        """Show a light face bounding box in the live camera preview."""
        # Bound all face landmarks to the image and skip degenerate rectangles.
        cv2_module = cv2
        if cv2_module is None or not landmarks:
            return
        height, width = frame.shape[:2]
        left = max(0, int(min(point.x for point in landmarks) * width))
        top = max(0, int(min(point.y for point in landmarks) * height))
        right = min(width - 1, int(max(point.x for point in landmarks) * width))
        bottom = min(height - 1, int(max(point.y for point in landmarks) * height))
        if right <= left or bottom <= top:
            return
        color = (110, 235, 180)
        cv2_module.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2_module.putText(
            frame,
            "FACE",
            (left, max(top - 8, 18)),
            cv2_module.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

    @staticmethod
    def _face_vector(landmarks) -> list[float]:
        """Build a translation/scale-normalized landmark descriptor in memory.

        This geometric descriptor is not a trained face-recognition embedding
        and should be treated as a convenience signal, not strong identity
        proof or a production biometric security factor.
        """
        # Normalize landmark coordinates into a translation- and scale-stable descriptor.
        xs = [float(point.x) for point in landmarks]
        ys = [float(point.y) for point in landmarks]
        zs = [float(point.z) for point in landmarks]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        scale = max(max_x - min_x, max_y - min_y, 1e-6)
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        return [
            coordinate
            for x, y, z in zip(xs, ys, zs)
            for coordinate in ((x - center_x) / scale, (y - center_y) / scale, z / scale)
        ]

    def clear_canvas(self) -> None:
        """Clear all virtual strokes without changing the camera state."""
        with self._lock:
            # Repaint the drawing surface, then reset pen state so the next stroke starts cleanly.
            if self._canvas is not None:
                self._canvas.paste(
                    self.CANVAS_BACKGROUND,
                    (0, 0, *self._canvas.size),
                )
                draw_module = ImageDraw
                if draw_module is None:
                    raise RuntimeError("Pillow drawing utilities are unavailable.")
                self._canvas_draw = draw_module.Draw(self._canvas)
            self._has_drawing = False
            self._reset_tip_tracking()

    def export_canvas(self) -> bytes:
        """Return a PNG snapshot of the virtual canvas, never a camera frame."""
        with self._lock:
            # Downsample the antialiased render for storage and OCR consumption.
            if self._canvas is None:
                return b""
            output = io.BytesIO()
            image_module = Image
            if image_module is None:
                return b""
            preview = self._canvas.resize(
                (self.CANVAS_WIDTH, self.CANVAS_HEIGHT),
                resample=image_module.Resampling.LANCZOS,
            )
            preview.save(output, format="PNG")
            return output.getvalue()

    def _empty_frame(self, *, include_preview: bool = True) -> VisionFrame:
        """Return a stable frame payload when the webcam is unavailable."""
        # Preserve the expected frame shape so UI callers need no failure-specific branch.
        return VisionFrame(
            status=self._status,
            camera_base64=None,
            drawing_png=self.export_canvas() if include_preview else b"",
            hand_pose=None,
            pen_down=False,
            pen_position=None,
            face_embedding=None,
            has_drawing=self._has_drawing,
        )

    def close(self) -> None:
        """Release camera and MediaPipe resources idempotently."""
        # Detach each resource before releasing it so repeated cleanup remains safe.
        capture, self._capture = self._capture, None
        if capture is not None:
            try:
                capture.release()
            except Exception:
                logger.exception("Error releasing webcam.")
        for tracker_name in ("_hands", "_face_mesh"):
            tracker = getattr(self, tracker_name, None)
            if tracker is not None:
                try:
                    tracker.close()
                except Exception:
                    logger.exception("Error closing MediaPipe tracker.")
                setattr(self, tracker_name, None)
