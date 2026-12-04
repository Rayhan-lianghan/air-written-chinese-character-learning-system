"""Account authentication and privacy-conscious face-vector matching."""

from __future__ import annotations

import logging
import math
import re
import statistics
from typing import Sequence

import bcrypt

from config import Settings, get_settings
from db import Database


logger = logging.getLogger(__name__)
_USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,80}$")


class AuthenticationError(ValueError):
    """Raised when account credentials or biometric verification fail."""


def hash_password(password: str) -> str:
    """Hash a password with bcrypt; reject inputs beyond bcrypt's byte limit."""
    # Validate both the human-readable minimum and bcrypt's UTF-8 byte limit.
    if not isinstance(password, str) or len(password) < 8:
        raise ValueError("Password must contain at least 8 characters.")
    if len(password.encode("utf-8")) > 72:
        raise ValueError("Password must be no more than 72 UTF-8 bytes.")
    # Store only bcrypt's salted digest, never the original password.
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    """Compare a candidate password to a stored bcrypt hash safely."""
    # Reject unexpected input types before passing values to the bcrypt library.
    if not isinstance(password, str) or not isinstance(password_hash, str):
        return False
    try:
        # bcrypt performs the constant-time hash comparison.
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("ascii"))
    except (ValueError, UnicodeEncodeError):
        logger.warning("Stored password hash was malformed.")
        return False


class AuthService:
    """Account operations backed by the ownership-aware MySQL repository."""

    def __init__(self, database: Database, settings: Settings | None = None) -> None:
        self.database = database
        self.settings = settings or get_settings()

    def register(self, username: str, password: str) -> int:
        """Validate credentials and create a new password-hashed account."""
        # Trim the account name and enforce the supported character/length policy.
        normalized = username.strip()
        if not _USERNAME_PATTERN.fullmatch(normalized):
            raise ValueError("Use 3–80 letters, numbers, dots, underscores, or hyphens for your username.")
        return self.database.create_user(normalized, hash_password(password))

    def login(self, username: str, password: str) -> dict[str, int | str]:
        """Authenticate a username/password pair without revealing account existence."""
        # Use the same error for an unknown name and a bad password.
        user = self.database.get_user_by_username(username.strip())
        if not user or not verify_password(password, user["hashed_password"]):
            raise AuthenticationError("Incorrect username or password.")
        return {"id": int(user["id"]), "username": str(user["username"])}

    def register_face(self, user_id: int, embedding: Sequence[float]) -> None:
        """Store only a validated numeric face-landmark vector as JSON."""
        # Validate the vector before handing it to the database persistence layer.
        vector = self._validated_face_vector(embedding)
        self.database.add_face_embedding(user_id, vector)

    def replace_face(self, user_id: int, embedding: Sequence[float]) -> None:
        """Replace this account's enrolled vectors with one stable face vector."""
        # Normalize input validation before replacing this account's templates.
        vector = self._validated_face_vector(embedding)
        self.database.replace_face_embeddings(user_id, vector)

    @classmethod
    def _validated_face_vector(cls, embedding: Sequence[float]) -> list[float]:
        vector = cls._validated_vector(embedding)
        if len(vector) < 300:
            raise ValueError("Face vector is incomplete. Ensure your face is clearly visible.")
        return vector

    def verify_face(self, user_id: int, embedding: Sequence[float]) -> bool:
        """Match a current vector against the account's enrolled vectors."""
        # Canonicalize the live sample, then compare it only with this user's saved samples.
        candidate = self._canonical_face_vector(self._validated_vector(embedding))
        enrolled = self.database.get_user_face_embeddings(user_id)
        if not enrolled:
            return False
        threshold = self.settings.face_match_threshold
        for saved_vector in enrolled:
            saved = self._canonical_face_vector(self._validated_vector(saved_vector))
            if len(saved) != len(candidate):
                logger.warning("Ignoring stored face vector with a different dimension.")
                continue
            # Euclidean distance is meaningful only for matching vector dimensions.
            distance = math.sqrt(sum((left - right) ** 2 for left, right in zip(saved, candidate)))
            if distance <= threshold:
                return True
        return False

    def identify_face(self, embedding: Sequence[float]) -> dict[str, int | str] | None:
        """Identify the closest uniquely matching enrolled account for demo sign-in."""
        # Face sign-in needs a full descriptor before database candidates are compared.
        candidate = self._canonical_face_vector(self._validated_vector(embedding))
        if len(candidate) < 300:
            raise ValueError("Face vector is incomplete. Ensure your face is clearly visible.")

        # Keep each account's closest stored sample, ignoring malformed templates.
        distances: dict[int, tuple[str, float]] = {}
        for stored in self.database.get_face_login_candidates():
            user_id = int(stored["user_id"])
            username = str(stored["username"])
            try:
                saved_vector = self._canonical_face_vector(
                    self._validated_vector(stored["embedding"])
                )
            except ValueError:
                logger.warning("Ignoring malformed face vector for user id %s.", user_id)
                continue
            if len(saved_vector) != len(candidate):
                logger.warning("Ignoring stored face vector with a different dimension.")
                continue

            distance = math.sqrt(
                sum((left - right) ** 2 for left, right in zip(saved_vector, candidate))
            )
            current = distances.get(user_id)
            if current is None or distance < current[1]:
                distances[user_id] = (username, distance)

        # Sort candidates by distance so the closest valid account is evaluated first.
        matches = sorted(
            ((user_id, username, distance) for user_id, (username, distance) in distances.items()),
            key=lambda match: match[2],
        )
        # Reject both poor matches and cases where more than one account matches.
        if not matches or matches[0][2] > self.settings.face_match_threshold:
            return None
        if len(matches) > 1 and matches[1][2] <= self.settings.face_match_threshold:
            logger.warning("Rejecting ambiguous face login with multiple matching accounts.")
            return None

        user_id = matches[0][0]
        username = matches[0][1]
        return {"id": user_id, "username": username}

    @staticmethod
    def _canonical_face_vector(vector: list[float]) -> list[float]:
        """Align MediaPipe face landmarks for roll, translation, and scale."""
        landmark_count = 468
        if len(vector) != landmark_count * 3:
            return vector

        # Reshape flat xyz values so eye alignment and geometric normalization are explicit.
        points = [
            (vector[index], vector[index + 1], vector[index + 2])
            for index in range(0, len(vector), 3)
        ]
        left_eye = points[33]
        right_eye = points[263]
        eye_dx = right_eye[0] - left_eye[0]
        eye_dy = right_eye[1] - left_eye[1]
        if math.hypot(eye_dx, eye_dy) <= 1e-6:
            return vector

        # Rotate the eye line horizontal, then center and scale the whole landmark cloud.
        angle = math.atan2(eye_dy, eye_dx)
        cosine = math.cos(angle)
        sine = math.sin(angle)
        rotated = [
            (
                x * cosine + y * sine,
                -x * sine + y * cosine,
                z,
            )
            for x, y, z in points
        ]
        min_x = min(point[0] for point in rotated)
        max_x = max(point[0] for point in rotated)
        min_y = min(point[1] for point in rotated)
        max_y = max(point[1] for point in rotated)
        scale = max(max_x - min_x, max_y - min_y, 1e-6)
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        center_z = statistics.median(point[2] for point in rotated)
        return [
            coordinate
            for x, y, z in rotated
            for coordinate in (
                (x - center_x) / scale,
                (y - center_y) / scale,
                (z - center_z) / scale,
            )
        ]

    @staticmethod
    def _validated_vector(embedding: Sequence[float]) -> list[float]:
        """Return finite floats and reject malformed or empty biometric values."""
        # Reject strings and empty collections before numeric conversion.
        if isinstance(embedding, (str, bytes)) or not embedding:
            raise ValueError("A face embedding vector is required.")
        try:
            vector = [float(value) for value in embedding]
        except (TypeError, ValueError) as exc:
            raise ValueError("Face embedding must contain numeric values.") from exc
        # Non-finite coordinates cannot be safely normalized or compared.
        if any(not math.isfinite(value) for value in vector):
            raise ValueError("Face embedding must contain only finite numbers.")
        return vector
