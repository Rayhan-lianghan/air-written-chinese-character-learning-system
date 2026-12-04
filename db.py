"""MySQL persistence layer with explicit per-user ownership checks.

The application never accepts a user id from a UI record action without
including it in the SQL predicate. Practice drawings are stored alongside
their practice record so that a history preview remains tied to that record.
"""

from __future__ import annotations

import json
import logging
import re
from contextlib import contextmanager
from typing import Any, Iterator

import mysql.connector
from mysql.connector import IntegrityError

from config import Settings, get_settings


logger = logging.getLogger(__name__)


class DatabaseError(RuntimeError):
    """Raised when persistence is unavailable or a database operation fails."""


class UnauthorizedDataAccess(PermissionError):
    """Raised when a user attempts to access a record owned by someone else."""


class RecordNotFound(LookupError):
    """Raised when a requested row does not exist."""


class Database:
    """Small MySQL repository; all user-owned methods require a user id."""

    def __init__(self, settings: Settings | None = None) -> None:
        # Share the already-validated runtime settings across every repository call.
        self.settings = settings or get_settings()

    @contextmanager
    def _connection(self, *, create_database: bool = False) -> Iterator[Any]:
        """Create and reliably close an individual MySQL connection."""
        try:
            # Validate the identifier before interpolating it into the CREATE DATABASE statement.
            if create_database:
                if not re.fullmatch(r"[A-Za-z0-9_]+", self.settings.mysql_database):
                    raise ValueError("MYSQL_DATABASE may contain only letters, digits, and underscores.")
                connection = mysql.connector.connect(
                    host=self.settings.mysql_host,
                    port=self.settings.mysql_port,
                    user=self.settings.mysql_user,
                    password=self.settings.mysql_password,
                    connection_timeout=8,
                )
            else:
                # Normal operations connect directly to the configured application database.
                connection = mysql.connector.connect(
                    host=self.settings.mysql_host,
                    port=self.settings.mysql_port,
                    user=self.settings.mysql_user,
                    password=self.settings.mysql_password,
                    database=self.settings.mysql_database,
                    connection_timeout=8,
                )
        # Convert connection/configuration failures into a stable application-level error.
        except (mysql.connector.Error, ValueError) as exc:
            logger.exception("Could not connect to MySQL.")
            raise DatabaseError("MySQL connection failed. Check the server and .env settings.") from exc

        # Always release a successfully opened connection, including when a query raises.
        try:
            yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create the configured database and required tables if absent."""
        # Create the database first because table creation requires it to exist.
        with self._connection(create_database=True) as connection:
            cursor = connection.cursor()
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{self.settings.mysql_database}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
            connection.commit()
            cursor.close()

        # Keep schema definitions centralized so initialization is repeatable and idempotent.
        table_statements = (
            """
            CREATE TABLE IF NOT EXISTS users (
                id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(80) NOT NULL UNIQUE,
                hashed_password VARCHAR(255) NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB
            """,
            """
            CREATE TABLE IF NOT EXISTS face_embeddings (
                id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
                user_id BIGINT UNSIGNED NOT NULL,
                embedding_json JSON NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                CONSTRAINT fk_face_embeddings_user FOREIGN KEY (user_id)
                    REFERENCES users(id) ON DELETE CASCADE,
                INDEX idx_face_embeddings_user (user_id)
            ) ENGINE=InnoDB
            """,
            """
            CREATE TABLE IF NOT EXISTS practice_records (
                id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
                user_id BIGINT UNSIGNED NOT NULL,
                target_char VARCHAR(16) NOT NULL,
                recognized_char VARCHAR(64) NOT NULL DEFAULT '',
                ai_feedback TEXT NOT NULL,
                is_correct BOOLEAN NOT NULL,
                drawing_blob LONGBLOB NULL,
                timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                CONSTRAINT fk_practice_records_user FOREIGN KEY (user_id)
                    REFERENCES users(id) ON DELETE CASCADE,
                INDEX idx_practice_user_time (user_id, timestamp),
                INDEX idx_practice_user_target (user_id, target_char)
            ) ENGINE=InnoDB
            """,
            """
            CREATE TABLE IF NOT EXISTS saved_artworks (
                id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
                user_id BIGINT UNSIGNED NOT NULL,
                artwork_blob LONGBLOB NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                CONSTRAINT fk_saved_artworks_user FOREIGN KEY (user_id)
                    REFERENCES users(id) ON DELETE CASCADE,
                INDEX idx_saved_artworks_user_time (user_id, created_at)
            ) ENGINE=InnoDB
            """,
        )
        # Create all related tables together and roll back the schema transaction on failure.
        with self._connection() as connection:
            cursor = connection.cursor()
            try:
                for statement in table_statements:
                    cursor.execute(statement)
                connection.commit()
            except mysql.connector.Error as exc:
                connection.rollback()
                logger.exception("Could not initialize MySQL tables.")
                raise DatabaseError("MySQL schema initialization failed.") from exc
            finally:
                cursor.close()

    def create_user(self, username: str, hashed_password: str) -> int:
        """Create a user and return its database id."""
        try:
            # Parameter binding prevents user-provided values from becoming SQL syntax.
            with self._connection() as connection:
                cursor = connection.cursor()
                cursor.execute(
                    "INSERT INTO users (username, hashed_password) VALUES (%s, %s)",
                    (username, hashed_password),
                )
                connection.commit()
                user_id = int(cursor.lastrowid)
                cursor.close()
                return user_id
        # Report duplicate usernames separately from general database failures.
        except IntegrityError as exc:
            raise ValueError("That username is already registered.") from exc
        except mysql.connector.Error as exc:
            logger.exception("Could not create user.")
            raise DatabaseError("Could not create the account.") from exc

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        """Return authentication fields for a username, if it exists."""
        # Read only fields required by password login, never expose unrelated user data.
        with self._connection() as connection:
            cursor = connection.cursor(dictionary=True)
            cursor.execute(
                "SELECT id, username, hashed_password FROM users WHERE username = %s",
                (username,),
            )
            row = cursor.fetchone()
            cursor.close()
            return row

    def get_user_face_embeddings(self, user_id: int) -> list[list[float]]:
        """Read only the caller's stored JSON face vectors."""
        # Validate the session id and include it in the query ownership predicate.
        self._validate_user_id(user_id)
        with self._connection() as connection:
            cursor = connection.cursor()
            cursor.execute(
                "SELECT embedding_json FROM face_embeddings WHERE user_id = %s ORDER BY id DESC",
                (user_id,),
            )
            rows = cursor.fetchall()
            cursor.close()
        return [json.loads(row[0]) if isinstance(row[0], str) else row[0] for row in rows]

    def get_face_login_candidates(self) -> list[dict[str, Any]]:
        """Return face templates and usernames only for internal identity matching."""
        # Face login compares vectors across accounts but deliberately omits password hashes.
        with self._connection() as connection:
            cursor = connection.cursor(dictionary=True)
            cursor.execute(
                """
                SELECT u.id AS user_id, u.username, f.embedding_json
                FROM face_embeddings AS f
                INNER JOIN users AS u ON u.id = f.user_id
                ORDER BY f.id DESC
                """
            )
            rows = cursor.fetchall()
            cursor.close()
        # Decode MySQL JSON values while returning a small, explicit candidate shape.
        return [
            {
                "user_id": int(row["user_id"]),
                "username": str(row["username"]),
                "embedding": (
                    json.loads(row["embedding_json"])
                    if isinstance(row["embedding_json"], str)
                    else row["embedding_json"]
                ),
            }
            for row in rows
        ]

    def add_face_embedding(self, user_id: int, embedding: list[float]) -> int:
        """Persist a face vector as JSON; no face image is accepted or stored."""
        self._validate_user_id(user_id)
        # Serialize only numeric vector data and reject NaN/Infinity before persistence.
        payload = json.dumps(embedding, separators=(",", ":"), allow_nan=False)
        with self._connection() as connection:
            cursor = connection.cursor()
            cursor.execute(
                "INSERT INTO face_embeddings (user_id, embedding_json) VALUES (%s, %s)",
                (user_id, payload),
            )
            connection.commit()
            embedding_id = int(cursor.lastrowid)
            cursor.close()
            return embedding_id

    def replace_face_embeddings(self, user_id: int, embedding: list[float]) -> int:
        """Replace only this user's stored face vectors in one transaction."""
        self._validate_user_id(user_id)
        # Prepare the replacement before deleting the old sample so invalid data cannot erase it.
        payload = json.dumps(embedding, separators=(",", ":"), allow_nan=False)
        with self._connection() as connection:
            cursor = connection.cursor()
            # Delete and insert within one transaction to avoid a partially updated profile.
            try:
                cursor.execute(
                    "DELETE FROM face_embeddings WHERE user_id = %s",
                    (user_id,),
                )
                cursor.execute(
                    "INSERT INTO face_embeddings (user_id, embedding_json) VALUES (%s, %s)",
                    (user_id, payload),
                )
                connection.commit()
                return int(cursor.lastrowid)
            except mysql.connector.Error as exc:
                connection.rollback()
                logger.exception("Could not replace the face vector.")
                raise DatabaseError("Could not update the face profile.") from exc
            finally:
                cursor.close()

    def create_practice_record(
        self,
        user_id: int,
        target_char: str,
        recognized_char: str,
        ai_feedback: str,
        is_correct: bool,
        drawing_blob: bytes,
    ) -> int:
        """Save a submission and its preview image under the authenticated user."""
        # Reject empty drawings before inserting the target, feedback, and image together.
        self._validate_user_id(user_id)
        if not target_char.strip() or not drawing_blob:
            raise ValueError("A target character and non-empty drawing are required.")
        # Store the image on its practice row so history previews follow row ownership.
        with self._connection() as connection:
            cursor = connection.cursor()
            cursor.execute(
                """
                INSERT INTO practice_records
                    (user_id, target_char, recognized_char, ai_feedback, is_correct, drawing_blob)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (user_id, target_char.strip(), recognized_char, ai_feedback, is_correct, drawing_blob),
            )
            connection.commit()
            record_id = int(cursor.lastrowid)
            cursor.close()
            return record_id

    def get_practice_records(
        self,
        user_id: int,
        *,
        date_from: str | None = None,
        date_to: str | None = None,
        target_search: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Fetch the caller's history with optional date and target filters."""
        # Validate pagination before building a query that is always scoped to one user.
        self._validate_user_id(user_id)
        if limit is not None and not 1 <= limit <= 500:
            raise ValueError("Practice record limit must be between 1 and 500.")
        if offset < 0:
            raise ValueError("Practice record offset cannot be negative.")
        if limit is None and offset:
            raise ValueError("Practice record offset requires a limit.")
        # Add optional filters and their bound values in matching order.
        clauses = ["user_id = %s"]
        params: list[Any] = [user_id]
        if date_from:
            clauses.append("timestamp >= %s")
            params.append(f"{date_from} 00:00:00")
        if date_to:
            clauses.append("timestamp < DATE_ADD(%s, INTERVAL 1 DAY)")
            params.append(f"{date_to} 00:00:00")
        if target_search:
            clauses.append("target_char LIKE %s")
            params.append(f"%{target_search.strip()}%")
        # Keep SQL structure fixed while binding all filter values as parameters.
        query = (
            "SELECT id, target_char, recognized_char, ai_feedback, is_correct, timestamp "
            "FROM practice_records WHERE " + " AND ".join(clauses) + " ORDER BY timestamp DESC"
        )
        # Apply bounded pagination only when a page size was explicitly requested.
        if limit is not None:
            query += " LIMIT %s OFFSET %s"
            params.extend((limit, offset))
        with self._connection() as connection:
            cursor = connection.cursor(dictionary=True)
            cursor.execute(query, tuple(params))
            rows = cursor.fetchall()
            cursor.close()
            return rows

    def get_practice_record(self, user_id: int, record_id: int) -> dict[str, Any]:
        """Fetch one history row and image, refusing cross-user access."""
        # First query requires both ids; a second ownership-only lookup distinguishes 403 from 404.
        self._validate_user_id(user_id)
        with self._connection() as connection:
            cursor = connection.cursor(dictionary=True)
            cursor.execute(
                "SELECT * FROM practice_records WHERE id = %s AND user_id = %s",
                (record_id, user_id),
            )
            row = cursor.fetchone()
            if row is None:
                cursor.execute("SELECT user_id FROM practice_records WHERE id = %s", (record_id,))
                owner = cursor.fetchone()
                cursor.close()
                if owner:
                    raise UnauthorizedDataAccess("This practice record belongs to another user.")
                raise RecordNotFound("Practice record was not found.")
            cursor.close()
            return row

    def delete_practice_record(self, user_id: int, record_id: int) -> None:
        """Delete one practice row only when it belongs to the caller."""
        # Delete with both owner and record ids, then distinguish missing from unauthorized rows.
        self._validate_user_id(user_id)
        with self._connection() as connection:
            cursor = connection.cursor()
            cursor.execute(
                "DELETE FROM practice_records WHERE id = %s AND user_id = %s",
                (record_id, user_id),
            )
            if cursor.rowcount == 0:
                cursor.execute("SELECT user_id FROM practice_records WHERE id = %s", (record_id,))
                owner = cursor.fetchone()
                cursor.close()
                if owner:
                    raise UnauthorizedDataAccess("This practice record belongs to another user.")
                raise RecordNotFound("Practice record was not found.")
            connection.commit()
            cursor.close()

    def get_dashboard_stats(self, user_id: int) -> dict[str, Any]:
        """Return aggregate counts and a 14-day per-user practice trend."""
        # Calculate totals and daily history using user-scoped aggregate queries.
        self._validate_user_id(user_id)
        with self._connection() as connection:
            cursor = connection.cursor(dictionary=True)
            # Aggregate the summary first; COALESCE keeps empty accounts at zero.
            cursor.execute(
                """
                SELECT COUNT(*) AS total,
                       COALESCE(SUM(is_correct), 0) AS correct,
                       COALESCE(SUM(NOT is_correct), 0) AS wrong
                FROM practice_records WHERE user_id = %s
                """,
                (user_id,),
            )
            summary = cursor.fetchone() or {"total": 0, "correct": 0, "wrong": 0}
            # Restrict the chart to the current day plus the preceding thirteen days.
            cursor.execute(
                """
                SELECT DATE(timestamp) AS practice_day, COUNT(*) AS attempts,
                       COALESCE(SUM(is_correct), 0) AS correct
                FROM practice_records
                WHERE user_id = %s AND timestamp >= DATE_SUB(CURDATE(), INTERVAL 13 DAY)
                GROUP BY DATE(timestamp) ORDER BY practice_day
                """,
                (user_id,),
            )
            trend = cursor.fetchall()
            cursor.close()
        return {"summary": summary, "trend": trend}

    def save_artwork(self, user_id: int, artwork_blob: bytes) -> int:
        """Save a non-empty artwork for the authenticated user."""
        # Require a non-empty canvas snapshot and associate it with the active account.
        self._validate_user_id(user_id)
        if not artwork_blob:
            raise ValueError("Artwork cannot be empty.")
        with self._connection() as connection:
            cursor = connection.cursor()
            cursor.execute(
                "INSERT INTO saved_artworks (user_id, artwork_blob) VALUES (%s, %s)",
                (user_id, artwork_blob),
            )
            connection.commit()
            artwork_id = int(cursor.lastrowid)
            cursor.close()
            return artwork_id

    def list_artworks(
        self,
        user_id: int,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List the caller's artwork gallery, optionally returning one page."""
        # Validate owner and pagination before selecting the account's own gallery.
        self._validate_user_id(user_id)
        if limit is not None and not 1 <= limit <= 500:
            raise ValueError("Artwork limit must be between 1 and 500.")
        if offset < 0:
            raise ValueError("Artwork offset cannot be negative.")
        if limit is None and offset:
            raise ValueError("Artwork offset requires a limit.")
        # Use a fixed owner-scoped base query and append bound pagination parameters if needed.
        query = (
            "SELECT id, artwork_blob, created_at FROM saved_artworks "
            "WHERE user_id = %s ORDER BY created_at DESC"
        )
        params: tuple[Any, ...] = (user_id,)
        if limit is not None:
            query += " LIMIT %s OFFSET %s"
            params += (limit, offset)
        with self._connection() as connection:
            cursor = connection.cursor(dictionary=True)
            cursor.execute(query, params)
            rows = cursor.fetchall()
            cursor.close()
            return rows

    def delete_artwork(self, user_id: int, artwork_id: int) -> None:
        """Delete a saved artwork only when it belongs to the caller."""
        # Enforce ownership in the DELETE itself, then report missing and foreign rows differently.
        self._validate_user_id(user_id)
        with self._connection() as connection:
            cursor = connection.cursor()
            cursor.execute(
                "DELETE FROM saved_artworks WHERE id = %s AND user_id = %s",
                (artwork_id, user_id),
            )
            if cursor.rowcount == 0:
                cursor.execute("SELECT user_id FROM saved_artworks WHERE id = %s", (artwork_id,))
                owner = cursor.fetchone()
                cursor.close()
                if owner:
                    raise UnauthorizedDataAccess("This artwork belongs to another user.")
                raise RecordNotFound("Artwork was not found.")
            connection.commit()
            cursor.close()

    @staticmethod
    def _validate_user_id(user_id: int) -> None:
        """Reject absent or malformed session identifiers before querying."""
        # bool is an int subclass, so reject it explicitly as an invalid account identifier.
        if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
            raise ValueError("A valid authenticated user id is required.")
