"""Submission-time OCR and cloud feedback pipeline.

Offline PaddleOCR is initialized lazily on the CPU. The Qwen vision-language
model is accessed only through DashScope's HTTPS API; no local VLM is loaded.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import dataclass
from io import BytesIO

import requests

from config import Settings, get_settings


logger = logging.getLogger(__name__)


class AIEngineError(RuntimeError):
    """Raised when neither the selected recognition path can complete."""


@dataclass(frozen=True)
class Evaluation:
    """Consistent result shape shared by offline and online evaluation."""

    recognized_char: str
    feedback: str
    is_correct: bool
    mode: str


class AIEngine:
    """Choose online or offline evaluation at the time a drawing is submitted."""

    def __init__(self, settings: Settings | None = None) -> None:
        # Reuse one OCR instance so model initialization happens only when needed.
        self.settings = settings or get_settings()
        self._ocr = None

    @staticmethod
    def is_internet_available(timeout_seconds: float = 3.0) -> bool:
        """Check connectivity with a lightweight HTTPS request."""
        try:
            # Stream only the response headers/body handle; no page content is retained.
            response = requests.get(
                "https://www.aliyun.com",
                timeout=timeout_seconds,
                allow_redirects=True,
                stream=True,
            )
            response.close()
            return response.status_code < 500
        except requests.RequestException:
            return False

    def evaluate(self, image_png: bytes, target_char: str, *, mode: str | None = None) -> Evaluation:
        """Recognize and evaluate one submitted canvas image."""
        # Reject unusable submissions before initializing OCR or making a network call.
        target = target_char.strip()
        if not image_png:
            raise ValueError("The drawing is empty. Draw a character before submitting.")
        if not target or len(target) > 16:
            raise ValueError("Enter a target character of 1–16 characters.")

        # Resolve the per-call override first, then the saved application preference.
        selected_mode = (mode or self.settings.ai_mode).strip().lower()
        if selected_mode not in {"auto", "offline", "online"}:
            raise ValueError("AI mode must be auto, offline, or online.")

        # Forced modes bypass automatic network selection and fallback behavior.
        if selected_mode == "offline":
            return self._evaluate_offline(image_png, target)
        if selected_mode == "online":
            if not self.settings.dashscope_api_key:
                raise AIEngineError("DASHSCOPE_API_KEY is missing; configure it or select offline mode.")
            return self._evaluate_online(image_png, target)

        # In automatic mode, use local OCR when offline or when no cloud key is configured.
        if not self.is_internet_available():
            return self._evaluate_offline(image_png, target)
        if not self.settings.dashscope_api_key:
            logger.info("Internet is available but DashScope key is absent; using offline OCR.")
            return self._evaluate_offline(image_png, target)
        # An online service error should not prevent learning when local OCR is available.
        try:
            return self._evaluate_online(image_png, target)
        except AIEngineError:
            logger.warning("Online evaluation failed; falling back to offline OCR.", exc_info=True)
            return self._evaluate_offline(image_png, target)

    def _evaluate_offline(self, image_png: bytes, target: str) -> Evaluation:
        """Run CPU PaddleOCR once on the user's submitted image."""
        # Load the optional, heavier OCR dependencies only when offline evaluation is requested.
        try:
            from PIL import Image
            import numpy as np
            from paddleocr import PaddleOCR
        except ImportError as exc:
            logger.exception("Offline OCR dependencies are unavailable.")
            raise AIEngineError("Offline OCR dependencies are missing. Install requirements.txt.") from exc

        # Build PaddleOCR once with GPU explicitly disabled for low-memory hardware.
        if self._ocr is None:
            # Decode the submitted PNG to RGB and run OCR on this single image.
            try:
                self._ocr = PaddleOCR(
                    use_gpu=False,
                    use_angle_cls=False,
                    lang="ch",
                    show_log=False,
                )
            except Exception as exc:
                logger.exception("Could not initialize PaddleOCR in CPU mode.")
                raise AIEngineError("Could not initialize offline PaddleOCR.") from exc
        try:
            image = np.asarray(Image.open(BytesIO(image_png)).convert("RGB"))
            results = self._ocr.ocr(image, cls=False)
        except Exception as exc:
            logger.exception("PaddleOCR failed to evaluate submitted drawing.")
            raise AIEngineError("Offline character recognition failed.") from exc

        # Select the best OCR text and compare it with the requested target.
        recognized = self._first_recognized_text(results)
        is_correct = bool(recognized and target in recognized)
        if recognized:
            feedback = (
                f"Offline check: the drawing was recognized as “{recognized}”. "
                + ("It matches the target." if is_correct else f"Compare it with the target “{target}”.")
            )
        else:
            feedback = "Offline OCR could not confidently recognize a character. Try a larger, clearer drawing."
        return Evaluation(recognized, feedback, is_correct, "Offline PaddleOCR")

    @staticmethod
    def _first_recognized_text(results) -> str:
        """Extract the highest-confidence text from common PaddleOCR v2 results."""
        candidates: list[tuple[float, str]] = []

        def visit(item) -> None:
            # Recursively walk version-dependent nested OCR output for text/confidence pairs.
            if isinstance(item, (list, tuple)):
                if (
                    len(item) == 2
                    and isinstance(item[0], str)
                    and isinstance(item[1], (int, float))
                ):
                    text = re.sub(r"\s+", "", item[0])
                    if text:
                        candidates.append((float(item[1]), text))
                    return
                for child in item:
                    visit(child)

        # Return the candidate with the greatest confidence, or an empty string.
        visit(results)
        return max(candidates, default=(0.0, ""))[1]

    def _evaluate_online(self, image_png: bytes, target: str) -> Evaluation:
        """Call DashScope's OpenAI-compatible endpoint for detailed feedback."""
        if not self.settings.dashscope_api_key:
            raise AIEngineError("DASHSCOPE_API_KEY is missing.")
        # Embed only the submitted drawing in the request and instruct the model to return JSON.
        data_url = "data:image/png;base64," + base64.b64encode(image_png).decode("ascii")
        prompt = (
            "You are a patient Chinese handwriting tutor for English-speaking learners. "
            f"The intended target character is {target!r}. Inspect the air-drawn image. "
            "Identify the most likely character, compare it with the target, and explain "
            "any likely radical, stroke-shape, proportion, or structure mistakes. Give "
            "one or two short, clear English practice suggestions. Do not claim certainty "
            "when the image is ambiguous. Respond only as JSON with keys "
            '"recognized_char" (string), "feedback" (string), and "is_correct" (boolean).'
        )
        # Use the configured compatible endpoint and selected cloud model.
        endpoint = self.settings.dashscope_base_url + "/chat/completions"
        payload = {
            "model": self.settings.dashscope_model,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        }
        # Convert transport, timeout, and response-shape failures into one explicit engine error.
        try:
            response = requests.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {self.settings.dashscope_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.settings.request_timeout_seconds,
            )
            response.raise_for_status()
            response_data = response.json()
            content = response_data["choices"][0]["message"]["content"]
        except requests.Timeout as exc:
            logger.warning("DashScope evaluation timed out.")
            raise AIEngineError("DashScope request timed out.") from exc
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
            logger.exception("DashScope evaluation failed.")
            raise AIEngineError("DashScope could not evaluate this drawing.") from exc

        # Some compatible APIs return content as typed text parts rather than one string.
        if isinstance(content, list):
            content = "\n".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        text = str(content).strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        # Strip optional Markdown fences before validating the model's JSON response.
        try:
            result = json.loads(text)
            recognized = str(result["recognized_char"]).strip()
            feedback = str(result["feedback"]).strip()
            if not feedback:
                raise ValueError("empty feedback")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            logger.warning("DashScope response did not match the requested JSON schema.")
            raise AIEngineError("DashScope returned an unreadable evaluation.") from exc

        # Derive correctness from the target instead of trusting a model-provided boolean.
        return Evaluation(
            recognized_char=recognized,
            feedback=feedback,
            is_correct=bool(recognized and target in recognized),
            mode="Online Qwen2.5-VL",
        )
