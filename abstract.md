# Abstract

This project presents the Air-Written Chinese Character Intelligent Learning
System, a privacy-aware desktop platform that supports Chinese character
practice through free-space finger movement. The application combines
real-time hand landmark tracking, gesture-based interaction, character
recognition, and account-specific learning analytics in a modular Python
architecture. A MediaPipe Hands configuration with model complexity zero and
OpenCV camera capture enables low-resource interaction, while recognition is
performed only after a learner submits a completed drawing. This design
reduces unnecessary computation and is intended for laptop hardware with
limited dedicated video memory.

The system provides a dual evaluation pipeline. In offline mode, PaddleOCR
runs on the CPU and reports a recognized character with a target-match
result. When network access and credentials are available, the application
can send the submitted drawing and target character to Alibaba DashScope's
Qwen2.5-VL service for feedback on likely character identity, radical form,
stroke shape, and structural balance. Learners can select automatic,
offline-only, or online-only operation. The application also provides
bcrypt-protected password accounts, face and password sign-in, required face
enrollment for new accounts, a free-art space, and a personal dashboard
containing practice summaries, daily trends, searchable history, drawing
previews, and saved artwork.

MySQL persists account, face-vector, practice, and artwork data with foreign
key relationships and user-scoped queries. Face registration stores only a
JSON representation of normalized facial landmark coordinates; camera frames
are not persisted. Practice images and saved artworks are also associated
with their owning account so that review and deletion operations remain
user-specific. The prototype demonstrates an integrated learning workflow
designed around resource constraints and data minimization. Its geometric
face descriptor is not a trained biometric recognition model and should not
be treated as a strong authentication factor; production deployment would
require dedicated security, biometric, usability, and educational
effectiveness validation.
