# Air-Written Chinese Character Intelligent Learning System

## Formal Project Description and Interview Guide

**Developer:** Rayhan  
**Academic profile:** Fourth-year undergraduate student in Computer Science and Technology, Changzhou University  
**Project category:** Privacy-aware desktop application, computer vision, Chinese character learning  
**Document purpose:** Detailed implementation report, presentation preparation, GitHub project reference, and technical interview guide

This report describes the current implementation in the project workspace. It distinguishes implemented capabilities from future research recommendations. Every Python code example has explanatory comments and an accompanying interview commentary section.

<!-- PAGEBREAK -->

# Table of Contents

1. Executive Abstract
2. Developer Profile and Project Context
3. Background and Motivation
4. Problem Statement
5. Aim and Objectives
6. Scope and Intended Users
7. Technology Tree
8. System Architecture
9. User Journey and Page Routing
10. User Interface and Responsive Design
11. Camera Capture and Runtime Lifecycle
12. MediaPipe Hand Tracking and Pen Grip
13. Air-Stroke Segmentation State Machine
14. Canvas Rendering and Image Data
15. AI Evaluation Pipeline
16. Offline Recognition with PaddleOCR
17. Online Feedback with Qwen2.5-VL and DashScope
18. Account Registration and Password Protection
19. Face-Landmark Enrollment and Demo Sign-In
20. MySQL Data Model
21. Ownership Checks and Privacy
22. Personal Dashboard and Learning Analytics
23. Configuration and Logging
24. Performance Design for a Low-VRAM Laptop
25. Error Handling and Reliability
26. Testing and Verification
27. Installation and First Run
28. Demonstration Walkthrough
29. Limitations and Responsible Use
30. Future Development Plan
31. Academic Evaluation Method
32. Technical Interview Questions and Talking Points
33. Conclusion
34. Module-by-Module Improvement Register
    34.1 Character Input and Recognition
    34.2 Dashboard Loading and Reliability
    34.3 Camera Lifecycle and Hand Tracking
    34.4 User Interface and Navigation
    34.5 MySQL, Ownership, and Privacy
    34.6 Online and Offline Evaluation
    34.7 Testing and Measurement
    34.8 GitHub Packaging and Maintenance
Appendix A. Important Source Files
Appendix B. Project Glossary
Appendix C. Technical References

The report uses A4 paper dimensions and justified paragraph alignment in its Word edition. Code blocks remain left-aligned for readability. Page numbers are included in the footer.

<!-- PAGEBREAK -->

# 1. Executive Abstract

The Air-Written Chinese Character Intelligent Learning System is a desktop learning prototype that allows a learner to practise Chinese characters by moving an index finger in front of a webcam. Its central objective is to connect an accessible, physical interaction with character recognition, short learning feedback, and a private record of practice. The application is written in Python and uses Flet for its desktop user interface, OpenCV for webcam access, MediaPipe Solutions for hand and face landmarks, and MySQL for persistent records.

The application separates drawing from recognition. The camera loop tracks landmarks and updates the virtual canvas, while optical character recognition or cloud multimodal inference is invoked only when the learner presses a submission button. Touching the thumb, middle, and index fingertips activates the pen; the index fingertip traces the stroke. Moving the index fingertip away from the thumb-middle grip lifts the pen while preserving existing strokes. On-screen buttons explicitly submit or save drawings and clear the canvas. Hand signs do not submit or clear.

Submitted drawings use one of two evaluation paths. PaddleOCR runs locally in CPU mode for offline recognition and a simple target comparison. In online mode, the application sends the submitted drawing and target character to Alibaba DashScope, which exposes Qwen2.5-VL through an HTTPS API. The application does not download or run a visual language model locally. Recognition remains a known limitation: the current offline result is not trained specifically for air-writing, and the project has no representative accuracy benchmark.

Accounts, face landmark vectors, practice records, and saved artwork are stored in MySQL with ownership-linked queries. The dashboard presents attempt totals, accuracy, recent daily activity, searchable history, drawing previews, and saved artwork. History and artwork are paged to bound each render. Dashboard reliability is also a known limitation: a desktop-session close has been reported, but the automated tests do not reproduce it and the shutdown-time executor message is not sufficient to establish its root cause. Face sign-in is a demonstration feature based on normalized MediaPipe landmarks, not a trained biometric model or liveness system. The application is therefore a learning prototype and not a production authentication service.

<!-- PAGEBREAK -->

# 2. Developer Profile and Project Context

The project is developed by Rayhan, a fourth-year undergraduate student studying Computer Science and Technology at Changzhou University. The implementation is intended to demonstrate the application of programming, database design, computer vision, human-computer interaction, software testing, and responsible data handling in one integrated system.

The project context is educational: learners need a way to practise Chinese character shapes and receive feedback without writing on paper for every attempt. Air-writing provides an interactive input method, while a persistent dashboard gives the learner a way to review attempts over time. The system combines several technologies, but the academic value is not simply the number of libraries used. Its value lies in the way the components are composed around a coherent workflow and constrained hardware.

The report can support a project presentation, undergraduate capstone discussion, or graduate-admission interview. It is not a claim that the prototype has already passed a controlled educational study. Any statement about improved learning outcomes must be supported by a planned or completed evaluation with participants, a defined protocol, and measured results.

**How to introduce the project:** “I am Rayhan, a fourth-year Computer Science and Technology student at Changzhou University. I built AirWrite as a privacy-aware desktop prototype for Chinese character practice. It combines finger-based air-writing, low-resource computer vision, offline and cloud evaluation choices, and a per-user learning dashboard.”

The author should adapt this statement to the actual presentation context and should not claim uncompleted experiments, deployment, or biometric security guarantees.

<!-- PAGEBREAK -->

# 3. Background and Motivation

Chinese characters are learned through repeated observation and practice. A learner may need to attend to stroke shape, component or radical form, relative proportions, and the arrangement of parts. A conventional workbook supports writing but does not automatically produce a structured digital record of attempts. A digital learning tool can make practice easier to repeat and can help the learner compare a target with a recognized result.

Air-writing is an alternative input method in which a user moves a finger through free space while a camera estimates the fingertip location. It avoids requiring a touchscreen or stylus, making the interaction suitable for a standard laptop with a webcam. The approach also creates engineering challenges: the system must distinguish drawing movement from pen movement, infer when one stroke ends, preserve ink between strokes, and tolerate camera noise.

The project is motivated by three practical constraints. First, the target laptop has only 128 MB of dedicated VRAM, so heavy local vision-language models are unsuitable. Second, the application should continue to provide basic recognition when an internet connection or cloud API is unavailable. Third, personal learning records should be separated by user, and raw face camera images should not be retained.

The prototype responds with a compact hand-tracking configuration, CPU PaddleOCR, an optional hosted multimodal service, MySQL owner-scoped access, and an in-memory camera workflow. These choices do not eliminate every risk or limitation. They define an achievable scope for a desktop demonstration and provide clear areas for future validation.

<!-- PAGEBREAK -->

# 4. Problem Statement

The engineering problem is to support a complete learning cycle from free-space movement to stored, reviewable feedback without consuming excessive local graphics memory. A webcam provides frames, but a sequence of frames is not yet a useful character. The application must locate the index fingertip, convert its movement to canvas coordinates, retain separate strokes, and submit only after the learner presses a button.

Recognition presents a second problem. Offline character recognition is valuable when connectivity is missing, but it does not provide the detailed structural advice expected from a tutor. Cloud multimodal feedback can explain likely shape or structure issues, but it needs internet access and an API key and involves transmitting the submitted drawing. The application must make this trade-off explicit and provide manual mode selection.

Persistence presents a third problem. Practice history and artwork are personal learning data. Each record must be related to an account, and the application must not construct dashboard queries from a user-controlled account identifier. Face data requires special care: only numeric landmark vectors are persisted, while raw camera frames remain transient. Even then, normalized facial landmarks are not a production biometric credential.

The project therefore asks: how can a modular desktop prototype combine air-writing, resource-aware recognition, understandable feedback, and user-scoped progress storage while keeping the interaction clear and the system’s privacy and identity limitations visible?

<!-- PAGEBREAK -->

# 5. Aim and Objectives

The overall aim is to design and implement a desktop application that demonstrates an end-to-end Chinese character practice workflow using air-written input. The system should be usable on a conventional laptop, make model inference only when a drawing is submitted, and persist personal progress in a relational database.

The objectives are:

- Provide separate screens for face and password sign-in, face enrollment, character learning, free-art drawing, progress review, and settings.
- Capture webcam images at moderate resolution and track one hand with MediaPipe Hands using `model_complexity=0`.
- Render fingertip movement as persistent virtual ink and separate writing strokes from explicit button-based submission.
- Offer local CPU PaddleOCR and optional DashScope-hosted Qwen2.5-VL evaluation, with automatic fallback in automatic mode.
- Store passwords as bcrypt hashes and store face landmark coordinates as JSON rather than saving face photographs.
- Link users, practice records, face vectors, and saved artwork through MySQL foreign keys.
- Scope history, preview, deletion, and gallery operations to the authenticated user.
- Test core validation, ownership query construction, face matching decisions, pinch-based stroke separation, stable face sampling, and camera availability paths.

These objectives are implementation goals rather than claims of proven educational effectiveness. A future study should measure recognition accuracy, stroke usability, task completion, learner satisfaction, and learning retention using a defined participant protocol.

<!-- PAGEBREAK -->

# 6. Scope and Intended Users

The intended user is a learner who wants to practise Chinese character forms using a laptop webcam. The application is designed as a desktop demonstration rather than a multi-tenant web service. Its user interface is created with Flet, and its persistent data is stored in a configured MySQL database.

The implemented scope includes account creation, bcrypt password hashing, required face-vector enrollment for new accounts, face or password sign-in, a character-learning workspace, a free-art workspace, three-fingertip pen activation, manual canvas controls, offline and online evaluation modes, and a private learning dashboard. The dashboard displays aggregate practice counts, accuracy, a 14-day activity trend, filtered history, saved-drawing previews, and artwork.

The project does not claim a production-grade face-recognition system, liveness detection, handwriting curriculum, complete Chinese linguistic analysis, cross-device synchronization, or validated educational outcomes. The online model may provide helpful but imperfect advice. Offline PaddleOCR provides recognition and a simple match check; it does not explain detailed stroke order.

The app also depends on local setup. MySQL must be reachable and configured through environment settings, a webcam must be available, and cloud evaluation requires a DashScope key. PaddleOCR model files may be downloaded the first time the offline engine initializes. These prerequisites are part of the deployment scope and should be stated clearly during a demonstration.

<!-- PAGEBREAK -->

# 7. Technology Tree

The system is organized by responsibility rather than by a single monolithic technology. The tree below summarizes the principal technologies and their roles.

```text
AirWrite desktop learning application
|
+-- User interface
|   +-- Python
|   +-- Flet desktop controls and routing
|
+-- Computer vision and interaction
|   +-- OpenCV: webcam capture, color conversion, image encoding
|   +-- MediaPipe Solutions: Hands and Face Mesh landmarks
|   +-- Pillow: virtual canvas drawing and PNG export
|
+-- Character evaluation
|   +-- Offline: PaddleOCR with PaddlePaddle CPU execution
|   +-- Online: DashScope HTTPS API with Qwen2.5-VL
|   +-- Requests: connectivity probe and API communication
|
+-- Identity and persistence
|   +-- bcrypt: password hashing
|   +-- MySQL Connector/Python: SQL connections
|   +-- MySQL/InnoDB: relational tables, foreign keys, binary images
|   +-- python-dotenv: local configuration loading
|
+-- Quality and delivery
    +-- unittest and unittest.mock: focused tests
    +-- Pylance: static analysis and diagnostics
    +-- python-docx: generated A4 report
```

**Interview commentary:** “I separated the system into presentation, vision, evaluation, persistence, and validation concerns. Each library has a narrow responsibility. For example, OpenCV captures frames, MediaPipe estimates landmarks, Pillow renders the canvas, and the AI engine only receives the final submitted drawing.”

This tree describes the current project dependencies. It does not imply that every dependency runs in the same process at the same time: PaddleOCR is initialized lazily, while the cloud model is accessed remotely through an API.

<!-- PAGEBREAK -->

# 8. System Architecture

The application follows a modular, layered design. `main.py` coordinates Flet pages, user-visible state, and asynchronous work. `camera_vision.py` owns webcam access, landmark processing, pen-grip detection, stroke state, and canvas rendering. `ai_engine.py` evaluates a submitted PNG through either offline OCR or a hosted multimodal API. `auth.py` validates account credentials and face vectors. `db.py` encapsulates MySQL schema creation and user-owned CRUD operations. `config.py` loads settings and initializes logging.

The primary runtime sequence is: a learner opens a camera page; the UI starts the camera loop; the camera module returns a `VisionFrame`; the UI updates the preview and canvas; and the learner explicitly submits using an on-screen button. Only that button action invokes the AI engine. On success, the recognized text, feedback, correctness, timestamp, and drawing bytes are written to the current user’s practice record. The dashboard later queries those rows using that same authenticated user ID.

This separation limits responsibility overlap. The camera module has no DashScope call. The AI engine does not decide which MySQL user owns an attempt. The database repository does not build UI controls. The auth service does not store raw camera images. These boundaries improve explainability and make it possible to test important logic without opening the real camera or contacting an external API.

The app remains a single-process desktop prototype. The in-memory login state is not a distributed session, and database ownership predicates are application-level authorization rather than MySQL row-level security policies.

<!-- PAGEBREAK -->

# 9. User Journey and Page Routing

The login screen offers three clear choices: face sign-in, password sign-in, and account creation. A new user selects account creation, supplies a username and password, and then enrolls a face landmark vector before setup completes. Existing users can sign in either by face matching or by entering their username and password. Face enrollment remains available from the face setup page after password sign-in.

After sign-in, the navigation bar exposes the character workspace, free-art studio, dashboard, face setup, settings, and sign-out. The learning workspace includes a target character. The free-art page saves artwork without character evaluation. The dashboard supports date and target-character filters, entry previews, deletion, aggregate statistics, and an artwork gallery. Settings allow automatic, offline-only, or online-only evaluation.

Routing is implemented inside `main.py`. The route handler checks whether a user is present and whether face enrollment is still required. A newly created account is restricted to the face page until enrollment completes. After that, both password and face sign-in can open the workspace. This route guard is important because hiding a navigation button is not a security control: the application must reject an attempt to navigate directly to an unauthorized route.

**Interview commentary:** “The UI offers both face and password sign-in. The route handler also enforces the setup boundary by redirecting a newly created account to face enrollment until that step succeeds.”

The face sign-in is still a prototype convenience feature. A production design should use a validated identity provider and a secure authentication protocol.

<!-- PAGEBREAK -->

# 10. User Interface and Responsive Design

Flet provides a Python API for constructing desktop UI controls. The app builds reusable panels, page headings, notification messages, and primary buttons. The authenticated page shell stretches its navigation across the available window width, and wrapped navigation and control rows adapt to narrower desktop windows. The main writing canvas expands into the available workspace, while a compact face-and-hand camera preview sits over its bottom-right corner instead of consuming a separate half-screen panel.

The interface communicates the air-writing vocabulary directly: touch thumb, middle, and index fingertips together to activate the pen; trace with the index fingertip; and move the index away from the grip to lift the pen. On-screen buttons submit, save, or clear; hand signs have no control action. The camera preview marks the thumb in orange, index in blue, and middle in magenta, while a small blue cursor follows the index fingertip on the writing canvas. The canvas cursor is drawn only in the display preview and is not included in the saved drawing. Mode switching is done with the visible navigation rather than a hand gesture. The application also displays camera status and the current pen state.

The login page exposes face sign-in, password sign-in, and account creation as visible choices. Error notifications communicate incorrect input or unavailable services. The face registration page explains what is stored and warns that normalized landmarks are not a secure biometric factor. The settings page describes which content is sent to DashScope and that local OCR is CPU-only.

Responsive design is not equivalent to guaranteeing perfect appearance on every screen. The project should be checked manually at several desktop window sizes, with long error text, with Chinese glyphs, and when the camera is unavailable. Keyboard navigation, high-contrast accessibility, localization, and screen-reader testing are valuable future improvements.

<!-- PAGEBREAK -->

# 11. Camera Capture and Runtime Lifecycle

`CameraVision` opens the webcam selected by `CAMERA_INDEX`, requests a modest 640-by-480 capture size, and reduces buffered frames where supported. It constructs MediaPipe Hands and Face Mesh trackers only after confirming that the required dependencies are present and that the camera opened successfully. Camera status is represented by an enum so the UI can distinguish connected, not detected, permission denied, and unavailable dependency states.

Each call to `process_frame()` reads one image, mirrors it for a familiar selfie-style interaction, converts BGR to RGB for MediaPipe, and tracks the hand. Face Mesh runs on face enrollment and sign-in pages, but is skipped on writing pages so CPU time is focused on fingertip tracking. The camera loop targets a 20-frame-per-second cadence instead of sleeping between frames for 0.12 seconds, which previously capped tracking near eight frames per second. It returns a `VisionFrame` value containing status, preview data, canvas PNG, pen state and position, optional face vector, and drawing availability. The Flet workspace places the live hand preview in a small bottom-right inset so the drawing canvas remains the main surface. The inset can be enlarged to check camera framing and compacted again to restore writing space.

Camera resources must be released. The `close()` method releases the capture object and closes tracker instances. The UI closes camera resources when the user signs out, disconnects, or completes a face-enrollment flow. This prevents a second route from competing for the webcam and reduces the chance of leaving background resources active.

The camera module never persists raw frames. It performs vision processing in memory, and only the air-canvas PNG may later be stored as a practice drawing or artwork. A camera frame used for sign-in is also temporary; the code stores only a landmark vector after the user deliberately enrolls it.

<!-- PAGEBREAK -->

# 12. MediaPipe Hand Tracking and Pen Grip

MediaPipe Hands provides normalized landmark coordinates for one hand. The application configures `max_num_hands=1` and `model_complexity=0`, which is the lowest Hands model-complexity setting supported by the selected Solutions API. This is appropriate for a constrained laptop and a single-user drawing experience. Face Mesh uses one face and disables refined landmarks.

Hand classification examines finger extension and relative fingertip distances to distinguish a writing grip from a relaxed or closed hand. Open-palm and peace poses are not interpreted as commands. Grip distance is measured in 3D and divided by 3D palm width, which makes the normalized measure less sensitive to hand rotation than an image-plane-only distance. Separate engage/release thresholds reduce flicker near the pen boundary.

Canvas clearing and drawing submission are explicit button actions. This avoids accidental clearing or submissions when an ordinary hand pose is detected.

```python
# Use the lowest hand-model complexity for the constrained laptop.
self._hands = hand_module.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.55,
    min_tracking_confidence=0.55,
)
```

**Interview commentary:** “This code configures a streaming, single-hand tracker. `static_image_mode=False` enables tracking across video frames, and `model_complexity=0` reduces the model workload. The thresholds balance detection stability and responsiveness; they are configurable constants rather than evidence of a universal optimum.”

The hand-pose classifier is geometric and should be tested under different camera positions, skin tones, hand sizes, and lighting. Hand signs are not connected to canvas actions.

<!-- PAGEBREAK -->

# 13. Grip-Controlled Stroke Segmentation

Writing a multi-stroke character requires deciding when one stroke has stopped and when a new one begins. The interaction requires thumb, middle, and index fingertips to remain clustered; the index fingertip remains the writing point. The tracker measures the maximum 3D distance from each fingertip to the three-tip centroid relative to palm width. This accommodates a small triangular tip arrangement better than requiring all pairwise distances to fit inside one narrow threshold. If any tip moves outside the release threshold, the tracker lifts the pen, resetting the current line endpoint while keeping all rendered pixels.

Separate engage and release thresholds create hysteresis: a grip begins at a smaller normalized distance than the distance at which an active grip ends. This reduces rapid pen-state flicker when the fingertips hover near the boundary. The fingertip path uses speed-adaptive exponential smoothing: slow movement receives more filtering, while faster movement raises the filter response to limit lag. Submission and clearing are explicit button actions.

This is a simple geometric state machine, not a learned handwriting segmentation model. Its thresholds are covered by unit tests using synthetic coordinates; however, a real user study is still needed to establish whether the interaction feels natural and works consistently for different hand sizes and camera positions.

```python
# Release the pen and break the line without erasing any existing canvas ink.
def _reset_tip_tracking(self):
    self._last_point = None
    self._last_tip_position = None
    self._pinch_active = False
```

**Interview commentary:** “The maximum three-dimensional distance from each of the thumb, middle, and index fingertips to their shared center, relative to palm width, controls pen state. The index tip remains the writing point. If any fingertip leaves the contact cluster, the line endpoint is reset but pixels stay on the canvas, so the next three-finger contact begins a separate stroke.”

Only the on-screen submission and save buttons trigger those actions; hand poses do not.

<!-- PAGEBREAK -->

# 14. Canvas Rendering and Image Data

The virtual canvas is rendered at twice its export resolution using Pillow, then downsampled with a high-quality Lanczos filter. Fingertip coordinates from MediaPipe are normalized, so the module scales them to the render size and clamps them within image boundaries. Consecutive points are joined with a single rounded blue stroke; downsampling smooths its edges. The drawing state records whether any ink has been added.

Stroke separation is implemented by clearing only the previous-point connection, not the canvas pixels. When the learner moves the index fingertip away from thumb and middle, the pen lifts; returning all three fingertips to the contact cluster begins a new line. A small blue temporary cursor is composed over the displayed canvas image to show the index fingertip position. It is not painted onto the stored canvas, so the saved artwork and AI submission contain only intentional strokes. The learner can clear the entire image using the Clear canvas button.

When a drawing is submitted, the canvas is serialized to PNG bytes. Those bytes are the input to PaddleOCR or the cloud API, and they may be stored in a MySQL binary field with the practice record. Free-art drawings are similarly saved in `saved_artworks`. The camera preview is a separate JPEG/base64 value and is not the drawing that is persisted.

Separating the preview frame from the canvas image is a privacy and correctness boundary. It prevents the system from accidentally treating a camera photograph as the learner’s drawing. The drawing image is cleared only after a successful evaluation or save; if submission fails, the drawing remains available for another attempt.

**Interview commentary:** “I use Pillow for a predictable in-memory canvas and PNG output. The live camera image and the drawn canvas are kept as separate values, so the stored artwork contains the air strokes rather than a webcam photograph.”

Canvas dimensions and stroke width are implementation settings that can be calibrated for the display and drawing experience.

<!-- PAGEBREAK -->

# 15. AI Evaluation Pipeline

The AI engine receives the completed PNG and target character only after the learner submits. It validates that the drawing and target are non-empty, then selects `auto`, `offline`, or `online`. In `offline` mode, it directly uses PaddleOCR. In `online` mode, it requires the DashScope key and reports an error if that service cannot be used. In `auto` mode, it checks network reachability, checks for a configured key, attempts online evaluation where appropriate, and falls back to local OCR if the cloud operation fails.

Both paths return the same `Evaluation` data structure: recognized text, feedback, correctness, and evaluation mode. This shared result shape simplifies UI handling and database persistence. The final correctness value is derived by comparing the recognized text with the requested target rather than trusting a model-provided boolean.

Inference is deliberately outside the webcam frame loop. The camera thread or asynchronous UI task updates previews and pen state, while submitted image evaluation runs through a worker thread to avoid blocking UI updates. This design limits expensive inference to deliberate button submissions and keeps OCR or network latency from being incurred on every frame.

The dual path offers availability and richer feedback as separate goals. Offline OCR is a fallback, not an equivalent substitute for detailed structural tutoring. The app records the evaluation mode with feedback so that a learner can understand which pipeline produced the result.

<!-- PAGEBREAK -->

# 16. Offline Recognition with PaddleOCR

PaddleOCR provides local optical character recognition for the offline path. The engine is initialized lazily on the first offline submission rather than at application startup. Lazy loading improves startup responsiveness when users only use other parts of the app. It also delays model memory use until recognition is actually needed.

The constructor uses `use_gpu=False`, `use_angle_cls=False`, and Chinese language configuration. The input PNG bytes are decoded through Pillow and converted to an RGB NumPy array before OCR. The result parser recursively searches common PaddleOCR result structures and chooses the text associated with the highest confidence score. If the recognizer returns no useful text, the UI receives explicit feedback that the character could not be recognized confidently.

Offline mode provides a basic comparison: the target character is checked against the recognized string. It does not assess stroke order or give detailed radical advice. Air-written input is especially challenging because strokes can be thin, disconnected, incomplete, unevenly scaled, or positioned differently from the printed-character images on which general OCR systems are commonly trained. The current pipeline does not establish a validated air-writing preprocessing or confidence-calibration method. This limitation should be stated during demonstrations. PaddleOCR model initialization and package compatibility are also deployment concerns; the first model use may download resources depending on the local environment.

The largest recognition improvement area is evaluation with a labeled air-writing dataset. The dataset should include multiple writers, repeated attempts, character complexity classes, lighting conditions, and different camera positions. Results should be reported separately for offline OCR and online multimodal feedback using character-level accuracy, top-k accuracy where available, confusion matrices, and confidence intervals. The dataset must be collected with consent and should avoid retaining identifiable camera frames.

```python
# Initialize the Chinese OCR engine only on the first offline evaluation.
if self._ocr is None:
    self._ocr = PaddleOCR(
        use_gpu=False,       # Keep PaddlePaddle on the CPU.
        use_angle_cls=False, # Avoid an unnecessary angle-classification model.
        lang="ch",
        show_log=False,
    )
```

**Interview commentary:** “This is the offline, low-memory path. The OCR engine is cached after its first initialization, and GPU execution is explicitly disabled. It returns recognition and match information, not a full handwriting assessment.”

The project’s dependency pins are intended to keep MediaPipe and PaddlePaddle compatible in the tested Python environment.

<!-- PAGEBREAK -->

# 17. Online Feedback with Qwen2.5-VL and DashScope

Online evaluation sends a base64-encoded PNG and a textual prompt to an OpenAI-compatible DashScope chat-completions endpoint. The prompt identifies the intended target and asks for a likely recognized character, comments on radical form, stroke shape, proportion, or structure, and one or two short English practice suggestions. It asks the model to express uncertainty where the image is ambiguous.

The service is accessed remotely; the project does not load Qwen2.5-VL weights on the laptop. This avoids local VLM VRAM and memory requirements. The API key is loaded from environment settings and is not placed in the source code. Requests use a configured timeout. HTTP errors, timeouts, malformed JSON, and invalid response structures become explicit `AIEngineError` messages.

The model response is normalized to the same `Evaluation` object as offline OCR. Correctness is recalculated by the application against the target to prevent an inconsistent model boolean from directly controlling stored accuracy. The service’s natural-language feedback may still be inaccurate or overly confident, so the learner should treat it as an aid rather than authoritative instruction.

Because the drawing is sent to a third party in online mode, users must understand that choice. Offline-only mode avoids cloud image transmission. The settings screen and `.env.example` describe the key and modes; actual production use should also consider provider retention, regional requirements, consent, and network security.

<!-- PAGEBREAK -->

# 18. Account Registration and Password Protection

The auth service validates usernames and stores passwords using bcrypt hashes. Password length is checked before hashing, including bcrypt’s maximum input length in UTF-8 bytes. The plaintext password is not stored in the `users` table. A returning user may authenticate with the stored bcrypt hash and enter the workspace, or choose face sign-in from the login screen.

Username validation permits letters, numbers, periods, underscores, and hyphens, with a length between 3 and 80 characters. Database uniqueness prevents duplicate usernames. Errors are surfaced to the user rather than being silently converted into successful account creation.

Password sign-in and face sign-in are both available. The face descriptor is not secure enough for production use, so password sign-in remains an alternative for returning users. This prototype should not be represented as stronger than it is. A real service should use a trusted identity system, secure session storage, rate limits, recovery flows, and a threat model.

```python
# Reject weak or unsupported password inputs before creating a bcrypt hash.
if not isinstance(password, str) or len(password) < 8:
    raise ValueError("Password must contain at least 8 characters.")
if len(password.encode("utf-8")) > 72:
    raise ValueError("Password must be no more than 72 UTF-8 bytes.")
password_hash = bcrypt.hashpw(
    password.encode("utf-8"),
    bcrypt.gensalt(rounds=12),
).decode("ascii")
```

**Interview commentary:** “The password is converted to bytes and hashed with a per-password salt. The input length is checked in bytes because bcrypt has a byte limit. Only the resulting encoded hash is persisted.”

The example omits surrounding function and import boilerplate to focus on the security-relevant logic.

<!-- PAGEBREAK -->

# 19. Face-Landmark Enrollment and Demo Sign-In

Face Mesh returns a set of facial landmarks. The project constructs a normalized geometric descriptor by centering the x and y coordinates and scaling them by the larger face bounding-box dimension. During enrollment, the camera loop gathers seven same-sized landmark vectors and computes their coordinate-wise median; the user explicitly saves that stable vector as JSON in MySQL. An authenticated user can add a sample or choose **Update / replace face profile**; replacement requires confirmation and replaces only that user's existing vectors in one database transaction. The camera frame itself is not saved.

The sign-in screen shows a live camera preview while scanning and asks the user to center their face with steady lighting. It gathers seven detected vectors and takes the median for each coordinate to reduce single-frame variation. Enrollment uses the same seven-sample median approach. The auth service compares the candidate with stored vectors using Euclidean distance and the configured threshold. It selects a unique matching user and rejects cases where more than one account is within threshold. The username is then shown in the welcome message. Password sign-in remains available when face matching does not work.

This is not a trained face-recognition embedding. Landmark geometry is sensitive to pose, camera, lighting, and expression, and a photograph or replay attack may defeat a simple matching process. There is no liveness detection. Therefore, the feature is suitable only as a transparent prototype demonstration and must not be used to protect sensitive information.

The project’s language should consistently call the value a “normalized face-landmark vector” rather than implying it is a robust biometric embedding. A production implementation would require a dedicated model, liveness controls, secure storage, explicit consent, retention and deletion policies, and professional privacy/security review.

<!-- PAGEBREAK -->

# 20. MySQL Data Model

The database contains four principal tables. `users` stores a unique username, bcrypt password hash, and creation timestamp. `face_embeddings` stores JSON landmark vectors and a foreign key to the user. `practice_records` stores target character, recognized character, feedback, correctness, optional drawing PNG bytes, and timestamp. `saved_artworks` stores artwork bytes and creation time. User-owned tables use foreign keys with cascading deletion.

The relationships are one-to-many: a user may enroll multiple face vectors, create many practice records, and save many artworks. This structure supports separate attempts and multiple artwork samples without placing large collections in one user row. Indexes support user-scoped practice filtering and time-ordered gallery retrieval.

The practice drawing is stored in `practice_records.drawing_blob` so that a history entry can be previewed alongside its original feedback. Saved free-art drawings are held in `saved_artworks.artwork_blob`. MySQL `LONGBLOB` is used for the image data, while the face template uses the JSON column type.

The application initializes the database and tables at startup using `CREATE TABLE IF NOT EXISTS`. Schema migrations are not currently implemented. Future schema changes should use versioned migrations rather than relying on initialization statements alone.

**Interview commentary:** “The schema represents ownership relationally: each face vector, practice attempt, and artwork points back to one user. Foreign keys preserve referential integrity; user_id indexes support the dashboard’s filtered queries.”

The database connection settings are loaded from `.env` or environment variables, not hard-coded into SQL statements.

<!-- PAGEBREAK -->

# 21. Ownership Checks and Privacy

Every application-level query for practice history, practice previews, deletion, statistics, and saved artwork includes the current user ID as a SQL predicate. The dashboard captures the authenticated user ID from in-memory state, not from a text field supplied by the user. Repository methods validate the ID before querying.

For individual preview or deletion, the repository checks whether the row belongs to the requesting user. If the record exists for a different user, the method raises an explicit unauthorized-access error. If it does not exist at all, it raises a not-found error. This distinction helps the UI communicate failures without returning another user’s content.

The project practices data minimization by avoiding raw face-image storage. Face vectors, practice drawings, and artwork remain sensitive data even when images are absent. They require database access controls, protected backups, retention rules, and encryption in transit. A production deployment should use a restricted MySQL account, TLS, secure secret storage, and a documented deletion process.

The application’s owner-scoped SQL is not the same as database-enforced row-level security. Anyone with unrestricted database credentials could query the tables directly. Therefore the report describes it accurately as application-level ownership enforcement and does not claim that the database itself prevents all cross-user reads.

```python
# Include the signed-in owner's identifier in the selection predicate.
cursor.execute(
    "SELECT id, target_char, ai_feedback "
    "FROM practice_records WHERE user_id = %s ORDER BY timestamp DESC",
    (user_id,),
)
```

**Interview commentary:** “The query is parameterized and owner-scoped. The user ID comes from the authenticated in-memory session, and the placeholder prevents the value from being concatenated into SQL.”

<!-- PAGEBREAK -->

# 22. Personal Dashboard and Learning Analytics

The dashboard is designed as a per-user view. It shows total attempts, correct attempts, attempts needing further practice, and overall accuracy. It also draws a recent 14-day attempt trend from MySQL, provides a scrollable history list, supports date-range and target-character filtering, and allows a learner to preview an attempt’s drawing and saved feedback. It fetches history and saved art in bounded pages (50 practice rows and 20 artworks); one extra row is requested to decide whether a Next control should be enabled. Aggregate statistics continue to cover the full user history rather than just the visible page.

History entries can be deleted individually. Saved artwork is displayed in a gallery and can also be deleted. Each operation uses the current user’s ID in the database repository call. The dashboard loads its statistics, history, and artwork on opening and after filters or relevant actions. After a successful new practice submission, opening or refreshing the dashboard reflects the new record.

Accuracy is calculated as correct attempts divided by total attempts. The empty-history case is handled as zero accuracy rather than a divide-by-zero exception. Date strings are parsed before query execution, and the start date must not be after the end date. Database access is run away from the UI event loop, and route/data-load log messages identify whether the dashboard view mounted and whether its page data returned.

The dashboard still has an unresolved live reliability issue: the user reports that the Flet desktop window closes when navigating to this page. The current route and pagination tests use a mocked page and mocked database; they do not prove that the real Flet desktop session, MySQL server, and camera lifecycle work together. The logged `cannot schedule new futures after shutdown` message occurs during event-loop teardown and may be secondary to the disconnection; it does not identify which event caused the window to close. Until a live run shows the route and data-load stage logs, the failure should remain documented as unresolved rather than described as fixed.

The trend is descriptive, not diagnostic. It counts attempts per day; it does not measure retention, stroke quality, or mastery. A stronger learning analytics design could include progress by character, repeated error patterns, practice intervals, and learner-controlled goals. Those metrics should be introduced only when their educational meaning has been defined and their privacy implications reviewed.

<!-- PAGEBREAK -->

# 23. Configuration and Logging

`config.py` loads a local `.env` file using `python-dotenv` and provides a frozen `Settings` data object. Values include MySQL host and port, database username and password, database name, camera index, DashScope endpoint and key, selected AI mode, request timeout, and face match threshold. Numeric settings are parsed and validated when settings are loaded.

The `.env.example` file contains placeholders rather than live credentials. Users copy it to `.env` and provide local configuration. The actual `.env` file is ignored by version control and must not be shared. This separation allows the same code to run with different machine or database settings without editing source files.

Logging is configured centrally with timestamps, severity, logger name, and message. Expected failures are logged at an appropriate level and then surfaced through a UI notification. Unexpected exceptions are logged with a traceback. API keys and passwords should never be written into logs.

The automatic mode first checks network availability, then uses cloud evaluation if a key exists and the request works; otherwise it falls back to offline OCR. The offline and online settings provide deterministic user-selected behavior. In forced online mode, a missing API key is an explicit error.

```python
# Read the configured AI mode and constrain it to supported choices.
mode = os.getenv("AI_MODE", "auto").strip().lower()
if mode not in {"auto", "offline", "online"}:
    logger.warning("Unsupported AI_MODE %r; using auto mode.", mode)
    mode = "auto"
```

**Interview commentary:** “Configuration is validated at startup and the mode is restricted to known values. An invalid mode is logged and changes to automatic mode, while required credentials for a forced online evaluation are reported explicitly.”

<!-- PAGEBREAK -->

# 24. Performance Design for a Low-VRAM Laptop

The system targets a laptop with 128 MB of dedicated VRAM. It avoids placing a large visual language model on the local device and makes the cloud model available only through DashScope’s HTTPS API. PaddleOCR is explicitly configured with GPU use disabled, so local recognition runs on the CPU. MediaPipe Hands uses `model_complexity=0`, one hand, and moderate camera resolution.

The application avoids performing OCR or language-model inference on every webcam frame. Each frame is used for lightweight tracking, canvas updates, and face landmarks where needed. Recognition happens after an explicit submission event. PaddleOCR also initializes lazily, preventing its model load from slowing initial app launch when no OCR is used.

The camera loop limits frame buffering and updates the UI at a modest interval. Online requests use a timeout, preventing an indefinitely blocked cloud call. Drawing images are encoded at submission or preview boundaries rather than repeatedly invoking a recognition model.

These choices reduce resource pressure, but the total memory footprint still depends on Python, Flet, OpenCV, MediaPipe, PaddleOCR, and operating-system overhead. Dedicated VRAM is not the only memory metric; system RAM and CPU load should also be measured. A future benchmark should record startup time, memory use, frame throughput, OCR latency, and cloud latency on the target machine.

<!-- PAGEBREAK -->

# 25. Error Handling and Reliability

The application anticipates camera absence, permission problems, missing vision dependencies, database connection failures, invalid input, empty drawings, unavailable internet, missing API keys, API timeouts, malformed service responses, and unauthorized record access. These failures are not all treated the same way: camera status is shown in the UI, data errors are raised from repository methods, AI errors are normalized as `AIEngineError`, and account failures are normalized through `AuthenticationError` or `ValueError`.

A failed practice evaluation does not clear the canvas. The drawing is cleared only after a successful database write. This protects learner work from being lost because of a temporary network or database issue. A failed artwork save similarly preserves the current canvas. Empty submissions are rejected before expensive model initialization.

The camera lifecycle is guarded with `try`/`finally` patterns where resources must close. A camera error is logged and shown as an actionable status message. The database connection context manager closes connections after each operation. API requests have a configured timeout, and automatic mode has a local fallback when cloud evaluation cannot complete.

Reliability improvements for production include retry policies with bounded backoff, database migrations, transactional workflow review, structured audit events, backup/restore drills, and more comprehensive integration tests. Errors should be observable without exposing credentials or another user’s data.

<!-- PAGEBREAK -->

# 26. Testing and Verification

The project’s focused `unittest` suite does not require a live MySQL server, a DashScope key, or a connected webcam for most tests. Mocks isolate the database and camera dependencies. Tests cover bcrypt hashing and password limits, face matching and ambiguity rejection, OCR result parsing, empty-submission validation, camera dependency availability, pinch detection and hysteresis, non-actionable hand poses, canvas ink persistence, owner-scoped query construction, and PNG placeholder validity.

The latest recorded focused validation completed 42 unit tests successfully, and Python syntax validation passed for the changed modules. The tests use mocks for most database, camera, and cloud-service behavior. They verify selected code paths, including dashboard route mounting and page offsets, but do not exercise a live Flet desktop session or a real MySQL server. These checks do not replace testing hand tracking and three-fingertip pen activation with the target laptop’s webcam.

These checks do not prove the application is production-ready. Unit tests use controlled input; they do not prove that natural hand movements are consistently detected. Manual testing should cover multiple writing speeds, camera distances, lighting, hand orientation, brief occlusion, and accidental pen activation. Database behavior should also be exercised against a disposable test database before deployment.

The project report distinguishes test evidence from assumptions. Passing unit tests show that selected logic behaves as expected for those test cases; they do not demonstrate educational benefit or biometric security.

<!-- PAGEBREAK -->

# 27. Installation and First Run

The documented setup uses Python 3.11 in a virtual environment on Windows. The user installs dependencies from `requirements.txt`, copies `.env.example` to `.env`, sets MySQL credentials, starts a MySQL server, and launches `python main.py`. The app creates its configured database and tables at startup if the database account has sufficient privileges.

The webcam must be accessible to the application. Windows privacy settings may block camera access to desktop applications. If the camera is not detected, check device availability, camera privacy permissions, and `CAMERA_INDEX`. The MediaPipe version is pinned to 0.10.9 because the application uses the legacy Solutions API. Protobuf is pinned to 3.20.2 for compatibility with the tested PaddlePaddle stack.

Offline OCR is loaded on its first evaluation and may require a one-time model download depending on the local installation. Online evaluation requires `DASHSCOPE_API_KEY`. If no API key or internet is available, automatic mode can use PaddleOCR offline.

The first-run checklist is: verify Python and dependencies, configure MySQL, confirm the `.env` file is local and unshared, start the app, create an account, enroll a face, test both sign-in choices, confirm camera feedback, draw a small target, submit once, and inspect the user’s dashboard. Do not put real passwords or API keys into the report or screenshots.

<!-- PAGEBREAK -->

# 28. Demonstration Walkthrough

An effective demonstration should show the complete workflow without implying that every feature is a production service. Begin by introducing the project’s constraints and architecture. Explain that the laptop performs low-complexity hand tracking and CPU OCR, while the optional Qwen vision-language model is called remotely. Mention that the raw face camera frame is not saved and that the face vector is only a demo convenience.

Next, create a test account with a non-sensitive demonstration password and enroll the face in good lighting. Return to the login page and demonstrate face sign-in, then sign out and demonstrate password sign-in. Open the learning workspace, choose a simple character, and show the large writing canvas with its bottom-right camera inset. Enlarge the inset to verify that the face and full writing hand are visible, then compact it to restore writing space. The camera view marks thumb, index, and middle fingertips in orange, blue, and magenta; the small blue canvas cursor follows the index fingertip but is not saved. Touch thumb, middle, and index fingertips together to activate the pen, trace with the index fingertip, move the index away to lift the pen, then bring all three together again to draw a separate stroke. Use the Clear canvas and Submit drawing buttons to demonstrate explicit controls.

Open Face setup to demonstrate how an authenticated user can add a face sample or replace the saved face profile after a confirmation prompt. The replacement affects only that user's face vectors; password sign-in and learning records remain unchanged.

Finish by submitting through the Submit drawing button. Explain the recognition mode shown in the feedback and open the dashboard to review statistics, history, and the saved drawing preview. Apply a target-character or date filter, and show how a record can be deleted. Open free-art mode to demonstrate artwork storage without AI evaluation.

If internet or MySQL is not available, explain the limitation and use a test environment or a prepared non-sensitive demonstration account. Never expose a real `.env` file or API key. A responsible presentation also shows failure behavior, such as a camera-unavailable status or an empty-drawing error.

<!-- PAGEBREAK -->

# 29. Limitations and Responsible Use

The project is a prototype. Its face descriptor consists of normalized facial landmark geometry; it is not a trained identity embedding, does not include liveness detection, and can be vulnerable to pose variation or spoofing. Face-only sign-in must not be used for sensitive accounts. The face threshold is configurable but has not been validated on a representative dataset.

Hand tracking and pen-grip classification rely on landmark geometry. They may fail under occlusion, poor lighting, unusual hand orientation, or motion outside the camera view. Grip thresholds are based on normalized hand geometry and require user testing. MediaPipe’s landmarks are not a complete interpretation of Chinese stroke order.

Offline OCR recognizes characters but only performs a simple comparison with the target. It is not trained or benchmarked for this project's air-written images. Cloud model feedback may be incorrect, incomplete, or inconsistent. Online mode transmits the submitted canvas image and target to DashScope; users must be informed and must be able to choose offline mode.

Dashboard loading is not yet demonstrated as reliable in the actual desktop runtime. Pagination bounds history and artwork rendering, and asynchronous database access avoids blocking the UI loop, but neither technique alone proves that the Flet route and app session remain alive. The recurring executor-shutdown exception appears after disconnection and should not be mistaken for a root-cause diagnosis. The next verification must capture the route-stage log, data-load result or exception, app-window state, and matching process exit status from one controlled run.

Application-level owner-scoped SQL is not a substitute for database row-level security, and local secret handling is not a complete production key-management solution. The app lacks a formal migration system, deployment hardening, operational monitoring, backup policy, and a completed educational outcome study.

Responsible use requires honest descriptions of these limitations. The system should not grade high-stakes examinations, make consequential decisions about learners, or claim biometric assurance.

<!-- PAGEBREAK -->

# 30. Future Development Plan

The most important next step is usability validation of the stroke interaction. A small pilot can ask participants to draw a set of characters while measuring missed strokes, accidental connections, pinch detection stability, completion time, and subjective ease of use. Thresholds should be calibrated using collected task observations rather than adjusted only by intuition. The study should use informed consent and avoid retaining camera frames.

Recognition quality can be measured with a labeled set of air-drawn characters. Report character-level accuracy, confusion matrices, and results separated by character complexity and drawing conditions. For cloud feedback, have qualified Chinese-language reviewers assess whether the advice is correct, actionable, and appropriately uncertain. Offline and online paths should be compared only on metrics they are designed to support.

Security and privacy improvements include replacing demo face matching with a trusted authentication provider, adding session expiration and lockout controls, using TLS for MySQL, adding retention and deletion features, protecting backups, and conducting a threat model. Database schema changes should be versioned. The UI can add keyboard accessibility, localization, accessibility contrast checks, and an explicit consent prompt before sending images online.

Performance work should profile CPU, system memory, camera frame rate, OCR latency, and cloud latency on the target laptop. Optional optimizations should be justified by measurements. Additional features should not compromise core reliability or data minimization.

<!-- PAGEBREAK -->

# 31. Academic Evaluation Method

An academic evaluation should use a pre-defined research question. One possible question is whether learners can complete multi-stroke air-writing tasks with acceptable usability and recognition performance on a low-resource laptop. A second question could compare the usefulness of brief offline feedback and detailed online feedback, while keeping the evaluation tasks and target characters consistent.

The protocol should specify participant criteria, number and difficulty of characters, camera placement, lighting, practice duration, training instructions, and how success is measured. Participants should be told when an image is transmitted to a cloud service. The study should not collect more personal information than necessary; video should not be recorded unless justified, consented to, and securely handled.

Quantitative measures might include recognition accuracy, false pen activations, successful multi-stroke completion rate, task time, and repeated attempts. Qualitative measures might include perceived workload, clarity of instructions, and trust in feedback. The analysis should report sample size, exclusions, confidence intervals where appropriate, and limitations.

No experiment should be described as completed until its data has actually been gathered and analyzed. The current implementation and its unit tests establish software behavior for selected cases; they do not establish learning effectiveness, clinical value, or fairness across populations.

<!-- PAGEBREAK -->

# 32. Technical Interview Questions and Talking Points

**Why use Flet?** Flet provides a Python-first way to build desktop UI controls and routing, allowing the project to keep the application interface and service logic in one Python codebase.

**Why not run Qwen locally?** The target laptop has only 128 MB of dedicated VRAM. The project uses Qwen2.5-VL through DashScope’s hosted API and does not download model weights locally.

**How do you avoid latency on every frame?** Camera frames update hand/face tracking and the canvas. Recognition is invoked only after explicit submission, and the UI runs evaluation in a worker thread.

**How are strokes separated?** Touching thumb, middle, and index activates the pen, while the index fingertip writes. Moving the index away lifts the virtual pen and resets the line endpoint without erasing the canvas, so the next three-finger contact starts a distinct stroke.

**How is private data isolated?** Practice, art, and face rows contain a user foreign key. Repository queries filter by the signed-in user ID and reject cross-owner previews or deletes.

**Is face sign-in secure?** No. It is a demo based on normalized MediaPipe landmark geometry, with no liveness check. Password sign-in is also available, and face matching must not protect sensitive accounts.

**What does offline mode do?** PaddleOCR runs on CPU and checks whether recognized text contains the target. It does not generate detailed structural advice.

When answering, distinguish architectural decisions from measured results. If a number has not been benchmarked, describe it as a configured parameter, not a performance guarantee. If a limitation has not been tested, acknowledge it and propose a validation method.

<!-- PAGEBREAK -->

# 33. Conclusion

AirWrite demonstrates a modular approach to combining desktop interaction, computer vision, character evaluation, and personal learning records. Its user can touch thumb, middle, and index fingertips to activate a pen, trace with the index fingertip, move the index away to start a new stroke, use on-screen buttons to submit or clear, and review the attempt in a private dashboard. The architecture keeps camera processing, evaluation, authentication, configuration, and database operations in separate modules.

The resource strategy is central to the design. MediaPipe Hands uses its lowest model-complexity setting, PaddleOCR is configured for CPU execution, cloud Qwen2.5-VL is never run locally, and model inference occurs only after submission. The application also has a MySQL schema with user foreign keys and owner-scoped reads and deletes.

The implementation’s value should be described with appropriate boundaries. Unit tests support claims about selected code paths, but a live camera smoke test and real dashboard-session verification remain incomplete. Tests do not prove that all users can write comfortably, that model feedback is accurate, or that face matching is secure. The future work plan identifies usability testing, recognition benchmarks, dashboard lifecycle diagnosis, privacy improvements, and stronger authentication as priorities.

The project is a foundation for a more rigorous learning tool. Its strongest presentation is an honest one: explain what is implemented, demonstrate the full workflow, show how resource constraints shaped the architecture, and identify what evidence is still needed.

<!-- PAGEBREAK -->

# 34. Module-by-Module Improvement Register

This register maps the current implementation to concrete areas for improvement. The purpose is to distinguish implemented behavior from work that remains. Each module should be evaluated with a repeatable test, an observable result, and a stated boundary. Improvements should be prioritized by user impact: character recognition quality and dashboard reliability are the highest current risks because they directly affect the central learning workflow.

The register does not claim that proposed work has been completed. Acceptance criteria are recommendations for future development. Thresholds should be chosen before a benchmark and justified by the intended use; a prototype should not select a convenient threshold after seeing its test results.

<!-- PAGEBREAK -->

## 34.1 Character Input and Recognition

**Current implementation.** Air strokes are drawn from MediaPipe fingertip landmarks onto an in-memory canvas. A learner explicitly submits a PNG, after which PaddleOCR or the DashScope model attempts to identify it. Offline correctness is a simple comparison between the target and recognized text. The online service is asked for short structural feedback, but the result is not a deterministic handwriting score.

**Limitation.** Air-written images do not have the same appearance as conventional printed text or a neatly cropped handwritten character. Stroke gaps can be caused by pen-grip loss rather than by the intended character. Canvas scale, stroke width, starting position, and the number of pen lifts all affect the image. A single high-confidence OCR string can still be the wrong character, and the current target match does not describe the cause of an error. No labeled corpus or real-world accuracy study has been completed.

**Improvement area.** First define the input contract: one target character per submission, expected canvas dimensions, minimum stroke count, and handling for blank or multi-character results. Preserve the original PNG for review, then experiment with separate preprocessing variants such as whitespace cropping, grayscale conversion, contrast normalization, and conservative thresholding. Evaluate each variant on the same held-out users; do not adopt an image transformation solely because it improves a small hand-picked sample. Consider returning confidence and alternate candidates when the OCR library supports them. Keep low-confidence output distinct from a definite incorrect answer.

**Verification plan.** Collect consented air-writing examples from multiple writers and split evaluation by writer so the same person does not appear in both training/tuning and test partitions. Report exact-character top-1 accuracy, confusion pairs, no-recognition rate, and latency for offline mode. For online feedback, have qualified reviewers judge identification correctness and advice usefulness separately. Include sample counts and uncertainty intervals. The feature is improved only when the documented benchmark is repeatable and its limits are visible to learners.

<!-- PAGEBREAK -->

## 34.2 Dashboard Loading and Reliability

**Current implementation.** The dashboard loads its data asynchronously so MySQL access does not block the UI event loop. History is requested in 50-row pages and saved artwork in 20-item pages, with one additional row used to detect a following page. Summary statistics and the 14-day trend are computed for the entire account history. Route and data-load stage messages are written to the application log. The disconnect cleanup callback is asynchronous to avoid dispatching that cleanup through a thread pool during session teardown.

**Limitation.** The desktop user has reported that the application window closes when Dashboard is selected. The unit test covers a mocked Flet page and mocked database responses; it verifies mounting and history pagination, not a live desktop session. The repeated `cannot schedule new futures after shutdown` message is emitted during event-loop teardown. It is evidence of a cleanup scheduling problem, but it does not identify what first caused the UI session to close. The live failure is therefore unresolved.

**Improvement area.** Reproduce the problem with one controlled run and capture the logs beginning before the click. Confirm whether `Route change requested: /dashboard`, `Dashboard view mounted`, `Dashboard data load started`, and `Dashboard data loaded` appear, then compare that sequence with the desktop window and Python process state. Test with an empty database, a small account, and a large synthetic dataset. Measure route-to-first-render time separately from database query time. If the route mounts but data does not return, isolate each query and connection. If the route log is absent, investigate frontend navigation and callback dispatch. If all load stages complete before the window closes, investigate the Flet desktop session lifecycle rather than the SQL query.

**Acceptance criteria.** Selecting Dashboard must keep the window and process alive; show a loading state; render statistics and page controls after data returns; and display a clear in-app error if loading fails. Repeated navigation between Workspace and Dashboard must not create concurrent camera loops. Database latency and rendering latency should be measured separately, with the tested record counts documented. Do not describe the issue as fixed until it passes a live repeatable test.

<!-- PAGEBREAK -->

## 34.3 Camera Lifecycle and Hand Tracking

**Current implementation.** OpenCV captures webcam frames. MediaPipe Hands tracks one hand with `model_complexity=0`; face landmarks are only requested on face-related pages. Fingertip filtering and confidence checks reduce isolated jumps. The thumb, middle, and index fingertips form the pen grip, and the index fingertip controls the canvas point. Camera status is surfaced in the UI.

**Limitation.** Synthetic tests can verify state transitions but cannot represent changes in lighting, skin appearance, camera optics, hand orientation, motion blur, or occlusion. The 20-frame-per-second target is an interval goal, not a guaranteed achieved frame rate. A camera may also be busy or released while a background capture operation is completing. These conditions can affect both pen reliability and page navigation.

**Improvement area.** Run a repeatable hardware test at the target laptop’s camera resolution and record frame processing time, dropped frames, CPU use, and pen activation/lift transitions. Test front-facing and rotated hands, near and far positions, quick and slow writing, partial occlusion, and brief tracking loss. Tune the engage and release thresholds using collected observations and report the tested camera/model settings. Treat loss of hand detection as pen-up so the application never connects an unobserved gap into a long stroke.

**Verification plan.** Add deterministic unit tests for absent landmarks, low handedness confidence, out-of-bounds coordinates, rapid movement, and tracking recovery. Add a manual checklist for camera acquisition, permission denial, route exit, sign-out, and application close. Confirm that every exit path releases the capture object exactly once and that navigating away stops camera updates before the old page is disposed. Keep face and hand camera frames out of persistent storage.

<!-- PAGEBREAK -->

## 34.4 User Interface and Navigation

**Current implementation.** Flet builds the login, face setup, learning, free-art, dashboard, and settings views. The workspace keeps the canvas as the primary surface and places the live preview in a compact corner panel. Visible controls submit, save, clear, filter, paginate, and navigate. Application state stores the authenticated user and current camera/pen state.

**Limitation.** A responsive layout can still behave differently across window sizes and desktop rendering environments. The current dashboard close report shows that mocked route tests are not enough to validate the real desktop navigation path. A long-running camera task, an in-flight database load, and a route change need coordinated lifecycle behavior. Keyboard-only operation, accessibility labels, localization, and screen-reader use have not been comprehensively evaluated.

**Improvement area.** Write down each route’s entry and exit responsibilities, especially camera ownership and asynchronous tasks. Prefer handlers with explicit lifetimes, prevent duplicate submissions, and ensure page controls are updated only while their view remains active. Add loading and error states that preserve the user’s work. Check at several window sizes and use long feedback strings, Chinese characters, empty datasets, and unavailable-camera states during UI review.

**Verification plan.** Build UI tests around user-visible behavior: navigation changes the route, the intended page appears, a route can be left and reopened, and a failed action does not erase the canvas. Add a live Flet smoke test for the dashboard issue and manually verify the packaged desktop app on Windows. The goal is not merely to avoid an exception; it is to preserve the user’s session and make failures understandable.

<!-- PAGEBREAK -->

## 34.5 MySQL, Ownership, and Privacy

**Current implementation.** MySQL tables relate users to face landmark JSON, practice records, and saved artwork through foreign keys. Repository methods use parameterized SQL and authenticated user IDs for owner-scoped reads and deletes. Face camera frames are not stored; practice drawings and free-art images are persisted only when the user explicitly submits or saves them.

**Limitation.** Owner checks are application-level controls, not database row-level security. The app does not yet include schema migrations, retention configuration, backup/restore procedures, a managed secret store, or a full audit trail. Storing only face landmarks instead of face images reduces retained data but does not make the vector non-sensitive. Practice images and usernames are also personal data.

**Improvement area.** Add versioned schema migrations and test them against an empty database and a previous schema version. Use a least-privilege MySQL account that cannot administer unrelated databases. Use TLS outside localhost, encrypted backups, documented retention, and deletion of a user's associated records. Review transaction boundaries around account setup, face replacement, practice submission, and deletion. Keep secrets in environment configuration and ensure logs never include credentials, full face vectors, or drawing contents.

**Verification plan.** Add tests that attempt cross-user history reads, image previews, statistics, artwork listings, and deletes. Confirm that each returns no foreign data and that unauthorized deletion leaves the row intact. Run integration tests against a disposable MySQL instance in CI or a documented local environment. A separate security review is required before any sensitive or public deployment.

<!-- PAGEBREAK -->

## 34.6 Online and Offline Evaluation

**Current implementation.** The AI engine normalizes offline and online results into one `Evaluation` shape. PaddleOCR is initialized on demand and configured for CPU use. In automatic mode, DashScope is used only when network and credentials permit; failures can fall back to local OCR. Forced online mode reports a missing key or request error rather than silently presenting a local answer as cloud feedback.

**Limitation.** OCR output and model advice are probabilistic. A target match does not prove correct stroke order, and free-form model comments may be inaccurate. Connectivity probes do not guarantee that the later API request will succeed. API model versions, latency, limits, and provider behavior can change. Online use transmits the submitted canvas and target to a third party.

**Improvement area.** Record the evaluation mode, model identifier, latency, and error category without logging secrets or image payloads. Validate response parsing against missing fields, malformed JSON, non-Chinese output, multiple characters, and low-confidence content. Make the UI label the source of feedback and explain that online suggestions are not authoritative. Keep the offline path independently testable and ensure it remains usable when the API key is absent.

**Verification plan.** Mock network failures, timeouts, HTTP errors, empty model responses, and malformed OCR results. Benchmark CPU time and memory after the first lazy initialization and on subsequent calls. For cloud evaluation, use a small opt-in test set and manually review quality; do not submit private learner images to third-party services without informed consent.

<!-- PAGEBREAK -->

## 34.7 Testing and Measurement

**Current implementation.** The standard-library `unittest` suite uses mocks to test authentication, OCR parsing, face comparison, camera state, canvas behavior, user-scoped SQL, route creation, and dashboard pagination. The latest focused run passed 42 tests. Python syntax checks also passed for the recently changed modules. A GitHub Actions workflow runs tests and publishes Python coverage reports.

**Limitation.** Unit test success is not a measure of recognition accuracy, smoothness, dashboard live stability, privacy compliance, or educational benefit. Mocked database calls do not exercise MySQL behavior, and synthetic landmarks do not reproduce the webcam. Coverage percentage measures executed code, not whether user-important behavior is correct.

**Improvement area.** Keep tests divided into unit, integration, and manual hardware checks. Add the smallest regression test when a concrete failure is reproduced. Track recognition quality separately from code coverage. For dashboard reliability, save one controlled terminal log and event sequence as a bug report without including account passwords or API keys. For camera interaction, document device, lighting, frame size, and test procedure so that results can be repeated.

**Verification plan.** Run `python -m unittest discover -s tests -p test_core.py -v` on supported Python, generate `coverage.xml` and HTML locally, and verify that CI uploads both. Avoid treating the coverage report as a JaCoCo report: the project is Python and uses coverage.py’s Cobertura-compatible XML. Add real MySQL or camera integration jobs only when the CI environment can safely provide isolated services and hardware-independent fixtures.

<!-- PAGEBREAK -->

## 34.8 GitHub Packaging and Maintenance

**Current implementation.** The project has a runtime dependency list, a safe `.env.example`, a `.gitignore` that excludes local secrets and generated files, a rewritten setup-oriented README, and a GitHub Actions test workflow. Coverage XML and HTML are uploaded as workflow artifacts instead of committing machine-generated reports into the source tree.

**Limitation.** A prepared working tree is not the same as a published repository. No GitHub remote, license choice, release version, or public deployment has been established here. Dependency ranges and model downloads may change over time, and the project has not been tested across a broad operating-system matrix. The `.env` file is present locally and must remain excluded from any upload.

**Improvement area.** Before publishing, inspect the staged file list, confirm that `.env`, `.venv`, caches, logs, database dumps, and camera images are absent, and scan for credentials. Select a license intentionally; do not assume that dependencies and project code share the same terms. Document tested Python and operating-system versions, dependency update policy, and how to report bugs. Pin or constrain dependency versions based on reproducible tests rather than arbitrary exact pins.

**Verification plan.** Run the workflow from a clean checkout, verify the artifact contains `coverage.xml` and `htmlcov`, and follow the README from a fresh virtual environment. Check all documentation links and ensure no report claims that the dashboard issue or recognition accuracy has been validated. Create a GitHub repository only after reviewing the final file list and choosing the desired visibility.

<!-- PAGEBREAK -->

# Appendix A. Important Source Files

`main.py` is the Flet application entry point. It configures the desktop page, initializes service objects, builds the login, workspace, art, dashboard, face registration, and settings screens, and handles route guards and UI actions.

`config.py` loads configuration from environment variables and `.env`, validates numeric settings, and configures logging. `.env.example` documents expected keys without containing actual credentials.

`db.py` creates the MySQL schema and provides persistence functions. It validates user identifiers, scopes record operations to owners, and distinguishes missing records from unauthorized access.

`auth.py` handles username validation, bcrypt password hashing, password verification, face-vector validation, and demo distance-based identity matching.

`camera_vision.py` opens the webcam, configures MediaPipe Hands and Face Mesh, detects the pen grip, tracks fingertip movement, renders the air canvas, and serializes frames.

`ai_engine.py` defines the common evaluation result and dispatches to CPU PaddleOCR or the DashScope API. It validates submissions, parses outputs, applies timeouts, and falls back in automatic mode.

`tests/test_core.py` contains focused unit tests that mock external dependencies where possible. `requirements.txt` lists the runtime packages and selected version constraints. `abstract.md` stores the concise thesis abstract.

<!-- PAGEBREAK -->

# Appendix B. Project Glossary

**Air-writing:** Writing-like movement performed in free space and captured by a camera.

**Landmark:** A coordinate associated with a detected anatomical point, such as a fingertip or facial feature.

**Normalized coordinate:** A coordinate expressed relative to image dimensions, typically on a scale from zero to one.

**Stroke:** A continuous line segment rendered while the index finger is in a writing pose.

**Three-fingertip pen grip:** The interaction in which the learner clusters thumb, middle, and index fingertips to lower the virtual pen; the index fingertip controls the writing point.

**Pen lift:** The transition caused by moving the index fingertip away from the thumb-middle grip; existing canvas ink remains and the next three-finger contact begins a separate stroke.

**PaddleOCR:** Local optical character recognition library used by the offline evaluation path.

**Qwen2.5-VL:** A multimodal model called remotely through the DashScope API for richer feedback.

**Foreign key:** A relational database constraint linking a row to a row in another table.

**Owner-scoped query:** A query that includes the authenticated user ID in its predicate.

**Face-landmark vector:** The normalized numeric coordinates derived from a face mesh; in this project it is not a trained identity embedding.

**VRAM:** Dedicated video memory. The project avoids local vision-language model inference because the target device has very limited dedicated VRAM.

<!-- PAGEBREAK -->

# Appendix C. Technical References

The following official or primary documentation is useful when maintaining the project. Dependency versions and API behavior should be checked against the project’s pinned environment before upgrading.

- Python documentation: https://docs.python.org/3/
- Flet documentation: https://flet.dev/docs/
- OpenCV documentation: https://docs.opencv.org/
- MediaPipe Solutions documentation: https://ai.google.dev/edge/mediapipe/solutions/guide
- PaddleOCR documentation: https://github.com/PaddlePaddle/PaddleOCR
- MySQL documentation: https://dev.mysql.com/doc/
- bcrypt project documentation: https://github.com/pyca/bcrypt/
- Alibaba Cloud Model Studio / DashScope documentation: https://help.aliyun.com/zh/model-studio/

The implementation-specific facts in this report are based on the source files in this project. External documentation explains the libraries and services; it does not establish that the project has passed a research or security evaluation.

**Final interview reminder:** Explain the architecture, show the drawing workflow, discuss the CPU/offline/cloud trade-off, and be transparent that face matching and educational effectiveness require further validation.
