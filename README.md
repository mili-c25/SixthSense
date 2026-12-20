## My Role & Contributions

I contributed to the AI pipeline and backend development of SixthSense as part of a collaborative project.

My work focused on developing the computer-vision processing pipeline, analyzing detected obstacles, and integrating the AI output with a FastAPI backend.

### 1. AI Pipeline Development

- Integrated **YOLO11n** for real-time object detection.
- Worked with **Depth Anything V2 (ViT-S)** for relative depth estimation.
- Used **ONNX Runtime** to run depth estimation on CPU.
- Developed obstacle analysis logic to categorize detected objects into LEFT, CENTRE, and RIGHT directions.
- Implemented obstacle prioritization based on estimated depth categories.
- Added movement-warning stabilization to reduce inconsistent warnings between frames.
- Structured detection results into JSON payloads for backend communication.

### 2. Backend Development & Integration

- Developed a **FastAPI backend** to receive AI detection results.
- Implemented REST API endpoints:
  - `POST /detections` — receives detection payloads.
  - `GET /detections/latest` — retrieves the latest detection data.
  - `GET /health` — checks backend health.
- Implemented a WebSocket endpoint at `/ws/detections` for real-time detection updates.
- Integrated the AI processing pipeline with the backend using HTTP requests.
- Used Pydantic schemas for payload validation.
- Added validation to reject unexpected fields and invalid numerical values.

### 3. Testing & Validation

- Tested REST API endpoints and WebSocket communication.
- Tested multiple WebSocket connections and client disconnections.
- Tested invalid payload handling.
- Performed end-to-end testing of AI-to-backend communication.
- Verified that detection payloads could be transmitted successfully to the running backend.

### Technologies Used

| Area | Technologies |
|---|---|
| Programming | Python |
| Object Detection | YOLO11n |
| Depth Estimation | Depth Anything V2 |
| Computer Vision | OpenCV |
| Model Inference | ONNX Runtime |
| Backend | FastAPI |
| API Communication | HTTPX, REST API, WebSockets |
| Data Validation | Pydantic |
| Version Control | Git, GitHub |

### Learning Outcomes

Through this contribution, I gained practical experience in:

- Integrating multiple AI models into a processing pipeline.
- Building backend APIs using FastAPI.
- Designing and validating structured JSON communication.
- Connecting an AI application with a backend service.
- Testing REST APIs and real-time WebSocket communication.
- Collaborating on a multi-component software engineering project.

**My contribution:** AI pipeline development and backend integration.

**Project status:** Collaborative project under development. The complete mobile application and hardware integration are separate parts of the overall project.
