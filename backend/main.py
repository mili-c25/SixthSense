import cv2
import numpy as np
from datetime import datetime, timezone, timedelta
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from vision import process_frame, initialize_models
app = FastAPI(title="SixthSense Backend")
IST = timezone(timedelta(hours=5, minutes=30))
@app.on_event("startup")
def startup():
    print("Loading SixthSense models...")
    initialize_models()
    print("SixthSense backend is ready!")
@app.get("/")
def home():
    return {
        "message": "SixthSense Backend is running",
        "status": "online"
    }
@app.websocket("/ws/detection")
async def detection_websocket(websocket: WebSocket):
    await websocket.accept()
    print("Frontend connected!")
    try:
        while True:
            image_bytes = await websocket.receive_bytes()
            # Convert received bytes into an OpenCV frame.
            image_array = np.frombuffer(image_bytes, dtype=np.uint8)
            frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            if frame is None:
                await websocket.send_json({
                    "error": "Invalid camera frame"
                })
                continue
            # Run the existing SixthSense processing pipeline.
            result = process_frame(frame)
            # Skip frames that are not scheduled for processing.
            if result is None:
                continue
            # Remove the image object; it is not JSON serializable.
            result.pop("annotated_frame", None)
            response = {
                "version": "1.0",
                "timestamp": datetime.now(IST).isoformat(),
                **result
            }
            await websocket.send_json(response)
    except WebSocketDisconnect:
        print("Frontend disconnected!")
    except Exception as error:
        print(f"WebSocket error: {error}")
        await websocket.close()