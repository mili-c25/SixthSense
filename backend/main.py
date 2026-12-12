


        
from fastapi import FastAPI, HTTPException

from backend.schemas.detection import DetectionPayload
from backend.routes.websocket import router as websocket_router
from backend.routes.websocket import manager


app = FastAPI(
    title="SixthSense Backend",
    description="Backend API for SixthSense",
    version="1.0.0"
)

# Store the latest detection payload.
latest_detection: DetectionPayload | None = None

# Register WebSocket endpoint.
app.include_router(websocket_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to SixthSense Backend",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "SixthSense Backend"
    }


@app.post("/detections")
async def receive_detections(payload: DetectionPayload):
    global latest_detection

    latest_detection = payload

    # Send the new payload to connected dashboard clients.
    await manager.broadcast(payload.model_dump(mode="json"))

    return {
        "message": "Detection data received successfully",
        "schema_version": payload.schema_version,
        "detections_received": len(payload.detections)
    }


@app.get("/detections/latest")
def get_latest_detections():
    if latest_detection is None:
        raise HTTPException(
            status_code=404,
            detail="No detection data received yet"
        )

    return latest_detection
