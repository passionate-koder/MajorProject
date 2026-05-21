from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from backend.app.api.endpoints import router as api_router

app = FastAPI(
    title="Personalized Federated Learning API",
    description="API for managing and monitoring PFL healthcare simulations.",
    version="1.0.0"
)

# Configure CORS to allow frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all for development; restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routers
app.include_router(api_router, prefix="/api")

@app.get("/")
async def root():
    return {"message": "PFL Healthcare Backend is running"}

if __name__ == "__main__":
    # Ensure this is run from the root directory: python -m backend.app.main
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8008, reload=True)
