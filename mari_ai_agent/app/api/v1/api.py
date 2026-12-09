# app/api/v1/api.py
"""
Main API router with all endpoints
"""

from fastapi import APIRouter
from app.api.v1.endpoints import (
    health,
    academic,
    chat,
    teacher_chat,
    teacher_multiagent,
    teacher_responses,
    prediction,
    recommendation,
    rag,
    copilot,
    teacher_agent,
)

api_router = APIRouter()

# Include all endpoint routers
api_router.include_router(health.router, prefix="/health", tags=["health"])
api_router.include_router(academic.router, prefix="/academic", tags=["academic"])
api_router.include_router(chat.router, prefix="/chat", tags=["chat"])
api_router.include_router(teacher_chat.router, prefix="/chat/teacher", tags=["teacher-chat"])
api_router.include_router(
    teacher_multiagent.router,
    prefix="/chat/teacher",
    tags=["teacher-multiagent"],
)
api_router.include_router(
    teacher_responses.router,
    prefix="/chat/teacher",
    tags=["teacher-responses"],
)
api_router.include_router(prediction.router, prefix="/prediction", tags=["prediction"])
api_router.include_router(recommendation.router, prefix="/recommendation", tags=["recommendation"])
api_router.include_router(rag.router, prefix="/rag", tags=["rag"])
api_router.include_router(copilot.router, prefix="/copilot", tags=["copilot"])
api_router.include_router(teacher_agent.router, prefix="/teacher-agent", tags=["teacher-agent"])

# Root endpoint
@api_router.get("/")
async def root():
    """
    Mari AI Agent API Root
    """
    return {
        "message": "Mari AI Agent API",
        "version": "1.0.0",
        "status": "operational",
        "endpoints": {
            "health": "/api/v1/health/",
            "academic": "/api/v1/academic/",
            "chat": "/api/v1/chat/",
            "teacher_chat": "/api/v1/chat/teacher/",
            "teacher_multiagent": "/api/v1/chat/teacher/multiagent",
            "teacher_responses": "/api/v1/chat/teacher/responses",
            "teacher_agent": "/api/v1/teacher-agent/",
            "prediction": "/api/v1/prediction/",
            "recommendation": "/api/v1/recommendation/",
            "rag": "/api/v1/rag/",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    }