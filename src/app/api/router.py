from fastapi import APIRouter

from app.api.v1 import costs, hacking, health, rewards, runs

api_router = APIRouter(prefix="/api/v1")
for module in (health, runs, hacking, rewards, costs):
    api_router.include_router(module.router)
