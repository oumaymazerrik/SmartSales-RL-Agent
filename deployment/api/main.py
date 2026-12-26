import json
import hashlib
import torch

from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

from experiments.v3_1.ppo_v31 import ActorCritic


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models/ppo_smartsales_v31.pth"
METADATA_PATH = ROOT / "models/model_metadata.json"

STATES = [
    "engagement",
    "interest",
    "budget",
    "readiness",
    "fatigue",
    "remaining_time"
]

ACTIONS = [
    "Email",
    "Call",
    "Demo",
    "Wait",
    "Disqualify"
]

DESCRIPTIONS = {
    "Email": "Send a personalized follow-up email.",
    "Call": "Schedule a commercial call.",
    "Demo": "Propose a product demonstration.",
    "Wait": "Allow the prospect time before further contact.",
    "Disqualify": "Review the prospect for possible disqualification."
}

runtime = {}


# ==========================================
# REQUEST SCHEMA
# ==========================================

class ProspectState(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    engagement: float = Field(ge=0, le=1)
    interest: float = Field(ge=0, le=1)
    budget: float = Field(ge=0, le=1)
    readiness: float = Field(ge=0, le=1)
    fatigue: float = Field(ge=0, le=1)
    remaining_time: float = Field(ge=0, le=1)


# ==========================================
# RESPONSE SCHEMA
# ==========================================

class Recommendation(BaseModel):

    model_version: str
    algorithm: str
    inference_mode: str

    action_id: int
    recommended_action: str
    description: str

    selected_probability: float
    action_probabilities: dict[str, float]

    estimated_state_value: float

    human_review_required: bool = True
    deployment_status: str = "prototype"


# ==========================================
# MODEL LOADING
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    torch.set_num_threads(1)

    with open(
        METADATA_PATH,
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    actual_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    if actual_hash != metadata["sha256"]:
        raise RuntimeError("Model integrity check failed.")

    if metadata["state_features"] != STATES:
        raise RuntimeError("State feature mapping mismatch.")

    if metadata["action_mapping"] != {
        str(i): action
        for i, action in enumerate(ACTIONS)
    }:
        raise RuntimeError("Action mapping mismatch.")

    model = ActorCritic(6, 5)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()
    model.requires_grad_(False)

    if not all(
        torch.isfinite(p).all().item()
        for p in model.parameters()
    ):
        raise RuntimeError("Invalid model parameters.")

    runtime["model"] = model
    runtime["metadata"] = metadata

    print("SmartSales PPO model loaded successfully.")
    print("Model integrity: VERIFIED")

    yield

    runtime.clear()


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="SmartSales RL Agent API",
    description=(
        "Next Best Action recommendations "
        "using a PPO reinforcement learning agent."
    ),
    version="3.1.0",
    lifespan=lifespan
)


# ==========================================
# ROOT ENDPOINT
# ==========================================

@app.get("/")
def root():

    return {
        "service": "SmartSales RL Agent",
        "version": "3.1.0",
        "algorithm": "PPO",
        "status": "running"
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": "model" in runtime,
        "model_integrity": "verified"
    }


# ==========================================
# MODEL INFORMATION
# ==========================================

@app.get("/model/info")
def model_info():

    return runtime["metadata"]


# ==========================================
# NEXT BEST ACTION
# ==========================================

@app.post(
    "/predict",
    response_model=Recommendation
)
def predict(prospect: ProspectState):

    state = torch.tensor(
        [
            getattr(prospect, feature)
            for feature in STATES
        ],
        dtype=torch.float32
    )

    model = runtime["model"]

    with torch.inference_mode():

        probabilities, value = model(state)

        action_id = probabilities.argmax().item()

    action = ACTIONS[action_id]

    return Recommendation(

        model_version="3.1",
        algorithm="PPO-Clip",
        inference_mode="greedy",

        action_id=action_id,

        recommended_action=action,

        description=DESCRIPTIONS[action],

        selected_probability=float(
            probabilities[action_id].item()
        ),

        action_probabilities={
            name: float(probabilities[i].item())
            for i, name in enumerate(ACTIONS)
        },

        estimated_state_value=float(value.item()),

        human_review_required=True,

        deployment_status="prototype"
    )

# ==========================================
# CRM STATE BUILDER
# ==========================================

from deployment.api.state_builder import (
    CRMProspect,
    StateBuilder,
    STATE_BUILDER_VERSION
)


@app.post("/predict/crm")
def predict_crm(prospect: CRMProspect):

    normalized_state = StateBuilder.build(prospect)

    state = ProspectState(**normalized_state)

    recommendation = predict(state)

    return {
        "lead_id": prospect.lead_id,
        "state_builder_version": STATE_BUILDER_VERSION,
        "normalized_state": normalized_state,
        "recommendation": recommendation.model_dump()
    }


@app.post("/state/build")
def build_crm_state(prospect: CRMProspect):

    return {
        "lead_id": prospect.lead_id,
        "state_builder_version": STATE_BUILDER_VERSION,
        "normalized_state": StateBuilder.build(prospect)
    }

# Versioned contextual model; the original v3.1 routes remain unchanged.
from deployment.api.contextual import router as contextual_router
app.include_router(contextual_router)
from deployment.api.copilot import router as copilot_router
app.include_router(copilot_router)
