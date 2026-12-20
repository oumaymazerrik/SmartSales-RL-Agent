"""Versioned inference routes for the contextual PPO prototype."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import torch
from torch import nn
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from deployment.api.state_builder import CRMProspect, StateBuilder, STATE_BUILDER_VERSION

router=APIRouter(prefix="/v4",tags=["Contextual PPO prototype"])
ROOT=Path(__file__).resolve().parents[1]/"models"
STATE_FIELDS=("engagement","interest","budget","readiness","fatigue","remaining_time")
ACTIONS=("Email","Call","Demo","Wait","Disqualify")

class ContextualState(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    engagement:float=Field(ge=0,le=1)
    interest:float=Field(ge=0,le=1)
    budget:float=Field(ge=0,le=1)
    readiness:float=Field(ge=0,le=1)
    fatigue:float=Field(ge=0,le=1)
    remaining_time:float=Field(ge=0,le=1)

class ContextualActorCritic(nn.Module):
    """Inference-only implementation matching the exported Tanh actor/critic."""
    def __init__(self,width=64):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(6,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,5))
        self.critic=nn.Sequential(nn.Linear(6,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
    def forward(self,x):
        return self.actor(x),self.critic(x).squeeze(-1)

@lru_cache(maxsize=1)
def load_contextual():
    path=ROOT/"ppo_contextual_v4.pth"
    meta=json.loads((ROOT/"contextual_model_metadata.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=meta["sha256"]:
        raise RuntimeError("Contextual checkpoint integrity failure")
    if (meta["state_features"]!=list(STATE_FIELDS) or meta["action_mapping"]!={str(i):a for i,a in enumerate(ACTIONS)}
         or meta["activation"]!="Tanh" or meta["model_file"]!=path.name):
        raise RuntimeError("Contextual model mapping mismatch")
    model=ContextualActorCritic(meta["width"])
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Invalid contextual model parameters")
    model.eval(); model.requires_grad_(False)
    return model,meta

def get_contextual():
    try:
        return load_contextual()
    except (OSError,ValueError,KeyError,RuntimeError) as exc:
        raise HTTPException(status_code=503,detail="Contextual model unavailable or integrity validation failed") from exc

def recommendation(state:ContextualState,*,affordable=None,expired=None):
    model,meta=get_contextual()
    x=torch.tensor([getattr(state,f) for f in STATE_FIELDS],dtype=torch.float32)
    with torch.inference_mode():
        logits,v=model(x)
        probs=logits.softmax(-1)
    action_id=int(probs.argmax())
    action=ACTIONS[action_id]
    affordable=state.budget>=.999999 if affordable is None else affordable
    expired=state.remaining_time<=0 if expired is None else expired
    flags=[]
    if expired: flags.append("expired_cycle")
    if state.fatigue>=.7 and action in ACTIONS[:3]: flags.append("high_fatigue_contact")
    if affordable and action=="Disqualify": flags.append("budget_sufficient_disqualification")
    if (affordable and state.readiness>=.8 and state.interest>=.7 and state.fatigue<.5
        and action in ("Email","Wait","Disqualify") and not expired):
        flags.append("ready_lead_review")
    # Preserve raw PPO recommendation, but block forwarding uncertain or stale
    # recommendations to a workflow. Even eligible recommendations require review.
    blocked=bool(flags)
    return dict(model_version=meta["model_version"],training_seed=meta["training_seed"],
        algorithm="PPO-Clip",inference_mode="greedy",action_id=action_id,
        model_recommended_action=action,recommended_action=None if blocked else action,
        selected_probability=float(probs[action_id]),action_probabilities={a:float(probs[i]) for i,a in enumerate(ACTIONS)},
        estimated_state_value=float(v),state_value_units="synthetic shaped discounted reward",
        probability_semantics="policy action probability, not probability of conversion",
        review_flags=flags,decision_status="review_only" if blocked else "pending_human_approval",
        human_review_required=True,automatic_execution_allowed=False,deployment_status="prototype")

@router.get("/health")
def health():
    _,meta=get_contextual()
    return dict(status="healthy",model_loaded=True,model_integrity="verified",model_version=meta["model_version"])

@router.get("/model/info")
def info():
    _,meta=get_contextual()
    return meta

@router.post("/predict")
def predict(state:ContextualState):
    return recommendation(state)

@router.post("/predict/crm")
def predict_crm(prospect:CRMProspect):
    normalized=StateBuilder.build(prospect)
    return dict(lead_id=prospect.lead_id,state_builder_version=STATE_BUILDER_VERSION,
        normalized_state=normalized,
        recommendation=recommendation(ContextualState(**normalized),
             affordable=prospect.available_budget>=prospect.product_price,expired=prospect.days_remaining==0))
