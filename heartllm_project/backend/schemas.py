from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

class PredictRequest(BaseModel):
    features: Dict[str, Any] = Field(..., description="Feature name to value mapping")

class PredictResponse(BaseModel):
    probability: float
    predicted_label: int
    model_version: str
    top_features: Optional[List[str]] = None

class ExplainRequest(BaseModel):
    features: Dict[str, Any]

class ExplainResponse(BaseModel):
    method: str
    details: dict

class WhatIfRequest(BaseModel):
    features: Dict[str, Any]
    changes: Dict[str, Any]

class WhatIfResponse(BaseModel):
    original_probability: float
    new_probability: float
    delta: float
