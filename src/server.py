import math
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import CrossEncoder

app = FastAPI()

def scaled_shifted_tanh_tensor(x, k=1.0):
    """Tensor-compatible activation function for the model"""
    return 0.5 * (torch.tanh(k * x) + 1.0)

def scaled_shifted_tanh(x: float, k: float = 1.0) -> float:
    """Scalar activation function for individual values"""
    return 0.5 * (math.tanh(k * x) + 1.0)

model = CrossEncoder("./models/checkpoint-7200", activation_fn=lambda x: scaled_shifted_tanh_tensor(x, k=1.0))

class RerankRequest(BaseModel):
    pairs: list[list[str]]


@app.post("/predict")
async def predict(req: RerankRequest):
    scores = model.predict(req.pairs)

    return {"scores": scores.tolist()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
