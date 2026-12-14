# File: scripts/modal_teacher_app.py
"""Optional Modal Starter ($30/mo free credit) serverless GPU endpoint for Wave 4 fallback."""
from __future__ import annotations

import os

try:
    import modal
    from fastapi import File, Header, HTTPException, UploadFile
except ImportError:  # allow importing or linting without modal/torch installed
    modal = None

MODEL_ID = "google/siglip2-large-patch16-256"
PROMPTS = [
    "battery", "cardboard", "carton_beverage", "construction", "ewaste_large", "ewaste_small",
    "general_residual", "glass", "hazardous_chemical", "medical", "metal_aluminum", "metal_other",
    "metal_steel", "organic_food", "organic_garden", "paper", "plastic_hdpe", "plastic_ldpe",
    "plastic_other", "plastic_pet", "plastic_pp", "plastic_ps", "plastic_pvc", "plastic_unknown",
    "textile", "wood",
]

if modal is not None:
    image = modal.Image.debian_slim(python_version="3.12").pip_install(
        "fastapi[standard]", "torch", "transformers", "pillow"
    )
    app = modal.App("wasteai-wave4-teacher")

    @app.cls(image=image, gpu="T4", scaledown_window=60, timeout=30)
    class TeacherModel:
        @modal.enter()
        def load(self) -> None:
            import torch
            from transformers import AutoModel, AutoProcessor

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.proc = AutoProcessor.from_pretrained(MODEL_ID)
            self.model = AutoModel.from_pretrained(MODEL_ID).to(self.device).eval()

        @modal.fastapi_endpoint(method="POST")
        async def predict(
            self,
            image: UploadFile = File(...),
            authorization: str = Header(default=""),
        ) -> dict:
            """Accept multipart UploadFile (`image`), fail closed on missing/invalid Bearer token."""
            import hmac
            from io import BytesIO
            import torch
            from PIL import Image

            expected = os.getenv("MODAL_AUTH_TOKEN", "").strip()
            token = authorization.removeprefix("Bearer ").strip()
            if not expected or not hmac.compare_digest(token, expected):
                raise HTTPException(status_code=401, detail="unauthorized")
            raw_bytes = await image.read()
            buf = BytesIO(raw_bytes)
            with Image.open(buf) as raw:
                im = raw.convert("RGB")
            buf.close()
            del raw_bytes
            texts = [f"a photo of {c.replace('_', ' ')} waste" for c in PROMPTS]
            inputs = self.proc(
                text=texts, images=im, padding="max_length", return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits_per_image[0]
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
            return {"scores": {c: round(float(p), 5) for c, p in zip(PROMPTS, probs)}}
