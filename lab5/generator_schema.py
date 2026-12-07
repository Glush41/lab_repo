from pydantic import BaseModel, Field, field_validator
from typing import Literal, Optional

class GeneratorConfig(BaseModel):
    data_root: str = Field(..., description="путь к CIFAR-100")
    subset_per_class: int = Field(20, gt=0, le=100)
    mode: Literal["similar", "random"] = "similar"
    seed: int = Field(42, ge=0)
    # ручки дрейфа
    drift_shift: float = Field(0.0, ge=0.0, le=1.0, description="сдвиг средних пикселей")
    drift_noise: float = Field(0.0, ge=0.0, le=1.0, description="пиксельный шум")
    drift_label_flip: float = Field(0.0, ge=0.0, le=1.0, description="переворот меток")
    # выход
    output_path: str = Field("lab5/synthetic.npz")

    @field_validator("output_path")
    @classmethod
    def must_be_npz(cls, v):
        if not v.endswith(".npz"):
            raise ValueError("output_path must end with .npz")
        return v
