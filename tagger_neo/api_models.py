"""Purpose: Pydantic models for the API."""
from typing import List, Dict, Optional

from pydantic import BaseModel, Field


class TaggerInterrogateRequest(BaseModel):
    """Interrogate request model"""
    # modules.api.models.InterrogateRequest was removed in Forge Neo, so the
    # image field it provided is declared here
    image: str = Field(
        default='',
        title='Image',
        description='Image to work on, must be a Base64 string containing '
                    'the image\'s data.',
    )
    model: str = Field(
        title='Model',
        description='The interrogate model used, one of GET '
                    '/tagger/v1/interrogators.',
    )
    threshold: float = Field(
        title='Threshold',
        description='Tags with a confidence above this are returned.',
        default=0.0,
    )
    character_threshold: Optional[float] = Field(
        title='Character threshold',
        description='Threshold for tags that name a character; the same as '
                    'threshold when left out.',
        default=None,
    )


class TaggerInterrogateResponse(BaseModel):
    """Interrogate response model"""
    caption: Dict[str, Dict[str, float]] = Field(
        title='Caption',
        description='The generated captions for the image: the confidences '
                    'under "tag" and under "rating".'
    )


class TaggerInterrogatorsResponse(BaseModel):
    """Interrogators response model"""
    models: List[str] = Field(
        title='Models',
        description='Names to use as model in an interrogate request.'
    )
