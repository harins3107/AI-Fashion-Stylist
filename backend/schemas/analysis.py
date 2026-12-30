"""Pydantic schemas for CV personal analysis, skin tone, and desktop capture endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class PersonalAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    face_image: str | None = None
    body_image: str | None = None


class SkinToneAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    face_image: str | None = None
    image: str | None = None


class DesktopCaptureRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    kind: Literal["face", "body"] = "face"
