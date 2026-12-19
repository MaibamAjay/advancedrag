"""Request and response models for /api/auth."""

import uuid
from datetime import datetime

from pydantic import BaseModel, EmailStr, Field

from app.auth.oauth import Provider
from app.auth.passwords import MAX_PASSWORD_LENGTH, MIN_PASSWORD_LENGTH


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=MAX_PASSWORD_LENGTH)
    display_name: str | None = Field(default=None, max_length=200)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=MAX_PASSWORD_LENGTH)


class UserResponse(BaseModel):
    id: uuid.UUID
    email: str
    display_name: str | None
    has_password: bool
    is_admin: bool
    providers: list[Provider]
    created_at: datetime


class ProvidersResponse(BaseModel):
    providers: list[Provider]
