"""App session tokens: HS256 JWTs carried in an HttpOnly cookie."""

import uuid
from datetime import UTC, datetime, timedelta

import jwt
from fastapi import Response

from app.config import ApiSettings

SESSION_COOKIE = "session"
ALGORITHM = "HS256"


class InvalidSessionError(Exception):
    pass


def create_session_token(user_id: uuid.UUID, settings: ApiSettings) -> str:
    now = datetime.now(UTC)
    claims = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(hours=settings.session_ttl_hours),
    }
    return jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm=ALGORITHM)


def decode_session_token(token: str, settings: ApiSettings) -> uuid.UUID:
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[ALGORITHM],
            options={"require": ["sub", "exp", "iat"]},
        )
        return uuid.UUID(claims["sub"])
    except (jwt.PyJWTError, ValueError) as exc:
        raise InvalidSessionError(str(exc)) from None


def set_session_cookie(response: Response, user_id: uuid.UUID, settings: ApiSettings) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        create_session_token(user_id, settings),
        max_age=settings.session_ttl_hours * 3600,
        path="/",
        httponly=True,
        secure=settings.is_production,
        samesite="lax",
    )


def clear_session_cookie(response: Response, settings: ApiSettings) -> None:
    response.delete_cookie(
        SESSION_COOKIE, path="/", httponly=True, secure=settings.is_production, samesite="lax"
    )
