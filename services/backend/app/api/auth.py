"""/api/auth: password auth, SSO (Google, Microsoft), session cookie."""

import logging
from typing import cast
from urllib.parse import quote

import httpx2
from authlib.integrations.base_client import OAuthError
from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.responses import RedirectResponse
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.auth.deps import CurrentUser, OptionalUser, SettingsDep
from app.auth.linking import resolve_sso_user
from app.auth.oauth import (
    PROVIDERS,
    Provider,
    SsoError,
    callback_url,
    complete_sso,
)
from app.auth.passwords import hash_password, normalize_email, verify_password
from app.auth.rate_limit import login_attempt_allowed
from app.auth.schemas import (
    LoginRequest,
    ProvidersResponse,
    RegisterRequest,
    UserResponse,
)
from app.auth.tokens import clear_session_cookie, set_session_cookie
from app.config import ApiSettings
from app.db.models import User, UserIdentity
from app.db.session import SessionDep

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])


async def _user_response(session: AsyncSession, user: User) -> UserResponse:
    rows = await session.scalars(
        select(UserIdentity.provider)
        .where(UserIdentity.user_id == user.id)
        .order_by(UserIdentity.provider)
    )
    providers = cast(list[Provider], sorted(set(rows)))
    return UserResponse(
        id=user.id,
        email=user.email,
        display_name=user.display_name,
        has_password=user.password_hash is not None,
        is_admin=user.is_admin,
        providers=providers,
        created_at=user.created_at,
    )


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


@router.post("/register", status_code=status.HTTP_201_CREATED)
async def register(body: RegisterRequest, session: SessionDep) -> UserResponse:
    email = normalize_email(body.email)
    if await session.scalar(select(User.id).where(User.email == email)) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists")
    user = User(
        email=email,
        password_hash=await run_in_threadpool(hash_password, body.password),
        display_name=body.display_name,
    )
    session.add(user)
    await session.commit()
    await session.refresh(user)
    return await _user_response(session, user)


@router.post("/login")
async def login(
    body: LoginRequest,
    request: Request,
    response: Response,
    session: SessionDep,
    settings: SettingsDep,
) -> UserResponse:
    email = normalize_email(body.email)
    redis: Redis = request.app.state.redis
    if not await login_attempt_allowed(
        redis, email, _client_ip(request), settings.login_rate_limit_per_minute
    ):
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Too many login attempts. Try again in a minute.",
            headers={"Retry-After": "60"},
        )
    user = await session.scalar(select(User).where(User.email == email))
    password_hash = user.password_hash if user else None
    # SSO-only users have no password hash, so password login is a 401 for them.
    if not await run_in_threadpool(verify_password, password_hash, body.password) or user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid email or password")
    set_session_cookie(response, user.id, settings)
    return await _user_response(session, user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(_: CurrentUser, settings: SettingsDep) -> Response:
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    clear_session_cookie(response, settings)
    return response


@router.get("/me")
async def me(user: CurrentUser, session: SessionDep) -> UserResponse:
    return await _user_response(session, user)


@router.get("/providers")
async def providers(settings: SettingsDep) -> ProvidersResponse:
    return ProvidersResponse(providers=[p for p in PROVIDERS if settings.sso_enabled(p)])


def _login_error(settings: ApiSettings, code: str) -> RedirectResponse:
    base = settings.public_base_url.rstrip("/")
    return RedirectResponse(f"{base}/login?error={quote(code)}", status_code=status.HTTP_302_FOUND)


@router.get("/oauth/{provider}/login", response_model=None)
async def oauth_login(provider: Provider, request: Request, settings: SettingsDep) -> Response:
    if not settings.sso_enabled(provider):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Sign-in provider is not enabled")
    client = request.app.state.oauth.create_client(provider)
    try:
        response: Response = await client.authorize_redirect(
            request, callback_url(settings, provider)
        )
    except (httpx2.HTTPError, OAuthError) as exc:
        logger.warning(
            "sso start failed: %s",
            type(exc).__name__,
            extra={"provider": provider, "code": "sso_unavailable"},
        )
        return _login_error(settings, "sso_unavailable")
    return response


@router.get("/oauth/{provider}/callback", response_model=None)
async def oauth_callback(
    provider: Provider,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
    current_user: OptionalUser,
) -> Response:
    if not settings.sso_enabled(provider):
        return _login_error(settings, "provider_disabled")
    try:
        claims = await complete_sso(request, provider, settings)
        user = await resolve_sso_user(session, claims, current_user)
    except SsoError as exc:
        logger.warning(
            "sso sign-in failed: %s", exc.reason, extra={"provider": provider, "code": exc.code}
        )
        return _login_error(settings, exc.code)

    logger.info("sso sign-in succeeded", extra={"provider": provider})
    response = RedirectResponse(
        f"{settings.public_base_url.rstrip('/')}/", status_code=status.HTTP_302_FOUND
    )
    set_session_cookie(response, user.id, settings)
    return response
