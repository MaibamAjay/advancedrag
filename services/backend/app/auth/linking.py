"""Find, link or create the user for an SSO sign-in.

Rules, in order (see docs/DECISIONS.md for the change from the spec):
1. (provider, sub) already known -> sign that user in.
2. A signed-in user started the flow -> link the identity to them.
3. The email already belongs to an account -> refuse with `account_exists`.
   Accounts are never linked by email, because the base has no email
   verification (a password account could have been registered by someone else).
4. Otherwise create a new user with this identity.
"""

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.oauth import SsoClaims, SsoError
from app.db.models import User, UserIdentity


def _identity(claims: SsoClaims, user: User) -> UserIdentity:
    return UserIdentity(
        user_id=user.id,
        provider=claims.provider,
        subject=claims.subject,
        tenant_id=claims.tenant_id,
        email=claims.email,
    )


async def resolve_sso_user(
    session: AsyncSession, claims: SsoClaims, current_user: User | None
) -> User:
    identity = await session.scalar(
        select(UserIdentity).where(
            UserIdentity.provider == claims.provider,
            UserIdentity.subject == claims.subject,
        )
    )
    if identity is not None:
        user = await session.get(User, identity.user_id)
        if user is None:  # pragma: no cover - cascade delete keeps this consistent
            raise SsoError("sso_failed", "identity without user")
        return user

    if current_user is not None:
        session.add(_identity(claims, current_user))
        await _commit(session)
        return current_user

    if not claims.email:
        raise SsoError("email_missing", "provider returned no email address")

    if await session.scalar(select(User.id).where(User.email == claims.email)) is not None:
        raise SsoError("account_exists", "email belongs to an existing account")

    user = User(email=claims.email, display_name=claims.name)
    session.add(user)
    await session.flush()
    session.add(_identity(claims, user))
    await _commit(session)
    return user


async def _commit(session: AsyncSession) -> None:
    try:
        await session.commit()
    except IntegrityError:
        # A concurrent sign-in created the same user or identity.
        await session.rollback()
        raise SsoError("account_exists", "concurrent sign-in conflict") from None
