"""Grant or revoke the admin flag. The API never changes it.

python -m app.admin grant EMAIL
python -m app.admin revoke EMAIL
python -m app.admin list
"""

import argparse
import sys

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_database_settings
from app.db.engine import make_sync_engine
from app.db.models import User


def _set_admin(session: Session, email: str, value: bool) -> str:
    user = session.scalar(select(User).where(User.email == email.strip().lower()))
    if user is None:
        raise SystemExit(f"No user with email {email!r}. They must register or sign in first.")
    user.is_admin = value
    session.commit()
    return f"{user.email}: admin={'yes' if value else 'no'}"


def _list_admins(session: Session) -> str:
    emails = session.scalars(select(User.email).where(User.is_admin).order_by(User.email)).all()
    return "\n".join(emails) if emails else "No admins."


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m app.admin", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("grant", "revoke"):
        commands.add_parser(name).add_argument("email")
    commands.add_parser("list")
    args = parser.parse_args(argv)

    engine = make_sync_engine(get_database_settings().database_url)
    try:
        with Session(engine) as session:
            if args.command == "list":
                print(_list_admins(session))
            else:
                print(_set_admin(session, args.email, args.command == "grant"))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main(sys.argv[1:])
