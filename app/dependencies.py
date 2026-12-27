import uuid

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_db
from app.core.security import decode_token
from app.models import Membership, Organization, Role, User

bearer = HTTPBearer(auto_error=False)


async def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer), db: AsyncSession = Depends(get_db)) -> User:
    if not credentials:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    try:
        user_id = uuid.UUID(decode_token(credentials.credentials))
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Invalid token subject") from exc
    user = await db.get(User, user_id)
    if not user or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User is inactive or missing")
    return user


async def organization_access(organization_id: uuid.UUID, user: User = Depends(current_user), db: AsyncSession = Depends(get_db)) -> tuple[Organization, Membership]:
    result = await db.execute(select(Organization, Membership).join(Membership, Membership.organization_id == Organization.id).where(Organization.id == organization_id, Membership.user_id == user.id))
    access = result.one_or_none()
    if not access:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Organization not found")
    return access


def require_roles(*roles: Role):
    async def dependency(access: tuple[Organization, Membership] = Depends(organization_access)):
        organization, membership = access
        if membership.role not in roles:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient role")
        return organization, membership
    return dependency


StudioAccess = tuple[Organization, Membership]
ADMIN_ROLES = (Role.owner, Role.admin)
STUDIO_ROLES = (*ADMIN_ROLES, Role.teacher)
studio_access = require_roles(*STUDIO_ROLES)
admin_access = require_roles(*ADMIN_ROLES)
student_access = require_roles(Role.student)
