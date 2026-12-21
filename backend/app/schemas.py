from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RegisterIn(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(min_length=8, max_length=128)
    full_name: str = Field(default="", max_length=255)
    organization_name: str | None = Field(default=None, max_length=255)


class LoginIn(BaseModel):
    email: str
    password: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserOut(ORM):
    id: int
    email: str
    full_name: str
    job_title: str = ""
    created_at: datetime


class UserUpdate(BaseModel):
    full_name: str | None = Field(default=None, max_length=255)
    job_title: str | None = Field(default=None, max_length=255)


class PasswordChange(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8, max_length=128)


class OrgOut(ORM):
    id: int
    name: str
    slug: str
    plan: str
    settings: dict = {}


class OrgWithRole(OrgOut):
    role: str


class OrgCreate(BaseModel):
    name: str = Field(min_length=2, max_length=255)


class OrgUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=255)
    settings: dict | None = None
    plan: Literal["free", "pro"] | None = None


class MemberOut(BaseModel):
    user_id: int
    email: str
    full_name: str
    role: str


class RoleChange(BaseModel):
    role: Literal["viewer", "analyst", "admin", "owner"]


class InviteIn(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    role: Literal["viewer", "analyst", "admin"] = "viewer"


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    description: str = Field(default="", max_length=5000)


class ProjectOut(ORM):
    id: int
    org_id: int
    name: str
    description: str
    archived: bool
    created_at: datetime
