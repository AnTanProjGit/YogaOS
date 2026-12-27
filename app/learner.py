import uuid
from datetime import UTC, datetime, timedelta
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import StudioAccess
from app.models import Booking, BookingPayment, Schedule
from app.students import linked_student
from app.studio_settings import lock_studio


class PaymentInput(BaseModel):
    amount_minor: int = Field(strict=True, ge=1, le=100_000_000)


class PaymentRead(PaymentInput):
    model_config = ConfigDict(from_attributes=True)

    status: Literal["reported", "paid"]
    updated_at: datetime


class PortalBooking(BaseModel):
    id: uuid.UUID
    title: str
    room: str
    timezone: str
    starts_at: datetime
    status: Literal["confirmed", "waitlisted"]
    confirmed_at: datetime | None
    payment: PaymentRead | None


class StudentPortalRead(BaseModel):
    bookings: list[PortalBooking]
    recent: list[PortalBooking]


class ParticipationRead(BaseModel):
    confirmed_at: datetime


async def student_portal_data(db: AsyncSession, access: StudioAccess) -> StudentPortalRead:
    student = await linked_student(db, access)
    now = datetime.now(UTC)
    query = (
        select(Booking, Schedule.starts_at, Schedule.timezone, Schedule.room, Schedule.plan["title"].astext, BookingPayment)
        .join(Schedule, Schedule.id == Booking.schedule_id)
        .outerjoin(BookingPayment, BookingPayment.booking_id == Booking.id)
        .where(
            Booking.student_id == student.id, Schedule.organization_id == access[0].id,
            Schedule.cancelled_at.is_(None),
        )
    )
    future = await db.execute(query.where(
        Schedule.starts_at >= now, Schedule.starts_at <= now + timedelta(days=7),
        Booking.status.in_(("confirmed", "waitlisted")),
    ).order_by(Schedule.starts_at, Schedule.id).limit(50))
    recent = await db.execute(query.where(
        Schedule.starts_at < now, Schedule.starts_at >= now - timedelta(days=30), Booking.status == "confirmed",
    ).order_by(Schedule.starts_at.desc(), Schedule.id).limit(30))

    def rows(result):
        return [
            PortalBooking(
                id=booking.id, title=title, room=room, timezone=zone, starts_at=starts_at,
                status=booking.status, confirmed_at=booking.confirmed_by_student_at,
                payment=PaymentRead.model_validate(payment) if payment else None,
            )
            for booking, starts_at, zone, room, title, payment in result
        ]

    return StudentPortalRead(bookings=rows(future), recent=rows(recent))


async def own_confirmed_booking(
    db: AsyncSession, access: StudioAccess, booking_id: uuid.UUID,
) -> tuple[Booking, Schedule]:
    student = await linked_student(db, access)
    row = (await db.execute(
        select(Booking, Schedule).join(Schedule, Schedule.id == Booking.schedule_id)
        .where(Booking.id == booking_id, Booking.student_id == student.id,
               Schedule.organization_id == access[0].id),
    )).one_or_none()
    if row is None:
        raise HTTPException(404, "Booking not found")
    booking, schedule = row
    if booking.status != "confirmed" or schedule.cancelled_at is not None:
        raise HTTPException(409, "Booking is not confirmed")
    return booking, schedule


async def confirm_participation(db: AsyncSession, access: StudioAccess, booking_id: uuid.UUID) -> datetime:
    await lock_studio(db, access[0].id)
    booking, schedule = await own_confirmed_booking(db, access, booking_id)
    now = datetime.now(UTC)
    if schedule.starts_at <= now:
        raise HTTPException(409, "Schedule is closed for booking changes")
    if booking.confirmed_by_student_at is None:
        booking.confirmed_by_student_at = now
    await db.commit()
    return booking.confirmed_by_student_at


async def save_payment(db: AsyncSession, booking_id: uuid.UUID, amount_minor: int, paid: bool) -> PaymentRead:
    receipt = await db.get(BookingPayment, booking_id)
    status = "paid" if paid else "reported"
    if receipt and receipt.status == "paid" and not paid:
        raise HTTPException(409, "Payment is already verified")
    if not receipt:
        receipt = BookingPayment(
            booking_id=booking_id, status=status, amount_minor=amount_minor, updated_at=datetime.now(UTC),
        )
        db.add(receipt)
    elif receipt.status != status or receipt.amount_minor != amount_minor:
        receipt.status, receipt.amount_minor, receipt.updated_at = status, amount_minor, datetime.now(UTC)
    await db.commit()
    return PaymentRead.model_validate(receipt)


async def report_payment(
    db: AsyncSession, access: StudioAccess, booking_id: uuid.UUID, amount_minor: int,
) -> PaymentRead:
    await lock_studio(db, access[0].id)
    booking, schedule = await own_confirmed_booking(db, access, booking_id)
    if schedule.starts_at < datetime.now(UTC) - timedelta(days=30):
        raise HTTPException(409, "Payment reporting period has ended")
    return await save_payment(db, booking.id, amount_minor, paid=False)
