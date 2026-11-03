"""Persistence for imported run folders. Each row keeps its validated Pydantic JSON."""

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class RunRow(Base):
    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    kind: Mapped[str] = mapped_column(String(16), index=True)
    reward_kind: Mapped[str | None] = mapped_column(String(16), index=True)
    provenance: Mapped[str] = mapped_column(String(8))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    summary_json: Mapped[str] = mapped_column(Text)

    curve: Mapped[list["CurvePointRow"]] = relationship(cascade="all, delete-orphan")
    hacking: Mapped[list["HackingExampleRow"]] = relationship(cascade="all, delete-orphan")
    eval: Mapped["EvalRow | None"] = relationship(cascade="all, delete-orphan")


class CurvePointRow(Base):
    __tablename__ = "curve_points"

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    step: Mapped[int] = mapped_column(primary_key=True)
    point_json: Mapped[str] = mapped_column(Text)


class HackingExampleRow(Base):
    __tablename__ = "hacking_examples"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id"), index=True)
    kind: Mapped[str] = mapped_column(String(32), index=True)
    step: Mapped[int]
    example_json: Mapped[str] = mapped_column(Text)


class EvalRow(Base):
    __tablename__ = "evals"

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    role: Mapped[str] = mapped_column(String(16), index=True)
    eval_json: Mapped[str] = mapped_column(Text)
