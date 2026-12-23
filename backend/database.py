from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class StudyDocument(db.Model):
    """Tracks uploaded or pre-seeded study materials organized by subject."""

    __tablename__ = "study_documents"

    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)
    subject = db.Column(db.String(120), nullable=False)
    default_unit = db.Column(db.String(120), default="Unit 1: Core Concepts", nullable=False)
    chunk_count = db.Column(db.Integer, default=0, nullable=False)
    is_sample = db.Column(db.Boolean, default=False, nullable=False)
    created_at = db.Column(
        db.DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "subject": self.subject,
            "default_unit": self.default_unit,
            "chunk_count": self.chunk_count,
            "is_sample": self.is_sample,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class QuizAttempt(db.Model):
    """Stores each completed quiz attempt for progress tracking."""

    __tablename__ = "quiz_attempts"

    id = db.Column(db.Integer, primary_key=True)
    subject = db.Column(db.String(120), nullable=False)
    unit = db.Column(db.String(160), default="All Units", nullable=False)
    topic = db.Column(db.String(160), default="All Topics", nullable=False)
    score = db.Column(db.Integer, nullable=False)
    total_questions = db.Column(db.Integer, nullable=False)
    percentage = db.Column(db.Float, nullable=False)
    created_at = db.Column(
        db.DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "subject": self.subject,
            "unit": self.unit,
            "topic": self.topic,
            "score": self.score,
            "total_questions": self.total_questions,
            "percentage": self.percentage,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class TopicMastery(db.Model):
    """Aggregates per-topic accuracy to automatically detect weak topics (< 70% mastery)."""

    __tablename__ = "topic_mastery"

    id = db.Column(db.Integer, primary_key=True)
    subject = db.Column(db.String(120), nullable=False)
    unit = db.Column(db.String(160), nullable=False)
    topic = db.Column(db.String(160), nullable=False)
    attempts = db.Column(db.Integer, default=0, nullable=False)
    correct_answers = db.Column(db.Integer, default=0, nullable=False)
    total_questions = db.Column(db.Integer, default=0, nullable=False)
    mastery_pct = db.Column(db.Float, default=0.0, nullable=False)
    updated_at = db.Column(
        db.DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    def to_dict(self) -> dict:
        status = "strong" if self.mastery_pct >= 80 else ("moderate" if self.mastery_pct >= 70 else "weak")
        return {
            "id": self.id,
            "subject": self.subject,
            "unit": self.unit,
            "topic": self.topic,
            "attempts": self.attempts,
            "correct_answers": self.correct_answers,
            "total_questions": self.total_questions,
            "mastery_pct": round(self.mastery_pct, 1),
            "status": status,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class SavedFlashcard(db.Model):
    """Persists generated flashcards and whether the student has mastered them."""

    __tablename__ = "saved_flashcards"

    id = db.Column(db.Integer, primary_key=True)
    subject = db.Column(db.String(120), nullable=False)
    unit = db.Column(db.String(160), nullable=False)
    topic = db.Column(db.String(160), nullable=False)
    front = db.Column(db.Text, nullable=False)
    back = db.Column(db.Text, nullable=False)
    mastered = db.Column(db.Boolean, default=False, nullable=False)
    created_at = db.Column(
        db.DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "subject": self.subject,
            "unit": self.unit,
            "topic": self.topic,
            "front": self.front,
            "back": self.back,
            "mastered": self.mastered,
        }