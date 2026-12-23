import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from backend.database import QuizAttempt, SavedFlashcard, StudyDocument, TopicMastery, db
from rag_engine.document_parser import SUPPORTED_EXTENSIONS, parse_curriculum_document
from rag_engine.llm_provider import LLMProvider
from rag_engine.seed_samples import seed_sample_files
from rag_engine.study_generator import StudyGenerator
from rag_engine.vector_store import HybridVectorStore

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
UPLOADS_DIR = ROOT_DIR / "uploads"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

rag_lock = threading.Lock()

app = Flask(
    __name__,
    template_folder=str(ROOT_DIR / "frontend" / "templates"),
    static_folder=str(ROOT_DIR / "frontend" / "static"),
)
app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv(
    "DATABASE_URL", f"sqlite:///{(ARTIFACTS_DIR / 'adaptlearn.db').as_posix()}"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB max upload

db.init_app(app)

vector_store = HybridVectorStore(ARTIFACTS_DIR / "rag_index.pkl")
llm_provider = LLMProvider()
study_gen = StudyGenerator(vector_store, llm_provider)


def _bootstrap_samples_if_empty() -> None:
    """Seeds default B.Tech AI/ML & DBMS notes on first startup so the app is immediately usable."""
    with app.app_context():
        db.create_all()
        if StudyDocument.query.count() == 0:
            written = seed_sample_files()
            all_chunks = []
            for subject, path in written:
                doc = StudyDocument(
                    filename=path.name,
                    subject=subject,
                    default_unit="Unit 1: Core Concepts",
                    chunk_count=0,
                    is_sample=True,
                )
                db.session.add(doc)
                db.session.flush()
                chunks = parse_curriculum_document(path, subject=subject)
                for ch in chunks:
                    ch["doc_id"] = doc.id
                doc.chunk_count = len(chunks)
                all_chunks.extend(chunks)
            db.session.commit()
            vector_store.rebuild_from_chunks(all_chunks)


_bootstrap_samples_if_empty()


def _clean_filter(val: str | None) -> str | None:
    if not val or str(val).strip().lower() in {"", "all", "all subjects", "all units", "all topics"}:
        return None
    return str(val).strip()


# ---------- Page Routes ----------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/practice")
def practice():
    return render_template("practice.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# ---------- Health & LLM Settings ----------
@app.route("/api/health", methods=["GET"])
def api_health():
    return jsonify({
        "status": "ok",
        "documents_count": StudyDocument.query.count(),
        "indexed_chunks": len(vector_store.chunks),
        "llm": llm_provider.get_status(),
    })


@app.route("/api/llm-config", methods=["GET", "POST"])
def api_llm_config():
    if request.method == "GET":
        return jsonify(llm_provider.get_status())
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    status = llm_provider.configure(
        gemini_api_key=payload.get("gemini_api_key"),
        gemini_model=payload.get("gemini_model"),
        ollama_url=payload.get("ollama_url"),
        ollama_model=payload.get("ollama_model"),
    )
    return jsonify(status)


# ---------- Syllabus & Document Management ----------
@app.route("/api/syllabus", methods=["GET"])
def api_syllabus():
    docs = StudyDocument.query.order_by(StudyDocument.id.desc()).all()
    return jsonify({
        "tree": vector_store.get_syllabus_tree(),
        "documents": [d.to_dict() for d in docs],
        "total_chunks": len(vector_store.chunks),
    })


@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request."}), 400

    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"error": "Please select a PDF, DOCX, TXT, or MD file."}), 400

    filename = secure_filename(file.filename)
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return jsonify({"error": f"Unsupported file type '{ext}'. Allowed: PDF, DOCX, TXT, MD."}), 400

    subject = (request.form.get("subject") or "General Studies").strip()[:120]
    default_unit = (request.form.get("unit") or "Unit 1: Core Concepts").strip()[:120]
    default_topic = (request.form.get("topic") or Path(filename).stem.replace("_", " ")).strip()[:120]

    save_path = UPLOADS_DIR / filename
    file.save(save_path)

    try:
        chunks = parse_curriculum_document(
            save_path,
            subject=subject,
            default_unit=default_unit,
            default_topic=default_topic,
        )
    except ValueError as exc:
        save_path.unlink(missing_ok=True)
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        save_path.unlink(missing_ok=True)
        return jsonify({"error": f"Failed to parse document: {exc}"}), 400

    doc = StudyDocument(
        filename=filename,
        subject=subject,
        default_unit=default_unit,
        chunk_count=len(chunks),
        is_sample=False,
    )
    db.session.add(doc)
    db.session.commit()

    for ch in chunks:
        ch["doc_id"] = doc.id

    with rag_lock:
        total_chunks = vector_store.add_chunks(chunks)

    return jsonify({
        "status": "uploaded",
        "document": doc.to_dict(),
        "chunks_added": len(chunks),
        "total_indexed_chunks": total_chunks,
    })


@app.route("/api/documents/<int:doc_id>", methods=["DELETE"])
def api_delete_document(doc_id: int):
    doc = db.session.get(StudyDocument, doc_id)
    if not doc:
        return jsonify({"error": "Document not found."}), 404

    with rag_lock:
        remaining = vector_store.remove_document(doc_id)

    db.session.delete(doc)
    db.session.commit()
    return jsonify({"status": "deleted", "doc_id": doc_id, "remaining_chunks": remaining})


# ---------- RAG Tutor & Summarizer ----------
@app.route("/api/ask", methods=["POST"])
def api_ask():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    question = str(payload.get("question", "")).strip()
    if len(question) < 3:
        return jsonify({"error": "Please enter a question (at least 3 characters)."}), 400

    with rag_lock:
        result = study_gen.answer_doubt(
            question=question,
            subject=_clean_filter(payload.get("subject")),
            unit=_clean_filter(payload.get("unit")),
            topic=_clean_filter(payload.get("topic")),
            mode=str(payload.get("mode", "simple")),
            top_k=4,
        )
    return jsonify(result)


@app.route("/api/summarize", methods=["POST"])
def api_summarize():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    with rag_lock:
        result = study_gen.summarize_curriculum(
            subject=_clean_filter(payload.get("subject")),
            unit=_clean_filter(payload.get("unit")),
            topic=_clean_filter(payload.get("topic")),
        )
    return jsonify(result)


# ---------- Quizzes & Weak-Topic Mastery Tracking ----------
@app.route("/api/quiz/generate", methods=["POST"])
def api_quiz_generate():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    try:
        num_q = int(payload.get("num_questions", 5))
    except (TypeError, ValueError):
        num_q = 5
    num_q = max(1, min(num_q, 15))

    with rag_lock:
        result = study_gen.generate_quiz(
            subject=_clean_filter(payload.get("subject")),
            unit=_clean_filter(payload.get("unit")),
            topic=_clean_filter(payload.get("topic")),
            num_questions=num_q,
        )
    return jsonify(result)


@app.route("/api/quiz/submit", methods=["POST"])
def api_quiz_submit():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    answers = payload.get("answers")
    if not isinstance(answers, list) or not answers:
        return jsonify({"error": "Submitted 'answers' must be a non-empty list."}), 400

    subject = str(payload.get("subject") or answers[0].get("subject") or "General Studies")[:120]
    unit = str(payload.get("unit") or "All Units")[:160]
    topic = str(payload.get("topic") or "All Topics")[:160]

    correct_count = 0
    topic_stats: dict[tuple[str, str, str], list[int]] = {}
    review = []

    for item in answers:
        selected = item.get("selected_index")
        correct = item.get("correct_index")
        is_right = (selected is not None) and (selected == correct)
        if is_right:
            correct_count += 1

        q_subj = str(item.get("subject") or subject)[:120]
        q_unit = str(item.get("unit") or unit)[:160]
        q_topic = str(item.get("topic") or topic)[:160]

        key = (q_subj, q_unit, q_topic)
        topic_stats.setdefault(key, [0, 0])
        topic_stats[key][0] += 1 if is_right else 0
        topic_stats[key][1] += 1

        review.append({
            "question": item.get("question", ""),
            "is_correct": is_right,
            "selected_index": selected,
            "correct_index": correct,
            "topic": q_topic,
            "explanation": item.get("explanation", ""),
        })

    total_q = len(answers)
    pct = round((correct_count / total_q) * 100.0, 1)

    attempt = QuizAttempt(
        subject=subject,
        unit=unit,
        topic=topic,
        score=correct_count,
        total_questions=total_q,
        percentage=pct,
    )
    db.session.add(attempt)

    # Update cumulative per-topic mastery
    now = datetime.now(timezone.utc)
    for (q_subj, q_unit, q_topic), (c_num, t_num) in topic_stats.items():
        row = TopicMastery.query.filter_by(subject=q_subj, topic=q_topic).first()
        if not row:
            row = TopicMastery(
                subject=q_subj,
                unit=q_unit,
                topic=q_topic,
                attempts=1,
                correct_answers=c_num,
                total_questions=t_num,
                mastery_pct=round((c_num / t_num) * 100.0, 1),
                updated_at=now,
            )
            db.session.add(row)
        else:
            row.attempts += 1
            row.correct_answers += c_num
            row.total_questions += t_num
            row.mastery_pct = round((row.correct_answers / row.total_questions) * 100.0, 1)
            row.updated_at = now

    db.session.commit()

    weak_in_quiz = [
        t_name for (_, _, t_name), (c_num, t_num) in topic_stats.items() if (c_num / t_num) < 0.7
    ]

    return jsonify({
        "attempt_id": attempt.id,
        "score": correct_count,
        "total_questions": total_q,
        "percentage": pct,
        "weak_topics": weak_in_quiz,
        "review": review,
    })


# ---------- Flashcards ----------
@app.route("/api/flashcards/generate", methods=["POST"])
def api_flashcards_generate():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    try:
        num_cards = int(payload.get("num_cards", 6))
    except (TypeError, ValueError):
        num_cards = 6
    num_cards = max(1, min(num_cards, 20))

    with rag_lock:
        result = study_gen.generate_flashcards(
            subject=_clean_filter(payload.get("subject")),
            unit=_clean_filter(payload.get("unit")),
            topic=_clean_filter(payload.get("topic")),
            num_cards=num_cards,
        )

    saved_cards = []
    for c in result.get("flashcards", []):
        existing = SavedFlashcard.query.filter_by(front=c["front"], topic=c["topic"]).first()
        if existing:
            saved_cards.append(existing.to_dict())
        else:
            card = SavedFlashcard(
                subject=c["subject"],
                unit=c["unit"],
                topic=c["topic"],
                front=c["front"],
                back=c["back"],
                mastered=False,
            )
            db.session.add(card)
            db.session.flush()
            saved_cards.append(card.to_dict())
    db.session.commit()

    return jsonify({"flashcards": saved_cards, "provider": result.get("provider", "offline_rag")})


@app.route("/api/flashcards", methods=["GET"])
def api_flashcards_list():
    cards = SavedFlashcard.query.order_by(SavedFlashcard.id.desc()).limit(50).all()
    return jsonify({"count": len(cards), "flashcards": [c.to_dict() for c in cards]})


@app.route("/api/flashcards/<int:card_id>/toggle", methods=["POST"])
def api_flashcard_toggle(card_id: int):
    card = db.session.get(SavedFlashcard, card_id)
    if not card:
        return jsonify({"error": "Flashcard not found."}), 404
    card.mastered = not card.mastered
    db.session.commit()
    return jsonify(card.to_dict())


# ---------- Progress Analytics & Personalized Recommendations ----------
@app.route("/api/analytics", methods=["GET"])
def api_analytics():
    attempts = QuizAttempt.query.order_by(QuizAttempt.id.asc()).all()
    mastery_rows = TopicMastery.query.order_by(TopicMastery.mastery_pct.asc()).all()
    total_cards = SavedFlashcard.query.count()
    mastered_cards = SavedFlashcard.query.filter_by(mastered=True).count()

    avg_score = round(sum(a.percentage for a in attempts) / len(attempts), 1) if attempts else 0.0
    weak_topics = [m.to_dict() for m in mastery_rows if m.mastery_pct < 70.0]
    strong_topics = [m.to_dict() for m in mastery_rows if m.mastery_pct >= 80.0]

    recommendations = []
    for wt in weak_topics[:5]:
        recommendations.append({
            "priority": "High",
            "subject": wt["subject"],
            "unit": wt["unit"],
            "topic": wt["topic"],
            "mastery_pct": wt["mastery_pct"],
            "action": f"Review simplified summary & flashcards for '{wt['topic']}', then retake a 5-question quiz to push mastery above 75%.",
        })

    if not recommendations:
        recommendations.append({
            "priority": "Info",
            "subject": "All Subjects",
            "unit": "All Units",
            "topic": "Next Milestone",
            "mastery_pct": avg_score,
            "action": "Take a topic-wise quiz in Practice Arena so AdaptLearn can benchmark your strengths and pinpoint weak topics.",
        })

    return jsonify({
        "documents_count": StudyDocument.query.count(),
        "indexed_chunks": len(vector_store.chunks),
        "quizzes_taken": len(attempts),
        "average_score": avg_score,
        "flashcards_total": total_cards,
        "flashcards_mastered": mastered_cards,
        "quiz_trend": [a.to_dict() for a in attempts[-15:]],
        "topic_mastery": [m.to_dict() for m in mastery_rows],
        "weak_topics": weak_topics,
        "strong_topics": strong_topics,
        "recommendations": recommendations,
    })


if __name__ == "__main__":
    print("Starting AdaptLearn RAG server at http://127.0.0.1:5000 ...")
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)