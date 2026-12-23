import random
import re
from typing import Any

from rag_engine.llm_provider import LLMProvider
from rag_engine.vector_store import HybridVectorStore

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "using", "when", "where",
    "which", "their", "there", "these", "those", "have", "been", "being", "such", "also",
    "than", "then", "them", "they", "only", "both", "each", "more", "most", "other", "over",
    "into", "onto", "upon", "about", "between", "through", "during", "without", "within",
    "while", "under", "above", "below", "because", "called", "known", "used", "makes", "make",
}


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip()) if len(s.strip()) >= 20]


def _format_context_block(chunks: list[dict[str, Any]]) -> str:
    lines = []
    for idx, ch in enumerate(chunks, start=1):
        lines.append(
            f"[Source {idx} | {ch['subject']} > {ch['unit']} > {ch['topic']}]\n{ch['text']}"
        )
    return "\n\n".join(lines)


def _extract_key_terms(text: str, limit: int = 8) -> list[str]:
    # Prefer capitalized multi-word technical phrases and acronyms (e.g., "Breadth-First Search", "ACID", "BCNF")
    candidates = re.findall(r"\b(?:[A-Z][a-zA-Z0-9+*-]*(?:\s+[A-Z][a-zA-Z0-9+*-]*){0,3}|[A-Z]{2,6})\b", text)
    seen = []
    for c in candidates:
        term = c.strip(".,:;()[]")
        if len(term) < 2 or term.lower() in STOPWORDS:
            continue
        if term.lower() not in {s.lower() for s in seen}:
            seen.append(term)
    return seen[:limit]


class StudyGenerator:
    """Curriculum-aware RAG tutor, summarizer, MCQ quiz builder, and flashcard generator."""

    def __init__(self, store: HybridVectorStore, llm: LLMProvider):
        self.store = store
        self.llm = llm

    def answer_doubt(
        self,
        question: str,
        subject: str | None = None,
        unit: str | None = None,
        topic: str | None = None,
        mode: str = "simple",
        top_k: int = 4,
    ) -> dict[str, Any]:
        mode = mode.lower().strip()
        if mode not in {"simple", "exam", "deep"}:
            mode = "simple"

        hits = self.store.search(question, top_k=top_k, subject=subject, unit=unit, topic=topic)
        if not hits:
            return {
                "answer": (
                    "I could not find relevant content for this question in the currently selected study materials. "
                    "Try switching Subject/Unit to 'All' or uploading notes covering this topic."
                ),
                "mode": mode,
                "provider": "offline_rag",
                "citations": [],
                "grounded": False,
            }

        context_block = _format_context_block(hits)
        style_guide = {
            "simple": "Explain in simple, beginner-friendly language with a quick real-world analogy and bullet takeaways.",
            "exam": "Write a structured university exam answer with a crisp definition, key bullet points, complexity/properties, and a short example.",
            "deep": "Provide a deep technical breakdown comparing trade-offs, edge cases, and underlying mechanics strictly using the provided notes.",
        }[mode]

        prompt = (
            f"Student Question: {question}\n\n"
            f"Curriculum Context (answer ONLY from these notes and cite [Source 1], [Source 2], etc.):\n"
            f"{context_block}\n\n"
            f"Instruction: {style_guide} If the notes do not fully answer part of the question, state what is missing."
        )

        llm_answer, provider = self.llm.generate_text(prompt, temperature=0.25)

        if not llm_answer:
            llm_answer = self._offline_grounded_answer(question, hits, mode)
            provider = "offline_rag"

        citations = [
            {
                "source_num": idx,
                "subject": ch["subject"],
                "unit": ch["unit"],
                "topic": ch["topic"],
                "source_file": ch["source_file"],
                "score": ch["score"],
                "excerpt": ch["text"][:220] + ("..." if len(ch["text"]) > 220 else ""),
            }
            for idx, ch in enumerate(hits, start=1)
        ]

        return {
            "answer": llm_answer,
            "mode": mode,
            "provider": provider,
            "citations": citations,
            "grounded": True,
        }

    def _offline_grounded_answer(self, question: str, hits: list[dict[str, Any]], mode: str) -> str:
        q_words = {w.lower() for w in re.findall(r"[a-zA-Z0-9+*]{3,}", question) if w.lower() not in STOPWORDS}
        scored_sents: list[tuple[float, str, int, str]] = []

        for idx, ch in enumerate(hits, start=1):
            for sent in _split_sentences(ch["text"]):
                s_words = {w.lower() for w in re.findall(r"[a-zA-Z0-9+*]{3,}", sent)}
                overlap = len(q_words & s_words)
                score = overlap * 2.0 + ch["score"]
                scored_sents.append((score, sent, idx, ch["topic"]))

        scored_sents.sort(key=lambda x: x[0], reverse=True)
        picked = []
        seen_text = set()
        for _, sent, idx, topic in scored_sents:
            if sent not in seen_text:
                seen_text.add(sent)
                picked.append((sent, idx, topic))
            if len(picked) >= (3 if mode == "simple" else 5):
                break

        top_topic = hits[0]["topic"]
        key_terms = _extract_key_terms(" ".join(h["text"] for h in hits[:2]), limit=5)

        if mode == "simple":
            lines = [f"**Simple Explanation — {top_topic}**", ""]
            for sent, idx, _ in picked:
                lines.append(f"- {sent} [Source {idx}]")
            if key_terms:
                lines.append(f"\n**Key Terms to Remember:** {', '.join(key_terms)}")
            return "\n".join(lines)

        if mode == "exam":
            lines = [f"**Exam-Ready Answer — {top_topic}**", ""]
            lines.append(f"**Core Concept:** {picked[0][0]} [Source {picked[0][1]}]")
            if len(picked) > 1:
                lines.append("\n**Key Points:**")
                for sent, idx, _ in picked[1:]:
                    lines.append(f"- {sent} [Source {idx}]")
            if key_terms:
                lines.append(f"\n**Important Keywords for Full Marks:** {', '.join(key_terms)}")
            return "\n".join(lines)

        lines = [f"**Detailed Curriculum Breakdown — {top_topic}**", ""]
        for sent, idx, topic in picked:
            lines.append(f"- **({topic})** {sent} [Source {idx}]")
        return "\n".join(lines)

    def _collect_filtered_chunks(
        self, subject: str | None = None, unit: str | None = None, topic: str | None = None
    ) -> list[dict[str, Any]]:
        matched = []
        for ch in self.store.chunks:
            if subject and ch["subject"].lower() != subject.strip().lower():
                continue
            if unit and ch["unit"].lower() != unit.strip().lower():
                continue
            if topic and ch["topic"].lower() != topic.strip().lower():
                continue
            matched.append(ch)
        return matched

    def summarize_curriculum(
        self, subject: str | None = None, unit: str | None = None, topic: str | None = None
    ) -> dict[str, Any]:
        chunks = self._collect_filtered_chunks(subject, unit, topic)
        if not chunks:
            return {"summary": "No study chunks found for the selected filter.", "key_terms": [], "provider": "offline_rag"}

        context = _format_context_block(chunks[:10])
        prompt = (
            "Create a concise, structured study revision summary from the curriculum notes below. "
            "Include: (1) 2-line overview, (2) bullet points per topic, and (3) a quick 'Exam Revision Checklist'.\n\n"
            f"{context}"
        )
        llm_summary, provider = self.llm.generate_text(prompt, temperature=0.2)
        all_text = " ".join(c["text"] for c in chunks)
        key_terms = _extract_key_terms(all_text, limit=10)

        if not llm_summary:
            lines = [f"### Revision Summary ({subject or 'All Subjects'}{' — ' + unit if unit else ''})", ""]
            by_topic: dict[str, list[str]] = {}
            for ch in chunks:
                by_topic.setdefault(ch["topic"], []).extend(_split_sentences(ch["text"]))
            for t_name, sents in by_topic.items():
                lines.append(f"**{t_name}**")
                for s in sents[:2]:
                    lines.append(f"- {s}")
                lines.append("")
            llm_summary = "\n".join(lines).strip()
            provider = "offline_rag"

        return {
            "summary": llm_summary,
            "key_terms": key_terms,
            "topics_covered": sorted({c["topic"] for c in chunks}),
            "chunk_count": len(chunks),
            "provider": provider,
        }

    def generate_quiz(
        self,
        subject: str | None = None,
        unit: str | None = None,
        topic: str | None = None,
        num_questions: int = 5,
    ) -> dict[str, Any]:
        num_questions = max(1, min(int(num_questions), 15))
        chunks = self._collect_filtered_chunks(subject, unit, topic)
        if not chunks:
            return {"questions": [], "provider": "offline_rag", "error": "No notes found for selected filter."}

        context = _format_context_block(chunks[:10])
        prompt = (
            f"Generate exactly {num_questions} high-quality multiple-choice questions strictly from these study notes.\n"
            "Return ONLY a JSON array of objects with keys:\n"
            '  "question" (string), "options" (array of 4 strings), "correct_index" (integer 0-3), '
            '"explanation" (short string), "topic" (exact topic name from the source header), "unit" (unit name).\n\n'
            f"{context}"
        )

        llm_items, provider = self.llm.generate_json(prompt, temperature=0.3)
        valid_questions = []
        if isinstance(llm_items, list):
            for item in llm_items:
                if (
                    isinstance(item, dict)
                    and item.get("question")
                    and isinstance(item.get("options"), list)
                    and len(item["options"]) == 4
                    and isinstance(item.get("correct_index"), int)
                    and 0 <= item["correct_index"] <= 3
                ):
                    valid_questions.append({
                        "question": str(item["question"]).strip(),
                        "options": [str(o).strip() for o in item["options"]],
                        "correct_index": item["correct_index"],
                        "explanation": str(item.get("explanation", "Refer to the uploaded study notes.")).strip(),
                        "topic": str(item.get("topic") or chunks[0]["topic"]).strip(),
                        "unit": str(item.get("unit") or chunks[0]["unit"]).strip(),
                        "subject": chunks[0]["subject"],
                    })

        if len(valid_questions) >= min(num_questions, 2):
            return {"questions": valid_questions[:num_questions], "provider": provider}

        # Deterministic offline MCQ builder (definition-based + concept-matching with cross-topic distractors)
        offline_qs = self._offline_generate_mcqs(chunks, num_questions)
        return {"questions": offline_qs, "provider": "offline_rag"}

    def _offline_generate_mcqs(self, chunks: list[dict[str, Any]], num_questions: int) -> list[dict[str, Any]]:
        rng = random.Random(42 + len(chunks))

        # Collect factual sentences with clear "X is/are/uses/ensures/occurs..." structure
        fact_pool: list[dict[str, Any]] = []
        all_subjects_terms: list[str] = []

        def_re = re.compile(
            r"^([A-Z][A-Za-z0-9\s+*\-()]{2,55}?)\s+(is|are|uses|ensures|prevents|combines|evaluates|expands|occurs|guarantees|strengthens|removes|requires|selects|separates|trains|works|enhances|accelerates)\s+(.+)$"
        )

        for ch in chunks:
            for sent in _split_sentences(ch["text"]):
                m = def_re.match(sent)
                if m:
                    concept = re.sub(r"^(The|A|An|In a relational database,\s*a)\s+", "", m.group(1), flags=re.IGNORECASE).strip()
                    verb = m.group(2)
                    predicate = m.group(3).rstrip(".")
                    if 2 <= len(concept) <= 48 and len(predicate) >= 25:
                        fact_pool.append({
                            "concept": concept,
                            "verb": verb,
                            "predicate": predicate,
                            "sentence": sent,
                            "topic": ch["topic"],
                            "unit": ch["unit"],
                            "subject": ch["subject"],
                        })
                        if concept not in all_subjects_terms:
                            all_subjects_terms.append(concept)

        # Supplement distractor pool from the whole store if filtered scope is narrow
        for ch in self.store.chunks:
            for term in _extract_key_terms(ch["text"], limit=4):
                if term not in all_subjects_terms and len(term) <= 45:
                    all_subjects_terms.append(term)

        fallback_distractors = [
            "Linear Hashing", "Greedy Heuristic", "Random Sampling", "Normalization Form",
            "Stack Overflow", "Batch Processing", "Static Routing", "Gradient Clipping",
        ]
        for fd in fallback_distractors:
            if fd not in all_subjects_terms:
                all_subjects_terms.append(fd)

        questions = []
        used_concepts = set()

        for fact in fact_pool:
            if len(questions) >= num_questions:
                break
            c_lower = fact["concept"].lower()
            if c_lower in used_concepts:
                continue
            used_concepts.add(c_lower)

            distractors = [
                t for t in all_subjects_terms
                if t.lower() != c_lower and c_lower not in t.lower() and t.lower() not in c_lower
            ]
            rng.shuffle(distractors)
            options = [fact["concept"]] + distractors[:3]
            rng.shuffle(options)
            correct_idx = options.index(fact["concept"])

            q_text = f"In '{fact['topic']}', which concept {fact['verb']} {fact['predicate']}?"
            questions.append({
                "question": q_text,
                "options": options,
                "correct_index": correct_idx,
                "explanation": f"From study notes ({fact['unit']} — {fact['topic']}): {fact['sentence']}",
                "topic": fact["topic"],
                "unit": fact["unit"],
                "subject": fact["subject"],
            })

        # Fallback if a very short custom file has fewer definition sentences
        if len(questions) < num_questions:
            for ch in chunks:
                if len(questions) >= num_questions:
                    break
                sents = _split_sentences(ch["text"])
                if not sents:
                    continue
                other_topics = [c["topic"] for c in self.store.chunks if c["topic"] != ch["topic"]]
                other_topics = list(dict.fromkeys(other_topics))
                while len(other_topics) < 3:
                    other_topics.append(f"General Topic {len(other_topics) + 1}")
                rng.shuffle(other_topics)
                options = [ch["topic"]] + other_topics[:3]
                rng.shuffle(options)
                questions.append({
                    "question": f'Which syllabus topic best explains this statement: "{sents[0]}"',
                    "options": options,
                    "correct_index": options.index(ch["topic"]),
                    "explanation": f"This concept belongs to {ch['unit']} > {ch['topic']}.",
                    "topic": ch["topic"],
                    "unit": ch["unit"],
                    "subject": ch["subject"],
                })

        return questions[:num_questions]

    def generate_flashcards(
        self,
        subject: str | None = None,
        unit: str | None = None,
        topic: str | None = None,
        num_cards: int = 6,
    ) -> dict[str, Any]:
        num_cards = max(1, min(int(num_cards), 20))
        chunks = self._collect_filtered_chunks(subject, unit, topic)
        if not chunks:
            return {"flashcards": [], "provider": "offline_rag"}

        context = _format_context_block(chunks[:10])
        prompt = (
            f"Create {num_cards} concise study flashcards from these curriculum notes.\n"
            'Return ONLY a JSON array of objects with keys: "front" (short question or concept prompt), '
            '"back" (crisp 1-3 sentence answer), "topic", "unit".\n\n'
            f"{context}"
        )
        llm_cards, provider = self.llm.generate_json(prompt, temperature=0.25)
        valid_cards = []
        if isinstance(llm_cards, list):
            for c in llm_cards:
                if isinstance(c, dict) and c.get("front") and c.get("back"):
                    valid_cards.append({
                        "front": str(c["front"]).strip(),
                        "back": str(c["back"]).strip(),
                        "topic": str(c.get("topic") or chunks[0]["topic"]).strip(),
                        "unit": str(c.get("unit") or chunks[0]["unit"]).strip(),
                        "subject": chunks[0]["subject"],
                    })

        if len(valid_cards) >= min(num_cards, 2):
            return {"flashcards": valid_cards[:num_cards], "provider": provider}

        # Offline flashcard builder from topic headings & key concept sentences
        cards = []
        def_re = re.compile(r"^([A-Z][A-Za-z0-9\s+*\-()]{2,55}?)\s+(is|are|uses|ensures|occurs|combines|guarantees)\s+(.+)$")
        for ch in chunks:
            sents = _split_sentences(ch["text"])
            matched_card = False
            for s in sents:
                m = def_re.match(s)
                if m:
                    concept = re.sub(r"^(The|A|An)\s+", "", m.group(1), flags=re.IGNORECASE).strip()
                    cards.append({
                        "front": f"What is {concept}?",
                        "back": s,
                        "topic": ch["topic"],
                        "unit": ch["unit"],
                        "subject": ch["subject"],
                    })
                    matched_card = True
                    if len(cards) >= num_cards:
                        break
            if not matched_card and sents and len(cards) < num_cards:
                cards.append({
                    "front": f"Summarize key concept: {ch['topic']}",
                    "back": " ".join(sents[:2]),
                    "topic": ch["topic"],
                    "unit": ch["unit"],
                    "subject": ch["subject"],
                })
            if len(cards) >= num_cards:
                break

        return {"flashcards": cards[:num_cards], "provider": "offline_rag"}


if __name__ == "__main__":
    store = HybridVectorStore()
    llm = LLMProvider()
    gen = StudyGenerator(store, llm)

    print("LLM Status:", llm.get_status())

    qa = gen.answer_doubt("Explain A* search and when it is optimal.", subject="Artificial Intelligence & ML", mode="exam")
    print(f"\n--- RAG Q&A (provider={qa['provider']}) ---\n{qa['answer']}")

    quiz = gen.generate_quiz(subject="Database Management Systems", num_questions=3)
    print(f"\n--- Auto-Generated MCQs (provider={quiz['provider']}) ---")
    for i, q in enumerate(quiz["questions"], 1):
        print(f"Q{i}. {q['question']}")
        for idx, opt in enumerate(q["options"]):
            mark = " [CORRECT]" if idx == q["correct_index"] else ""
            print(f"   {chr(65+idx)}) {opt}{mark}")

    cards = gen.generate_flashcards(subject="Artificial Intelligence & ML", num_cards=3)
    print(f"\n--- Auto-Generated Flashcards (provider={cards['provider']}) ---")
    for i, c in enumerate(cards["flashcards"], 1):
        print(f"Card {i} Front: {c['front']}\n       Back : {c['back']}")