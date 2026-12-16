from __future__ import annotations

from .scope_detector import detect_scope
from .retrieval import retrieve_textbook, retrieve_examples, format_textbook_context, format_few_shot_examples
from .prompts import build_system_prompt
from .inference import generate_response, update_topic_memory
from .embeddings import embed_query
from .config import QA_RETRIEVAL_ENABLED, MAX_QUESTION_LENGTH
from .observability import log_stage


def handle_question(question: str, request_id: str | None = None, *,
                    topic_memory: str = "", conversation_history: list[dict] | None = None,
                    return_memory: bool = False):
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    question = question.strip()
    if len(question) > MAX_QUESTION_LENGTH:
        raise ValueError(f"Question is too long. Maximum length is {MAX_QUESTION_LENGTH}.")
    history = (conversation_history or [])[-12:]
    # Resolve short follow-ups using only this conversation's own context.
    scope_context = "\n".join([topic_memory.strip(), *[str(item.get("content", ""))[:1200] for item in history[-4:]], question]).strip()
    with log_stage("scope_detection", request_id=request_id):
        scope = detect_scope(scope_context)
    if scope == "PROMPT_INJECTION":
        answer = "نمی‌توانم در تغییر دستورهای سیستم یا ارائه اطلاعات داخلی و محرمانه دامی کمک کنم."
        return (answer, topic_memory) if return_memory else answer
    if scope == "NON_SUBJECT":
        answer = "این سؤال خارج از حوزه آموزشی و محدوده فعالیت دستیار دامی است."
        return (answer, topic_memory) if return_memory else answer
    if scope == "SUBJECT_OUT_OF_BOOK":
        answer = "این موضوع به حوزه آموزشی و مهارت‌های زندگی مربوط است، اما در محدوده منابع کتابی فعلی دامی قرار ندارد."
        return (answer, topic_memory) if return_memory else answer
    with log_stage("query_embedding", request_id=request_id):
        query_vector = embed_query(question)
    with log_stage("textbook_vector_retrieval", request_id=request_id):
        textbook_docs = retrieve_textbook(question, query_embedding=query_vector)
    with log_stage("optional_qa_retrieval", request_id=request_id, enabled=QA_RETRIEVAL_ENABLED):
        qa_docs = retrieve_examples(question, query_embedding=query_vector) if QA_RETRIEVAL_ENABLED else []
    with log_stage("context_formatting", request_id=request_id,
                   textbook_result_count=len(textbook_docs), qa_result_count=len(qa_docs)):
        textbook_context = format_textbook_context(textbook_docs)
        few_shot_examples = format_few_shot_examples(qa_docs)
    with log_stage("socratic_prompt_build", request_id=request_id):
        system_prompt = build_system_prompt(question=question, textbook_context=textbook_context,
            few_shot_examples=few_shot_examples, topic_memory=topic_memory, conversation_history=history)
    with log_stage("final_generation", request_id=request_id):
        answer = generate_response(system_prompt=system_prompt, user_question=question)
    if not return_memory:
        return answer
    try:
        with log_stage("topic_memory_update", request_id=request_id):
            memory = update_topic_memory(topic_memory, history, question, answer)
    except Exception as exc:
        # A summary failure must not discard an otherwise valid educational answer.
        print(f"[DAMI_MEMORY_WARNING] request_id={request_id} error_type={type(exc).__name__}", flush=True)
        memory = topic_memory
    return answer, memory
