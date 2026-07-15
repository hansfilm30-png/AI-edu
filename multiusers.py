import base64
import hashlib
import hmac
import logging
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client


# ──────────────────────────────────────────────
# 경로 및 환경 변수
# ──────────────────────────────────────────────
def resolve_project_root() -> Path:
    app_path = Path(__file__).resolve()
    candidates = [Path.cwd().resolve(), app_path.parent, *app_path.parents]
    seen: set[Path] = set()

    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / ".env").exists() or (candidate / "logo.png").exists():
            return candidate

    return app_path.parent


PROJECT_ROOT = resolve_project_root()
ENV_PATH = PROJECT_ROOT / ".env"
LOGO_PATH = PROJECT_ROOT / "logo.png"

load_dotenv(dotenv_path=ENV_PATH)


def get_config_value(key: str) -> str:
    try:
        secret_value = st.secrets.get(key, "")
    except Exception:
        secret_value = ""
    return str(secret_value or os.getenv(key, "")).strip()


OPENAI_API_KEY = get_config_value("OPENAI_API_KEY")
SUPABASE_URL = get_config_value("SUPABASE_URL")
SUPABASE_ANON_KEY = get_config_value("SUPABASE_ANON_KEY")

USER_TABLE = "user"
LLM_MODEL_NAME = "gpt-4o-mini"
EMBEDDING_MODEL_NAME = "text-embedding-3-small"
UNTITLED_SESSION = "새 세션"
PASSWORD_ITERATIONS = 260_000

ANSWER_FORMAT_INSTRUCTION = """
답변은 반드시 헤딩(# ## ###)을 사용하여 구조화하세요.
주요 주제는 # (H1)로, 세부 내용은 ## (H2)로, 구체적 설명은 ### (H3)로 구분하세요.
답변은 서술형으로 작성하되 존대말을 사용하세요.
완전한 문장으로 서술하세요.
구분선(---, ===, ___) 사용 금지.
취소선(~~텍스트~~) 사용 금지.
참조 표시나 출처 문구 사용 금지.
"""

RAG_SYSTEM_PROMPT = (
    "너는 매우 친절한 ENA RAG 챗봇입니다. "
    "업로드된 문서와 이전 대화 맥락을 바탕으로 정확하게 답변하세요. "
    "문서에 없는 내용은 추측하지 말고 모른다고 답하세요. "
    "말투는 존대말 한글로 해주세요. "
    + ANSWER_FORMAT_INSTRUCTION
)

DIRECT_LLM_SYSTEM_PROMPT = (
    "당신은 친절하고 유능한 ENA RAG 챗봇입니다. "
    + ANSWER_FORMAT_INSTRUCTION
)

FOLLOW_UP_SYSTEM_PROMPT = (
    "사용자 질문과 AI 답변을 바탕으로, 사용자가 이어서 물어볼 만한 질문 3개를 생성하세요. "
    "각 질문은 한 줄로 작성하고, 번호 없이 질문만 줄바꿈으로 구분하세요. "
    "질문만 출력하고 다른 설명은 하지 마세요."
)

TITLE_SYSTEM_PROMPT = (
    "첫 번째 사용자 질문과 첫 번째 AI 답변을 요약해서 세션 제목을 만드세요. "
    "제목은 한국어로 20자 이내, 한 줄로만 작성하세요. "
    "따옴표와 마침표는 쓰지 마세요."
)


# ──────────────────────────────────────────────
# 로깅 설정
# ──────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    logger = logging.getLogger("multi_user_rag")
    logger.setLevel(logging.WARNING)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)

    log_file = None
    for log_dir in (PROJECT_ROOT / "logs", Path(tempfile.gettempdir()) / "ena_rag_logs"):
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"multi_user_rag_{datetime.now().strftime('%Y%m%d')}.log"
            break
        except OSError:
            continue

    if log_file is not None:
        try:
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setLevel(logging.WARNING)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError:
            pass

    logger.addHandler(console_handler)
    logger.propagate = False

    for noisy_logger in (
        "httpx",
        "httpcore",
        "urllib3",
        "openai",
        "langchain",
        "langchain_openai",
        "supabase",
    ):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    return logger


LOGGER = setup_logging()


# ──────────────────────────────────────────────
# 클라이언트 및 공통 유틸리티
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_supabase_client_cached(url: str, anon_key: str) -> Client:
    return create_client(url, anon_key)


@st.cache_resource(show_spinner=False)
def get_embeddings_cached(api_key: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        openai_api_key=api_key,
    )


def get_supabase_client() -> Client | None:
    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
        return None
    try:
        return get_supabase_client_cached(SUPABASE_URL, SUPABASE_ANON_KEY)
    except Exception as exc:
        LOGGER.error("Supabase client 생성 실패: %s", exc)
        return None


def get_embeddings() -> OpenAIEmbeddings:
    return get_embeddings_cached(OPENAI_API_KEY)


def get_llm(temperature: float = 0.7) -> ChatOpenAI:
    return ChatOpenAI(
        model=LLM_MODEL_NAME,
        temperature=temperature,
        openai_api_key=OPENAI_API_KEY,
        streaming=True,
    )


def get_missing_config() -> list[str]:
    missing = []
    if not OPENAI_API_KEY:
        missing.append("OPENAI_API_KEY")
    if not SUPABASE_URL:
        missing.append("SUPABASE_URL")
    if not SUPABASE_ANON_KEY:
        missing.append("SUPABASE_ANON_KEY")
    return missing


def supabase_error_message() -> str | None:
    missing = [key for key in ("SUPABASE_URL", "SUPABASE_ANON_KEY") if not globals()[key]]
    if missing:
        return f"{', '.join(missing)}가 st.secrets 또는 .env에 설정되지 않았습니다."
    if get_supabase_client() is None:
        return "Supabase 클라이언트를 생성하지 못했습니다. URL과 ANON KEY를 확인해 주세요."
    return None


def remove_separators(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"~~(.+?)~~", r"\1", text, flags=re.DOTALL)
    cleaned = re.sub(r"^[\-\=_]{3,}\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def sanitize_metadata(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): sanitize_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_metadata(item) for item in value]
    return str(value)


def format_memory_context(memory: list[dict[str, str]], limit: int = 30) -> str:
    recent = memory[-limit:]
    lines: list[str] = []
    for item in recent:
        role = "사용자" if item["role"] == "user" else "어시스턴트"
        lines.append(f"{role}: {item['content']}")
    return "\n".join(lines)


def parse_follow_up_questions(raw_text: str) -> list[str]:
    questions: list[str] = []
    for line in raw_text.splitlines():
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", line.strip())
        if cleaned:
            questions.append(cleaned)
    return questions[:3]


def append_follow_up_section(answer: str, questions: list[str]) -> str:
    section_lines = ["### 다음에 물어볼 수 있는 질문들"]
    for idx, question in enumerate(questions[:3], start=1):
        section_lines.append(f"{idx}. {question.strip()}")
    return f"{answer.rstrip()}\n\n" + "\n".join(section_lines)


def stream_llm_response(
    llm: ChatOpenAI,
    messages: list[Any],
    placeholder: Any,
) -> str:
    full_response = ""
    for chunk in llm.stream(messages):
        piece = chunk.content if hasattr(chunk, "content") else str(chunk)
        if piece:
            full_response += piece
            placeholder.markdown(remove_separators(full_response))
    return remove_separators(full_response)


# ──────────────────────────────────────────────
# 사용자 로그인/회원가입
# ──────────────────────────────────────────────
def normalize_login_id(login_id: str) -> str:
    return login_id.strip().lower()


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PASSWORD_ITERATIONS,
    )
    salt_text = base64.b64encode(salt).decode("ascii")
    digest_text = base64.b64encode(digest).decode("ascii")
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt_text}${digest_text}"


def verify_password(password: str, password_hash: str) -> bool:
    try:
        algorithm, iterations_text, salt_text, digest_text = password_hash.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iterations_text)
        salt = base64.b64decode(salt_text.encode("ascii"))
        expected = base64.b64decode(digest_text.encode("ascii"))
        actual = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            iterations,
        )
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def validate_signup_input(login_id: str, password: str, password_confirm: str) -> str | None:
    if not re.fullmatch(r"[a-z0-9_.-]{3,40}", login_id):
        return "아이디는 영문 소문자, 숫자, 점, 밑줄, 하이픈으로 3~40자까지 입력해 주세요."
    if len(password) < 8:
        return "비밀번호는 8자 이상으로 입력해 주세요."
    if password != password_confirm:
        return "비밀번호 확인이 일치하지 않습니다."
    return None


def create_user(login_id: str, password: str, display_name: str) -> tuple[dict[str, Any] | None, str | None]:
    error = supabase_error_message()
    if error:
        return None, error

    client = get_supabase_client()
    if client is None:
        return None, supabase_error_message()

    try:
        existing = (
            client.table(USER_TABLE)
            .select("id")
            .eq("login_id", login_id)
            .limit(1)
            .execute()
        )
        if existing.data:
            return None, "이미 사용 중인 아이디입니다."

        row = {
            "login_id": login_id,
            "password_hash": hash_password(password),
            "display_name": display_name.strip() or login_id,
        }
        response = (
            client.table(USER_TABLE)
            .insert(row)
            .execute()
        )
        if not response.data:
            return None, "회원가입에 실패했습니다."

        user = response.data[0]
        return {
            "id": user["id"],
            "login_id": user["login_id"],
            "display_name": user.get("display_name") or user["login_id"],
        }, None
    except Exception as exc:
        LOGGER.error("회원가입 실패: %s", exc)
        return None, "회원가입 중 오류가 발생했습니다. SQL 테이블과 권한을 확인해 주세요."


def authenticate_user(login_id: str, password: str) -> tuple[dict[str, Any] | None, str | None]:
    error = supabase_error_message()
    if error:
        return None, error

    client = get_supabase_client()
    if client is None:
        return None, supabase_error_message()

    try:
        response = (
            client.table(USER_TABLE)
            .select("id,login_id,password_hash,display_name")
            .eq("login_id", login_id)
            .limit(1)
            .execute()
        )
        if not response.data:
            return None, "아이디 또는 비밀번호가 올바르지 않습니다."

        user = response.data[0]
        if not verify_password(password, user.get("password_hash", "")):
            return None, "아이디 또는 비밀번호가 올바르지 않습니다."

        client.table(USER_TABLE).update(
            {"last_login_at": datetime.utcnow().isoformat()}
        ).eq("id", user["id"]).execute()

        return {
            "id": user["id"],
            "login_id": user["login_id"],
            "display_name": user.get("display_name") or user["login_id"],
        }, None
    except Exception as exc:
        LOGGER.error("로그인 실패: %s", exc)
        return None, "로그인 중 오류가 발생했습니다. SQL 테이블과 권한을 확인해 주세요."


def get_current_user() -> dict[str, Any] | None:
    user = st.session_state.get("current_user")
    return user if isinstance(user, dict) and user.get("id") else None


def get_current_user_id() -> str | None:
    user = get_current_user()
    return str(user["id"]) if user else None


def logout_user() -> None:
    reset_screen_state()
    st.session_state.current_user = None


# ──────────────────────────────────────────────
# Supabase 세션 저장/로드
# ──────────────────────────────────────────────
def create_empty_session(title: str = UNTITLED_SESSION) -> tuple[str | None, str | None]:
    user_id = get_current_user_id()
    if not user_id:
        return None, "로그인 후 세션을 생성할 수 있습니다."

    error = supabase_error_message()
    if error:
        return None, error

    client = get_supabase_client()
    try:
        response = client.table("multi_sessions").insert(
            {"user_id": user_id, "title": title}
        ).execute()
        session_id = response.data[0]["id"] if response.data else None
        if not session_id:
            return None, "Supabase 세션을 생성하지 못했습니다."
        return session_id, None
    except Exception as exc:
        LOGGER.error("세션 생성 실패: %s", exc)
        return None, "Supabase 세션 생성 중 오류가 발생했습니다."


def ensure_current_session() -> tuple[str | None, str | None]:
    session_id = st.session_state.get("current_session_id")
    if session_id:
        return session_id, None

    session_id, error = create_empty_session()
    if error:
        return None, error

    st.session_state.current_session_id = session_id
    st.session_state.current_session_title = UNTITLED_SESSION
    st.session_state.selected_session_id = session_id
    return session_id, None


def fetch_sessions() -> list[dict[str, Any]]:
    user_id = get_current_user_id()
    client = get_supabase_client()
    if client is None or not user_id:
        return []
    try:
        response = (
            client.table("multi_sessions")
            .select("id,title,summary,created_at,updated_at")
            .eq("user_id", user_id)
            .order("updated_at", desc=True)
            .execute()
        )
        return response.data or []
    except Exception as exc:
        LOGGER.error("세션 목록 조회 실패: %s", exc)
        return []


def fetch_messages(session_id: str) -> list[dict[str, str]]:
    user_id = get_current_user_id()
    client = get_supabase_client()
    if client is None or not user_id:
        return []
    try:
        response = (
            client.table("multi_session_messages")
            .select("role,content,message_order,id")
            .eq("user_id", user_id)
            .eq("session_id", session_id)
            .order("message_order")
            .order("id")
            .execute()
        )
        return [
            {"role": item["role"], "content": item["content"]}
            for item in response.data or []
            if item.get("role") in {"user", "assistant"}
        ]
    except Exception as exc:
        LOGGER.error("메시지 조회 실패: %s", exc)
        return []


def save_messages(session_id: str, messages: list[dict[str, str]]) -> str | None:
    user_id = get_current_user_id()
    client = get_supabase_client()
    if client is None:
        return supabase_error_message()
    if not user_id:
        return "로그인 후 대화 내용을 저장할 수 있습니다."

    try:
        (
            client.table("multi_session_messages")
            .delete()
            .eq("user_id", user_id)
            .eq("session_id", session_id)
            .execute()
        )
        if messages:
            rows = [
                {
                    "user_id": user_id,
                    "session_id": session_id,
                    "role": message["role"],
                    "content": message["content"],
                    "message_order": idx,
                }
                for idx, message in enumerate(messages)
            ]
            client.table("multi_session_messages").insert(rows).execute()

        (
            client.table("multi_sessions")
            .update({"updated_at": datetime.utcnow().isoformat()})
            .eq("user_id", user_id)
            .eq("id", session_id)
            .execute()
        )
        return None
    except Exception as exc:
        LOGGER.error("메시지 저장 실패: %s", exc)
        return "대화 내용을 Supabase에 저장하는 중 오류가 발생했습니다."


def update_session_title(session_id: str, title: str) -> None:
    user_id = get_current_user_id()
    client = get_supabase_client()
    if client is None or not title or not user_id:
        return
    try:
        (
            client.table("multi_sessions")
            .update({"title": title})
            .eq("user_id", user_id)
            .eq("id", session_id)
            .execute()
        )
        st.session_state.current_session_title = title
    except Exception as exc:
        LOGGER.warning("세션 제목 업데이트 실패: %s", exc)


def generate_session_title(messages: list[dict[str, str]]) -> str:
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
    first_assistant = next((m["content"] for m in messages if m["role"] == "assistant"), "")
    if not first_user:
        return f"세션 {datetime.now().strftime('%m%d %H:%M')}"
    if not OPENAI_API_KEY or not first_assistant:
        return remove_separators(first_user).splitlines()[0][:20]

    try:
        llm = get_llm(temperature=0.2)
        response = llm.invoke(
            [
                SystemMessage(content=TITLE_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"첫 번째 질문:\n{first_user}\n\n"
                        f"첫 번째 답변:\n{first_assistant[:1500]}"
                    )
                ),
            ]
        )
        raw_title = response.content if hasattr(response, "content") else str(response)
        title = remove_separators(str(raw_title))
        title = re.sub(r"[\"'`]", "", title).splitlines()[0].strip()
        return title[:40] or first_user[:20]
    except Exception as exc:
        LOGGER.warning("세션 제목 생성 실패: %s", exc)
        return remove_separators(first_user).splitlines()[0][:20]


def persist_current_session() -> None:
    session_id, error = ensure_current_session()
    if error or not session_id:
        if error:
            st.warning(error)
        return

    save_error = save_messages(session_id, st.session_state.chat_history)
    if save_error:
        st.warning(save_error)
        return

    if (
        st.session_state.current_session_title == UNTITLED_SESSION
        and len(st.session_state.chat_history) >= 2
    ):
        title = generate_session_title(st.session_state.chat_history)
        update_session_title(session_id, title)


def load_session(session_id: str) -> str | None:
    user_id = get_current_user_id()
    client = get_supabase_client()
    if client is None:
        return supabase_error_message()
    if not user_id:
        return "로그인 후 세션을 불러올 수 있습니다."

    try:
        session_response = (
            client.table("multi_sessions")
            .select("id,title")
            .eq("user_id", user_id)
            .eq("id", session_id)
            .limit(1)
            .execute()
        )
        if not session_response.data:
            return "선택한 세션을 찾을 수 없습니다."

        session = session_response.data[0]
        messages = fetch_messages(session_id)
        st.session_state.current_session_id = session["id"]
        st.session_state.current_session_title = session.get("title") or UNTITLED_SESSION
        st.session_state.selected_session_id = session["id"]
        st.session_state.chat_history = messages
        st.session_state.conversation_memory = messages.copy()
        st.session_state.processed_files = [
            item["file_name"] for item in fetch_vector_files(session_id)
        ]
        return None
    except Exception as exc:
        LOGGER.error("세션 로드 실패: %s", exc)
        return "세션을 불러오는 중 오류가 발생했습니다."


def delete_session(session_id: str) -> str | None:
    user_id = get_current_user_id()
    client = get_supabase_client()
    if client is None:
        return supabase_error_message()
    if not user_id:
        return "로그인 후 세션을 삭제할 수 있습니다."

    try:
        (
            client.table("multi_sessions")
            .delete()
            .eq("user_id", user_id)
            .eq("id", session_id)
            .execute()
        )
        if st.session_state.get("current_session_id") == session_id:
            reset_screen_state()
        if st.session_state.get("selected_session_id") == session_id:
            st.session_state.selected_session_id = None
        return None
    except Exception as exc:
        LOGGER.error("세션 삭제 실패: %s", exc)
        return "세션 삭제 중 오류가 발생했습니다."


def save_session_snapshot() -> str | None:
    user_id = get_current_user_id()
    session_id, error = ensure_current_session()
    if error or not session_id:
        return error
    if not user_id:
        return "로그인 후 세션을 저장할 수 있습니다."

    save_error = save_messages(session_id, st.session_state.chat_history)
    if save_error:
        return save_error

    title = generate_session_title(st.session_state.chat_history)
    client = get_supabase_client()
    if client is None:
        return supabase_error_message()

    try:
        response = client.rpc(
            "clone_multi_session",
            {
                "source_session_id": session_id,
                "app_user_id": user_id,
                "new_title": title,
                "new_summary": title,
            },
        ).execute()
        new_session_id = response.data
        if not new_session_id:
            return "세션 스냅샷을 저장하지 못했습니다."

        st.session_state.current_session_id = new_session_id
        st.session_state.current_session_title = title
        st.session_state.selected_session_id = new_session_id
        return None
    except Exception as exc:
        LOGGER.error("세션 스냅샷 저장 실패: %s", exc)
        return "세션 저장 중 오류가 발생했습니다. SQL의 clone_multi_session 함수를 확인해 주세요."


# ──────────────────────────────────────────────
# Supabase Vector DB
# ──────────────────────────────────────────────
def fetch_vector_files(session_id: str | None = None) -> list[dict[str, Any]]:
    user_id = get_current_user_id()
    client = get_supabase_client()
    if client is None or not user_id:
        return []

    try:
        query = (
            client.table("vector_documents")
            .select("file_name,file_sha256,created_at,session_id")
            .eq("user_id", user_id)
        )
        if session_id:
            query = query.eq("session_id", session_id)
        response = query.order("created_at", desc=True).execute()

        deduped: dict[str, dict[str, Any]] = {}
        for item in response.data or []:
            key = f"{item.get('session_id')}:{item.get('file_sha256')}"
            if key not in deduped:
                deduped[key] = item
        return list(deduped.values())
    except Exception as exc:
        LOGGER.error("벡터 파일 목록 조회 실패: %s", exc)
        return []


def has_vector_documents(session_id: str | None) -> bool:
    user_id = get_current_user_id()
    if not session_id or not user_id:
        return False

    client = get_supabase_client()
    if client is None:
        return False

    try:
        response = (
            client.table("vector_documents")
            .select("id")
            .eq("user_id", user_id)
            .eq("session_id", session_id)
            .limit(1)
            .execute()
        )
        return bool(response.data)
    except Exception as exc:
        LOGGER.warning("벡터 문서 확인 실패: %s", exc)
        return False


def file_already_embedded(session_id: str, file_sha256: str) -> bool:
    user_id = get_current_user_id()
    client = get_supabase_client()
    if client is None or not user_id:
        return False

    try:
        response = (
            client.table("vector_documents")
            .select("id")
            .eq("user_id", user_id)
            .eq("session_id", session_id)
            .eq("file_sha256", file_sha256)
            .limit(1)
            .execute()
        )
        return bool(response.data)
    except Exception as exc:
        LOGGER.warning("기존 임베딩 확인 실패: %s", exc)
        return False


def process_pdf_files(uploaded_files: list[Any]) -> tuple[list[str], str | None]:
    if not OPENAI_API_KEY:
        return [], "OPENAI_API_KEY가 st.secrets 또는 .env에 설정되지 않았습니다."

    user_id = get_current_user_id()
    if not user_id:
        return [], "로그인 후 PDF 파일을 처리할 수 있습니다."

    session_id, error = ensure_current_session()
    if error or not session_id:
        return [], error

    client = get_supabase_client()
    if client is None:
        return [], supabase_error_message()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    embeddings = get_embeddings()
    processed_names: list[str] = []

    for uploaded_file in uploaded_files:
        file_bytes = uploaded_file.getvalue()
        file_sha256 = hashlib.sha256(file_bytes).hexdigest()

        if file_already_embedded(session_id, file_sha256):
            processed_names.append(f"{uploaded_file.name} (기존 임베딩 재사용)")
            continue

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            for doc in docs:
                doc.metadata = sanitize_metadata(doc.metadata)
                doc.metadata["file_name"] = uploaded_file.name
                doc.metadata["file_sha256"] = file_sha256

            chunks = splitter.split_documents(docs)
            if not chunks:
                return processed_names, f"'{uploaded_file.name}' 파일에서 텍스트를 추출하지 못했습니다."

            batch_size = 10
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                texts = [chunk.page_content for chunk in batch]
                vectors = embeddings.embed_documents(texts)
                rows = []
                for offset, (chunk, vector) in enumerate(zip(batch, vectors)):
                    chunk_index = start + offset
                    metadata = sanitize_metadata(chunk.metadata)
                    metadata["chunk_index"] = chunk_index
                    rows.append(
                        {
                            "user_id": user_id,
                            "session_id": session_id,
                            "file_name": uploaded_file.name,
                            "file_sha256": file_sha256,
                            "chunk_index": chunk_index,
                            "content": chunk.page_content,
                            "metadata": metadata,
                            "embedding": vector,
                        }
                    )
                client.table("vector_documents").upsert(
                    rows,
                    on_conflict="session_id,file_sha256,chunk_index",
                ).execute()

            processed_names.append(uploaded_file.name)
        except Exception as exc:
            LOGGER.error("PDF 처리 실패 (%s): %s", uploaded_file.name, exc)
            return processed_names, f"'{uploaded_file.name}' 파일 처리 중 오류가 발생했습니다."
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    st.session_state.processed_files = [
        item["file_name"] for item in fetch_vector_files(session_id)
    ]
    persist_current_session()
    return processed_names, None


def retrieve_relevant_documents(
    user_query: str,
    session_id: str,
    match_count: int = 8,
) -> list[dict[str, Any]]:
    user_id = get_current_user_id()
    client = get_supabase_client()
    if client is None or not user_id:
        return []

    try:
        query_embedding = get_embeddings().embed_query(user_query)
        response = client.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_embedding,
                "match_count": match_count,
                "filter_session_id": session_id,
                "filter_user_id": user_id,
            },
        ).execute()
        return response.data or []
    except Exception as exc:
        LOGGER.warning("RPC RAG 검색 실패, 기본 조회로 대체: %s", exc)
        try:
            response = (
                client.table("vector_documents")
                .select("id,user_id,session_id,file_name,content,metadata")
                .eq("user_id", user_id)
                .eq("session_id", session_id)
                .limit(match_count)
                .execute()
            )
            return response.data or []
        except Exception as fallback_exc:
            LOGGER.error("RAG 대체 조회 실패: %s", fallback_exc)
            return []


# ──────────────────────────────────────────────
# 답변 생성
# ──────────────────────────────────────────────
def generate_follow_up_questions(llm: ChatOpenAI, user_query: str, answer: str) -> list[str]:
    try:
        response = llm.invoke(
            [
                SystemMessage(content=FOLLOW_UP_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"사용자 질문:\n{user_query}\n\n"
                        f"AI 답변:\n{answer}\n\n"
                        "위 대화를 바탕으로 후속 질문 3개를 생성하세요."
                    )
                ),
            ]
        )
        raw_text = response.content if hasattr(response, "content") else str(response)
        questions = parse_follow_up_questions(str(raw_text))
        while len(questions) < 3:
            questions.append("이 주제에 대해 더 자세히 설명해 주실 수 있나요?")
        return questions[:3]
    except Exception as exc:
        LOGGER.warning("후속 질문 생성 실패: %s", exc)
        return [
            "이 내용을 더 쉽게 설명해 주실 수 있나요?",
            "관련된 다른 문서 내용도 알려 주실 수 있나요?",
            "이 답변에서 가장 중요한 핵심은 무엇인가요?",
        ]


def generate_direct_answer(
    llm: ChatOpenAI,
    user_query: str,
    placeholder: Any,
) -> str:
    memory_context = format_memory_context(st.session_state.conversation_memory)
    messages = [
        SystemMessage(content=DIRECT_LLM_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"이전 대화:\n{memory_context}\n\n"
                f"현재 질문:\n{user_query}"
            )
        ),
    ]
    answer = stream_llm_response(llm, messages, placeholder)
    follow_up = generate_follow_up_questions(llm, user_query, answer)
    final_answer = append_follow_up_section(answer, follow_up)
    placeholder.markdown(final_answer)
    return final_answer


def generate_rag_answer(
    llm: ChatOpenAI,
    user_query: str,
    session_id: str,
    placeholder: Any,
) -> str:
    docs = retrieve_relevant_documents(user_query, session_id)
    if not docs:
        warning = "관련 문서를 찾지 못했습니다. PDF 파일을 먼저 업로드하고 처리해 주세요."
        placeholder.warning(warning)
        return warning

    context_lines = []
    for idx, doc in enumerate(docs, start=1):
        file_name = doc.get("file_name") or "알 수 없는 파일"
        content = doc.get("content") or ""
        context_lines.append(f"[문서 {idx}: {file_name}]\n{content}")

    memory_context = format_memory_context(st.session_state.conversation_memory)
    context_text = "\n\n".join(context_lines)
    messages = [
        SystemMessage(content=RAG_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"이전 대화:\n{memory_context}\n\n"
                f"참고 문서:\n{context_text}\n\n"
                f"질문:\n{user_query}"
            )
        ),
    ]
    answer = stream_llm_response(llm, messages, placeholder)
    follow_up = generate_follow_up_questions(llm, user_query, answer)
    final_answer = append_follow_up_section(answer, follow_up)
    placeholder.markdown(final_answer)
    return final_answer


def handle_user_input(user_query: str, use_rag: bool) -> None:
    st.session_state.chat_history.append({"role": "user", "content": user_query})

    with st.chat_message("user"):
        st.markdown(user_query)

    if not get_current_user_id():
        error_message = "로그인 후 질문할 수 있습니다."
        st.session_state.chat_history.append({"role": "assistant", "content": error_message})
        with st.chat_message("assistant"):
            st.warning(error_message)
        return

    if not OPENAI_API_KEY:
        error_message = (
            "OPENAI_API_KEY가 st.secrets 또는 .env에 설정되지 않았습니다. "
            "키를 설정한 뒤 다시 질문해 주세요."
        )
        st.session_state.chat_history.append({"role": "assistant", "content": error_message})
        with st.chat_message("assistant"):
            st.error(error_message)
        return

    session_id, session_error = ensure_current_session()
    if session_error:
        st.session_state.chat_history.append({"role": "assistant", "content": session_error})
        with st.chat_message("assistant"):
            st.warning(session_error)
        return

    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            llm = get_llm()
            if use_rag and session_id and has_vector_documents(session_id):
                final_answer = generate_rag_answer(llm, user_query, session_id, placeholder)
            elif use_rag:
                final_answer = "RAG를 사용하려면 먼저 PDF 파일을 업로드하고 '파일 처리하기' 버튼을 눌러 주세요."
                placeholder.warning(final_answer)
            else:
                final_answer = generate_direct_answer(llm, user_query, placeholder)

            st.session_state.chat_history.append(
                {"role": "assistant", "content": final_answer}
            )
            st.session_state.conversation_memory = st.session_state.chat_history.copy()
            persist_current_session()
        except Exception as exc:
            LOGGER.error("답변 생성 실패: %s", exc)
            friendly_message = "답변 생성 중 오류가 발생했습니다. 잠시 후 다시 시도해 주세요."
            st.session_state.chat_history.append(
                {"role": "assistant", "content": friendly_message}
            )
            st.session_state.conversation_memory = st.session_state.chat_history.copy()
            placeholder.error(friendly_message)
            persist_current_session()


# ──────────────────────────────────────────────
# Streamlit UI
# ──────────────────────────────────────────────
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        h1 { color: #ff69b4 !important; font-size: 1.9rem !important; }
        h2 { color: #ffd700 !important; font-size: 1.6rem !important; }
        h3 { color: #1f77b4 !important; font-size: 1.35rem !important; }

        div[data-testid="stChatMessage"] {
            border-radius: 12px;
            padding: 0.5rem 0.75rem;
            margin-bottom: 0.75rem;
            font-size: 1.25rem !important;
            line-height: 1.7 !important;
        }

        div[data-testid="stChatMessage"] p,
        div[data-testid="stChatMessage"] li,
        div[data-testid="stChatMessage"] span,
        div[data-testid="stChatMessage"] div[data-testid="stMarkdownContainer"] {
            font-size: 1.25rem !important;
            line-height: 1.7 !important;
        }

        div[data-testid="stChatInput"] textarea {
            font-size: 1.2rem !important;
        }

        div.stButton > button {
            background-color: #ff69b4 !important;
            color: white !important;
            border: none !important;
            border-radius: 8px !important;
        }

        div.stButton > button:hover {
            background-color: #ff85c1 !important;
            color: white !important;
        }

        .ena-header-title {
            text-align: center !important;
            font-size: 3rem !important;
            line-height: 1.1 !important;
            font-weight: 700 !important;
            margin: 0.5rem 0 1rem 0 !important;
        }

        .ena-header-title .ena-blue {
            color: #1f77b4 !important;
            font-size: 3rem !important;
        }

        .ena-header-title .ena-gold {
            color: #ffd700 !important;
            font-size: 3rem !important;
        }

        .auth-card {
            max-width: 520px;
            margin: 1rem auto 0 auto;
            padding: 1rem 1.25rem;
            border: 1px solid rgba(49, 51, 63, 0.2);
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    left_col, center_col, right_col = st.columns([1, 2, 1])

    with left_col:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("## RAG")

    with center_col:
        st.markdown(
            """
            <div class="ena-header-title">
                <span class="ena-blue">ENA RAG</span><span class="ena-gold"> 챗봇</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        st.empty()


def init_session_state() -> None:
    defaults = {
        "current_user": None,
        "chat_history": [],
        "conversation_memory": [],
        "processed_files": [],
        "current_session_id": None,
        "current_session_title": UNTITLED_SESSION,
        "selected_session_id": None,
        "show_vector_db": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_screen_state() -> None:
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.processed_files = []
    st.session_state.current_session_id = None
    st.session_state.current_session_title = UNTITLED_SESSION
    st.session_state.selected_session_id = None
    st.session_state.show_vector_db = False


def render_auth_gate() -> bool:
    if get_current_user():
        return True

    st.markdown('<div class="auth-card">', unsafe_allow_html=True)
    st.subheader("로그인 또는 회원가입")
    st.caption("Supabase Auth가 아닌 DB의 user 테이블로 사용자를 관리합니다.")

    login_tab, signup_tab = st.tabs(["로그인", "회원가입"])

    with login_tab:
        with st.form("login_form"):
            login_id = normalize_login_id(st.text_input("아이디", key="login_id"))
            password = st.text_input("비밀번호", type="password", key="login_password")
            submitted = st.form_submit_button("로그인")

        if submitted:
            if not login_id or not password:
                st.error("아이디와 비밀번호를 모두 입력해 주세요.")
            else:
                user, error = authenticate_user(login_id, password)
                if error:
                    st.error(error)
                else:
                    st.session_state.current_user = user
                    reset_screen_state()
                    st.success("로그인되었습니다.")
                    st.rerun()

    with signup_tab:
        with st.form("signup_form"):
            signup_login_id = normalize_login_id(st.text_input("아이디", key="signup_login_id"))
            display_name = st.text_input("이름 또는 표시명", key="signup_display_name")
            signup_password = st.text_input("비밀번호", type="password", key="signup_password")
            signup_password_confirm = st.text_input(
                "비밀번호 확인",
                type="password",
                key="signup_password_confirm",
            )
            submitted = st.form_submit_button("회원가입")

        if submitted:
            validation_error = validate_signup_input(
                signup_login_id,
                signup_password,
                signup_password_confirm,
            )
            if validation_error:
                st.error(validation_error)
            else:
                user, error = create_user(signup_login_id, signup_password, display_name)
                if error:
                    st.error(error)
                else:
                    st.session_state.current_user = user
                    reset_screen_state()
                    st.success("회원가입이 완료되었습니다.")
                    st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)
    return False


def render_chat_history() -> None:
    for message in st.session_state.chat_history:
        role = "user" if message["role"] == "user" else "assistant"
        with st.chat_message(role):
            st.markdown(message["content"])


def render_vector_db_files() -> None:
    session_id = st.session_state.get("current_session_id")
    files = fetch_vector_files(session_id)
    if not files:
        st.sidebar.info("현재 세션의 vector DB에 저장된 파일이 없습니다.")
        return

    st.sidebar.write("현재 세션 vector DB 파일:")
    for item in files:
        st.sidebar.write(f"- {item.get('file_name', '알 수 없는 파일')}")


def render_sidebar() -> bool:
    current_user = get_current_user() or {}
    st.sidebar.header("사용자")
    st.sidebar.write(f"{current_user.get('display_name') or current_user.get('login_id')}님")
    if st.sidebar.button("로그아웃"):
        logout_user()
        st.rerun()

    st.sidebar.header("설정")

    st.sidebar.radio(
        "LLM 모델 선택",
        [LLM_MODEL_NAME],
        index=0,
        disabled=True,
    )

    use_rag = (
        st.sidebar.radio(
            "RAG (PDF 검색) 선택",
            ["RAG 사용", "사용 안 함"],
            index=0,
        )
        == "RAG 사용"
    )

    st.sidebar.subheader("PDF 업로드")
    uploaded_files = st.sidebar.file_uploader(
        "PDF 파일 업로드",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.sidebar.button("파일 처리하기"):
        if not uploaded_files:
            st.sidebar.warning("업로드할 PDF 파일을 선택해 주세요.")
        else:
            with st.sidebar.spinner("PDF 파일을 Supabase vector DB에 저장하는 중..."):
                processed_names, error = process_pdf_files(uploaded_files)
            if error:
                st.sidebar.error(error)
            else:
                st.sidebar.success(f"{len(processed_names)}개 PDF 파일 처리가 완료되었습니다.")

    st.sidebar.subheader("세션 관리")
    sessions = fetch_sessions()
    session_options = [None] + [session["id"] for session in sessions]
    session_lookup = {session["id"]: session for session in sessions}

    def format_session_label(session_id: str | None) -> str:
        if session_id is None:
            return "세션 선택"
        session = session_lookup.get(session_id, {})
        title = session.get("title") or UNTITLED_SESSION
        updated_at = (session.get("updated_at") or "")[:16].replace("T", " ")
        return f"{title} ({updated_at})" if updated_at else title

    current_selected = st.session_state.get("selected_session_id")
    selected_index = (
        session_options.index(current_selected)
        if current_selected in session_options
        else 0
    )
    selected_session_id = st.sidebar.selectbox(
        "저장된 세션",
        session_options,
        index=selected_index,
        format_func=format_session_label,
    )

    if selected_session_id and selected_session_id != st.session_state.get("selected_session_id"):
        error = load_session(selected_session_id)
        if error:
            st.sidebar.error(error)
        else:
            st.rerun()

    save_col, load_col = st.sidebar.columns(2)
    with save_col:
        if st.button("세션저장"):
            with st.spinner("세션을 새 스냅샷으로 저장하는 중..."):
                error = save_session_snapshot()
            if error:
                st.sidebar.error(error)
            else:
                st.sidebar.success("세션을 새 항목으로 저장했습니다.")
                st.rerun()

    with load_col:
        if st.button("세션로드"):
            target_id = selected_session_id or st.session_state.get("selected_session_id")
            if not target_id:
                st.sidebar.warning("로드할 세션을 선택해 주세요.")
            else:
                error = load_session(target_id)
                if error:
                    st.sidebar.error(error)
                else:
                    st.rerun()

    delete_col, clear_col = st.sidebar.columns(2)
    with delete_col:
        if st.button("세션삭제"):
            target_id = selected_session_id or st.session_state.get("selected_session_id")
            if not target_id:
                st.sidebar.warning("삭제할 세션을 선택해 주세요.")
            else:
                error = delete_session(target_id)
                if error:
                    st.sidebar.error(error)
                else:
                    st.sidebar.success("선택한 세션을 삭제했습니다.")
                    st.rerun()

    with clear_col:
        if st.button("화면초기화"):
            reset_screen_state()
            st.rerun()

    if st.sidebar.button("vectordb"):
        st.session_state.show_vector_db = not st.session_state.show_vector_db

    if st.session_state.show_vector_db:
        render_vector_db_files()

    st.sidebar.subheader("현재 상태")
    st.sidebar.text(f"현재 세션: {st.session_state.current_session_title}")
    st.sidebar.text(f"처리된 파일 수: {len(st.session_state.processed_files)}")
    st.sidebar.text(f"대화 기록 수: {len(st.session_state.chat_history)}")

    return use_rag


def main() -> None:
    st.set_page_config(
        page_title="ENA RAG 챗봇",
        page_icon="📚",
        layout="wide",
    )

    inject_custom_css()
    init_session_state()
    render_header()

    missing = get_missing_config()
    if missing:
        st.warning(
            f"{', '.join(missing)}가 st.secrets 또는 .env에 설정되지 않았습니다. "
            "누락된 키가 필요한 기능은 실행되지 않습니다."
        )

    if not render_auth_gate():
        return

    use_rag = render_sidebar()
    render_chat_history()

    user_query = st.chat_input("메시지를 입력하세요...")
    if user_query:
        handle_user_input(user_query, use_rag)


if __name__ == "__main__":
    main()
