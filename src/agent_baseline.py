from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Baseline agent with memory limited to one conversation thread.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(
        self, config: LabConfig | None = None, force_offline: bool = False
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.chat_model = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting."""
        if self.force_offline or not self.config.model.api_key:
            return self._reply_offline(thread_id, message)

        if thread_id not in self.sessions:
            self.sessions[thread_id] = SessionState()
        session = self.sessions[thread_id]
        session.messages.append({"role": "user", "content": message})

        self._maybe_build_chat_model()
        model_messages = [
            ("system", "You are a concise, helpful assistant."),
            *[(item["role"], item["content"]) for item in session.messages],
        ]
        response = self.chat_model.invoke(model_messages)
        content = str(response.content)
        res_tokens = estimate_tokens(content)

        session.messages.append({"role": "assistant", "content": content})

        session.token_usage += res_tokens
        prompt_tokens = sum(
            estimate_tokens(m["content"]) for m in session.messages[:-1]
        )
        session.prompt_tokens_processed += prompt_tokens

        return {
            "content": content,
            "tokens": res_tokens,
            "prompt_tokens": prompt_tokens,
        }

    def token_usage(self, thread_id: str) -> int:
        if thread_id not in self.sessions:
            return 0
        return self.sessions[thread_id].token_usage

    def prompt_token_usage(self, thread_id: str) -> int:
        if thread_id not in self.sessions:
            return 0
        return self.sessions[thread_id].prompt_tokens_processed

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Implement a simple offline behavior."""
        if thread_id not in self.sessions:
            self.sessions[thread_id] = SessionState()

        session = self.sessions[thread_id]
        session.messages.append({"role": "user", "content": message})

        # Extract facts from current thread messages only
        from memory_store import extract_profile_updates

        current_facts = {}
        for msg in session.messages:
            if msg["role"] == "user":
                updates = extract_profile_updates(msg["content"])
                current_facts.update(updates)

        msg_lower = message.lower()
        is_question = (
            "?" in message
            or "không?" in msg_lower
            or "chưa?" in msg_lower
            or "nhắc lại" in msg_lower
            or "tóm tắt" in msg_lower
        )

        if is_question:
            responses = []
            if "tên" in msg_lower or "tóm tắt" in msg_lower or "ai" in msg_lower:
                name = current_facts.get("name")
                if name:
                    responses.append(f"Tên bạn là {name}.")
                else:
                    responses.append("Tôi không biết tên bạn.")
            if (
                "ở đâu" in msg_lower
                or "nơi ở" in msg_lower
                or "đang ở" in msg_lower
                or "còn ở" in msg_lower
                or "ở huế" in msg_lower
                or "ở đà nẵng" in msg_lower
            ):
                loc = current_facts.get("location")
                if loc:
                    responses.append(f"Bạn đang ở {loc}.")
                else:
                    responses.append("Tôi không biết bạn ở đâu.")

            if "nghề" in msg_lower or "làm gì" in msg_lower or "tóm tắt" in msg_lower:
                prof = current_facts.get("profession")
                if prof:
                    responses.append(f"Bạn làm {prof}.")
                else:
                    responses.append("Tôi không biết nghề của bạn.")
            if "đồ uống" in msg_lower or "uống gì" in msg_lower:
                drink = current_facts.get("drink")
                if drink:
                    responses.append(f"Đồ uống yêu thích là {drink}.")
                else:
                    responses.append("Tôi không biết đồ uống yêu thích của bạn.")
            if "món ăn" in msg_lower or "ăn gì" in msg_lower:
                food = current_facts.get("food")
                if food:
                    responses.append(f"Món ăn yêu thích là {food}.")
                else:
                    responses.append("Tôi không biết món ăn yêu thích của bạn.")
            if "con gì" in msg_lower or "nuôi" in msg_lower:
                pet = current_facts.get("pet")
                if pet:
                    responses.append(f"Bạn nuôi {pet}.")
                else:
                    responses.append("Tôi không biết bạn nuôi con gì.")
            if "style" in msg_lower or "trả lời" in msg_lower:
                pref = current_facts.get("preference")
                if pref:
                    responses.append(f"Style trả lời: {pref}.")
                else:
                    responses.append("Tôi không biết style bạn thích.")
            if (
                "quan tâm" in msg_lower
                or "kỹ thuật" in msg_lower
                or "tóm tắt" in msg_lower
            ):
                pref = current_facts.get("interests")
                if pref:
                    responses.append(f"Bạn quan tâm đến {pref}.")

            if responses:
                response_text = " ".join(responses)
            else:
                response_text = (
                    "Tôi chưa ghi nhận thông tin đó trong cuộc trò chuyện này."
                )
        else:
            response_text = "Chào bạn, tôi ghi nhận thông tin."

        session.messages.append({"role": "assistant", "content": response_text})

        res_tokens = estimate_tokens(response_text)
        session.token_usage += res_tokens

        prompt_tokens = sum(
            estimate_tokens(m["content"]) for m in session.messages[:-1]
        )
        session.prompt_tokens_processed += prompt_tokens

        return {
            "content": response_text,
            "tokens": res_tokens,
            "prompt_tokens": prompt_tokens,
        }

    def _maybe_build_chat_model(self):
        """Build the model; this agent keeps full history per thread."""
        if self.chat_model is not None:
            return
        self.chat_model = build_chat_model(self.config.model)
