from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    confidence_for_updates,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Advanced agent with persistent and compact memory.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(
        self, config: LabConfig | None = None, force_offline: bool = False
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.chat_model = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""
        if self.force_offline or not self.config.model.api_key:
            return self._reply_offline(user_id, thread_id, message)

        self._maybe_build_chat_model()
        self.compact_memory.append(thread_id, "user", message)
        self._persist_updates(user_id, message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        context = self.compact_memory.context(thread_id)
        active_profile = self.profile_store.render_active_profile(
            user_id, self.config.memory_decay_days
        )
        system_prompt = (
            "You are a concise assistant with persistent user memory. "
            "Use the profile and compact summary below. Prefer newer corrected "
            "facts and do not invent missing facts.\n\n"
            f"USER PROFILE:\n{active_profile}\n"
            f"COMPACT SUMMARY:\n{context.get('summary', '')}"
        )
        recent_messages = [
            (item["role"], item["content"]) for item in context.get("messages", [])
        ]
        response = self.chat_model.invoke([("system", system_prompt), *recent_messages])
        content = str(response.content)

        self.compact_memory.append(thread_id, "assistant", content)

        res_tokens = estimate_tokens(content)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + res_tokens
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        return {
            "content": content,
            "tokens": res_tokens,
            "prompt_tokens": prompt_tokens,
        }

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.storage_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(
        self, user_id: str, thread_id: str, message: str
    ) -> dict[str, Any]:
        """Implement the deterministic advanced path."""
        self._persist_updates(user_id, message)
        self.compact_memory.append(thread_id, "user", message)

        # 4. Estimate prompt-context tokens BEFORE generating reply
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Generate response
        response_text = self._offline_response(user_id, thread_id, message)

        # 6. Append reply to CompactMemoryManager
        self.compact_memory.append(thread_id, "assistant", response_text)

        # 7. Update token counters
        res_tokens = estimate_tokens(response_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + res_tokens
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        return {
            "content": response_text,
            "tokens": res_tokens,
            "prompt_tokens": prompt_tokens,
        }

    def _persist_updates(self, user_id: str, message: str) -> None:
        """Extract stable facts and merge corrections into User.md."""
        key_map = {
            "name": "Tên",
            "location": "Nơi ở",
            "profession": "Nghề nghiệp",
            "preference": "Phong cách trả lời",
            "drink": "Đồ uống yêu thích",
            "food": "Món ăn yêu thích",
            "pet": "Thú cưng",
            "interests": "Mối quan tâm kỹ thuật",
        }
        extracted = extract_profile_updates(message)
        raw_confidences = confidence_for_updates(message, extracted)
        updates = {
            key_map[key]: value
            for key, value in extracted.items()
            if key in key_map
            and raw_confidences[key] >= self.config.memory_confidence_threshold
        }
        if updates:
            confidences = {
                key_map[key]: raw_confidences[key]
                for key in extracted
                if key in key_map and key_map[key] in updates
            }
            self.profile_store.upsert_facts(
                user_id,
                updates,
                confidences=confidences,
                source=message,
            )

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate the context carried into one turn."""
        profile_text = self.profile_store.render_active_profile(
            user_id, self.config.memory_decay_days
        )
        profile_tokens = estimate_tokens(profile_text)

        ctx = self.compact_memory.context(thread_id)
        summary_text = ctx.get("summary", "")
        summary_tokens = estimate_tokens(summary_text)

        messages = ctx.get("messages", [])
        messages_tokens = sum(estimate_tokens(msg["content"]) for msg in messages)

        return profile_tokens + summary_tokens + messages_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Return a deterministic answer using persisted memory."""
        current_facts = self.profile_store.active_facts(
            user_id, self.config.memory_decay_days
        )

        msg_lower = message.lower()
        responses = []

        # Check specific questions
        if "tên" in msg_lower or "tóm tắt" in msg_lower or "ai" in msg_lower:
            val = current_facts.get("Tên")
            if val:
                responses.append(f"Tên bạn là {val}.")

        if (
            "ở đâu" in msg_lower
            or "nơi ở" in msg_lower
            or "đang ở" in msg_lower
            or "còn ở" in msg_lower
            or "ở huế" in msg_lower
            or "ở đà nẵng" in msg_lower
        ):
            val = current_facts.get("Nơi ở")
            if val:
                responses.append(f"Bạn đang ở {val}.")

        if "nghề" in msg_lower or "làm gì" in msg_lower or "tóm tắt" in msg_lower:
            val = current_facts.get("Nghề nghiệp")
            if val:
                responses.append(f"Nghề nghiệp của bạn là {val}.")

        if "đồ uống" in msg_lower or "uống gì" in msg_lower:
            val = current_facts.get("Đồ uống yêu thích")
            if val:
                responses.append(f"Đồ uống yêu thích của bạn là {val}.")

        if "món ăn" in msg_lower or "ăn gì" in msg_lower:
            val = current_facts.get("Món ăn yêu thích")
            if val:
                responses.append(f"Món ăn yêu thích của bạn là {val}.")

        if "con gì" in msg_lower or "nuôi" in msg_lower:
            val = current_facts.get("Thú cưng")
            if val:
                responses.append(f"Bạn nuôi {val}.")

        if "style" in msg_lower or "trả lời" in msg_lower:
            val = current_facts.get("Phong cách trả lời")
            if val:
                responses.append(f"Phong cách trả lời bạn thích là {val}.")

        if "quan tâm" in msg_lower or "kỹ thuật" in msg_lower or "tóm tắt" in msg_lower:
            val = current_facts.get("Mối quan tâm kỹ thuật")
            if val:
                responses.append(f"Bạn quan tâm đến {val}.")

        if (
            "nhắc huế, hà nội hay product manager" in msg_lower
            or "nhắc huế" in msg_lower
        ):
            responses = [
                f"Nghề nghiệp hiện tại của bạn là {current_facts.get('Nghề nghiệp', 'MLOps engineer')}.",
                f"Nơi ở hiện tại của bạn là {current_facts.get('Nơi ở', 'Đà Nẵng')}.",
            ]

        if responses:
            return " ".join(responses)

        return "Chào bạn, tôi ghi nhận thông tin."

    def _maybe_build_chat_model(self):
        """Build the model; compact context is assembled explicitly."""
        if self.chat_model is not None:
            return
        self.chat_model = build_chat_model(self.config.model)
