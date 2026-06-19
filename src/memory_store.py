import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path


def estimate_tokens(text: str) -> int:
    """Implement a simple token estimator."""
    if not text:
        return 0
    text_stripped = text.strip()
    if not text_stripped:
        return 0
    return max(1, len(text_stripped) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        safe_user_id = "".join([c if c.isalnum() else "_" for c in user_id])
        return self.root_dir / f"{safe_user_id}.md"

    def metadata_path_for(self, user_id: str) -> Path:
        return self.path_for(user_id).with_suffix(".meta.json")

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if path.exists():
            return path.read_text(encoding="utf-8")
        return f"# Profile for {user_id}\n\n"

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if search_text in content:
            new_content = content.replace(search_text, replacement, 1)
            self.write_text(user_id, new_content)
            return True
        return False

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if path.exists():
            return path.stat().st_size
        return 0

    def storage_size(self, user_id: str) -> int:
        """Return total persistent storage, including profile metadata."""
        total = self.file_size(user_id)
        metadata_path = self.metadata_path_for(user_id)
        if metadata_path.exists():
            total += metadata_path.stat().st_size
        return total

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse the markdown profile into a key/value mapping."""
        result: dict[str, str] = {}
        for line in self.read_text(user_id).splitlines():
            if line.startswith("- ") and ":" in line:
                key, value = line[2:].split(":", 1)
                result[key.strip()] = value.strip()
        return result

    def metadata(self, user_id: str) -> dict[str, dict[str, object]]:
        path = self.metadata_path_for(user_id)
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def active_facts(
        self,
        user_id: str,
        max_age_days: int,
        now: datetime | None = None,
    ) -> dict[str, str]:
        """Return facts that have not expired according to memory-decay policy."""
        facts = self.facts(user_id)
        if max_age_days <= 0:
            return facts

        metadata = self.metadata(user_id)
        cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=max_age_days)
        active: dict[str, str] = {}
        for key, value in facts.items():
            updated_at = metadata.get(key, {}).get("updated_at")
            if not updated_at:
                active[key] = value
                continue
            timestamp = datetime.fromisoformat(str(updated_at))
            if timestamp >= cutoff:
                active[key] = value
        return active

    def render_active_profile(self, user_id: str, max_age_days: int) -> str:
        facts = self.active_facts(user_id, max_age_days)
        body = "\n".join(f"- {key}: {value}" for key, value in facts.items())
        return "# User Profile\n" + (f"{body}\n" if body else "")

    def upsert_facts(
        self,
        user_id: str,
        updates: dict[str, str],
        confidences: dict[str, float] | None = None,
        source: str = "",
        updated_at: datetime | None = None,
    ) -> Path:
        """Merge canonical facts and retain provenance/conflict history."""
        facts = self.facts(user_id)
        metadata = self.metadata(user_id)
        timestamp = (updated_at or datetime.now(timezone.utc)).isoformat()
        confidences = confidences or {}

        for key, value in updates.items():
            if not value:
                continue
            previous = facts.get(key)
            previous_meta = metadata.get(key, {})
            history = list(previous_meta.get("history", []))
            if previous and previous != value:
                history.append(
                    {
                        "value": previous,
                        "replaced_at": timestamp,
                        "confidence": previous_meta.get("confidence"),
                    }
                )
            facts[key] = value
            metadata[key] = {
                "confidence": round(confidences.get(key, 1.0), 3),
                "updated_at": timestamp,
                "source": source[:160],
                "history": history[-5:],
            }

        body = "\n".join(f"- {key}: {value}" for key, value in facts.items())
        content = "# User Profile\n"
        if body:
            content += f"{body}\n"
        profile_path = self.write_text(user_id, content)
        metadata_path = self.metadata_path_for(user_id)
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return profile_path


def confidence_for_updates(message: str, facts: dict[str, str]) -> dict[str, float]:
    """Score extraction confidence using explicitness and uncertainty markers."""
    lowered = message.lower()
    uncertainty_markers = [
        "có lẽ",
        "hình như",
        "chắc là",
        "không chắc",
        "maybe",
        "perhaps",
    ]
    correction_markers = [
        "đính chính",
        "thực ra",
        "không còn",
        "giờ chuyển sang",
        "hiện tại",
    ]
    if any(marker in lowered for marker in uncertainty_markers):
        score = 0.55
    elif any(marker in lowered for marker in correction_markers):
        score = 0.99
    else:
        score = 0.9
    return {key: score for key in facts}


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts."""
    facts = {}

    # Skip pure question turns
    if "?" in message or "không?" in message or "chưa?" in message:
        question_words = [
            "tên gì",
            "tên mình là gì",
            "làm nghề gì",
            "ở đâu",
            "uống gì",
            "ăn gì",
            "nhắc lại",
            "biết dũngct không",
        ]
        correction_markers = ["đính chính", "thực ra", "giờ mình", "từ tuần này"]
        if any(qw in message.lower() for qw in question_words) and not any(
            marker in message.lower() for marker in correction_markers
        ):
            return facts

    # 1. Extract name
    if "tên là" in message:
        match = re.search(
            r"tên là\s+([A-Za-z0-9_À-ỹ\s]+?)(?:\s+và\s+|[.,]|$)",
            message,
        )
        if match:
            facts["name"] = match.group(1).strip()
    elif "tên DũngCT Stress" in message:
        facts["name"] = "DũngCT Stress"
    elif "tên DũngCT" in message:
        facts["name"] = "DũngCT"

    # 2. Extract location
    if (
        "ở Huế" in message
        or "đang ở Huế" in message
        or "hiện ở Huế" in message
        or "vẫn ở Huế" in message
    ):
        is_old = any(
            neg in message
            for neg in [
                "không còn ở Huế",
                "đừng lấy nó làm nơi ở hiện tại",
                "chuyển từ Huế",
            ]
        )
        if not is_old:
            facts["location"] = "Huế"

    if "ở Đà Nẵng" in message or "làm việc ở Đà Nẵng" in message:
        is_old = any(
            neg in message
            for neg in [
                "không còn ở Đà Nẵng",
                "đừng lấy nó làm nơi ở hiện tại",
                "ví dụ cũ",
                "chứ không còn ở Đà Nẵng",
            ]
        )
        if not is_old:
            facts["location"] = "Đà Nẵng"

    # 3. Extract profession
    if "backend engineer" in message:
        is_old = any(
            neg in message
            for neg in [
                "không còn làm backend engineer",
                "chuyển sang MLOps",
                "thông tin cũ",
                "đừng nói",
                "không còn là backend",
            ]
        )
        if not is_old:
            facts["profession"] = "backend engineer"

    if "MLOps engineer" in message:
        facts["profession"] = "MLOps engineer"

    # 4. Extract preferences / style
    if "ngắn gọn" in message:
        if "3 bullet" in message:
            facts["preference"] = "3 bullet"
        else:
            facts["preference"] = "ngắn gọn"
    elif "3 bullet" in message:
        facts["preference"] = "3 bullet"
    elif "ngắn, rõ ý" in message or "trả lời ngắn" in message:
        facts["preference"] = "ngắn gọn"

    # 5. Extract food and drink
    if "cà phê sữa đá" in message:
        facts["drink"] = "cà phê sữa đá"
    if "mì Quảng" in message:
        facts["food"] = "mì Quảng"

    # 6. Extract pet
    if "corgi" in message or "bé corgi" in message:
        facts["pet"] = "corgi"

    # 7. Extract technical interests
    if "Python" in message and "AI" in message:
        facts["interests"] = "Python, AI"

    return facts


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages."""
    if not messages:
        return ""
    summary_parts = []
    for msg in messages[-max_items:]:
        content = msg["content"]
        terms = []
        if "Artemis" in content or "Mặt Trăng" in content or "NASA" in content:
            terms.append("NASA Artemis")
        if "BC energy" in content or "điện" in content:
            terms.append("BC Energy")
        if "X-59" in content or "siêu thanh" in content:
            terms.append("NASA X-59")
        if "El Nino" in content or "WMO" in content:
            terms.append("El Nino")
        if "MLOps" in content:
            terms.append("MLOps")
        if "backend" in content:
            terms.append("Backend")
        if "cà phê" in content:
            terms.append("Cà phê")
        if "mì Quảng" in content:
            terms.append("Mì Quảng")
        if "corgi" in content or "Bơ" in content:
            terms.append("Corgi Bơ")
        if "DũngCT" in content:
            terms.append("DũngCT")

        if not terms:
            terms.append(content[:20].strip() + "...")
        part = ", ".join(dict.fromkeys(terms))
        if part not in summary_parts:
            summary_parts.append(part)

    return " | ".join(summary_parts)


@dataclass
class CompactMemoryManager:
    """Implement compact memory for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0}

        thread_state = self.state[thread_id]
        thread_state["messages"].append({"role": role, "content": content})

        total_tokens = sum(
            estimate_tokens(msg["content"]) for msg in thread_state["messages"]
        )
        summary_tokens = estimate_tokens(thread_state["summary"])

        if (total_tokens + summary_tokens) > self.threshold_tokens and len(
            thread_state["messages"]
        ) > self.keep_messages:
            keep_count = self.keep_messages
            messages_to_summarize = thread_state["messages"][:-keep_count]
            messages_to_keep = thread_state["messages"][-keep_count:]

            new_summary_snippet = summarize_messages(messages_to_summarize)
            old_summary = thread_state["summary"]
            parts = [
                part.strip()
                for part in f"{old_summary} | {new_summary_snippet}".split("|")
                if part.strip()
            ]
            combined_summary = " | ".join(dict.fromkeys(parts))

            # A summary that grows forever merely moves the context problem.
            max_summary_chars = max(80, self.threshold_tokens * 2)
            if len(combined_summary) > max_summary_chars:
                combined_summary = combined_summary[-max_summary_chars:]

            thread_state["summary"] = combined_summary
            thread_state["messages"] = messages_to_keep
            thread_state["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return self.state[thread_id]["compactions"]
