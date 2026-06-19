from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


def make_config(tmp_path: Path) -> LabConfig:
    """Build an isolated config for tests."""
    from config import LabConfig
    from model_provider import ProviderConfig

    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(__file__).resolve().parent.parent / "data"

    return LabConfig(
        base_dir=tmp_path,
        data_dir=data_dir,
        state_dir=state_dir,
        compact_threshold_tokens=25,  # low threshold to trigger easily
        compact_keep_messages=2,
        model=ProviderConfig(
            provider="gemini", model_name="gemini-1.5-flash", temperature=0.0
        ),
        judge_model=ProviderConfig(
            provider="gemini", model_name="gemini-1.5-flash", temperature=0.0
        ),
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, and edited."""
    config = make_config(tmp_path)
    from memory_store import UserProfileStore

    store = UserProfileStore(config.state_dir / "profiles")
    user_id = "test_user"

    # Test path resolution
    path = store.path_for(user_id)
    assert path.name == "test_user.md"

    # Test read default profile
    default_text = store.read_text(user_id)
    assert "Profile for test_user" in default_text

    # Test write profile
    store.write_text(user_id, "# User Profile\n- Tên: DũngCT\n")
    assert "DũngCT" in store.read_text(user_id)
    assert store.file_size(user_id) > 0

    # Test edit profile
    changed = store.edit_text(user_id, "DũngCT", "DũngCT MLOps")
    assert changed is True
    assert "DũngCT MLOps" in store.read_text(user_id)

    # Test failed edit
    changed_fail = store.edit_text(user_id, "nonexistent", "new")
    assert changed_fail is False


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction."""
    config = make_config(tmp_path)
    from memory_store import CompactMemoryManager

    manager = CompactMemoryManager(
        threshold_tokens=config.compact_threshold_tokens,
        keep_messages=config.compact_keep_messages,
    )

    thread_id = "test_thread"

    # Append message 1 (approx 20 tokens)
    msg1 = "Day la tin nhan dau tien trong cuoc tro chuyen rat la dai nay."
    # Append message 2 (approx 20 tokens)
    msg2 = "Day la tin nhan thu hai nham muc dich thiet lap lich su."
    # Append message 3 (approx 20 tokens) - triggers compaction
    msg3 = "Tin nhan thu ba se lam vuot nguong compact token da dat san."

    manager.append(thread_id, "user", msg1)
    manager.append(thread_id, "assistant", msg2)
    assert manager.compaction_count(thread_id) == 0

    manager.append(thread_id, "user", msg3)
    assert manager.compaction_count(thread_id) > 0

    ctx = manager.context(thread_id)
    assert len(ctx["messages"]) == 2  # should keep last 2 messages
    assert len(ctx["summary"]) > 0  # summary contains old text


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across sessions and baseline does not."""
    config = make_config(tmp_path)

    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    user_id = "dungct_test"
    thread_1 = "thread_1"
    thread_2 = "thread_2"

    # Session 1: Introduce name
    baseline.reply(user_id, thread_1, "Chào bạn, mình tên là DũngCT.")
    advanced.reply(user_id, thread_1, "Chào bạn, mình tên là DũngCT.")

    # Session 2: Ask recall in a new thread
    res_base = baseline.reply(user_id, thread_2, "Tên mình là gì?")
    res_adv = advanced.reply(user_id, thread_2, "Tên mình là gì?")

    assert "DũngCT" not in res_base["content"]
    assert "DũngCT" in res_adv["content"]


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""
    config = make_config(tmp_path)

    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    user_id = "dungct_stress_test"
    thread_id = "thread_long"

    long_messages = [
        "NASA công bố bốn thành viên prime crew cho nhiệm vụ bay quanh Mặt Trăng năm 2027.",
        "NASA Artemis III là bước cần thiết trước Artemis IV hoàn tất tích hợp quỹ đạo.",
        "BC energy plan dự báo nhu cầu điện tăng 20% vào năm 2030 và 50% vào năm 2050.",
        "BC energy plan Power Smart 2.0 giúp tiết kiệm lượng điện cho 220 nghìn căn nhà.",
        "Tin tức BC energy plan cho mình góc nhìn về scale và efficiency trong vận hành.",
    ]

    baseline_prompt_tokens = []
    advanced_prompt_tokens = []

    for idx, msg in enumerate(long_messages):
        res_base = baseline.reply(user_id, f"base_{thread_id}", msg)
        res_adv = advanced.reply(user_id, f"adv_{thread_id}", msg)

        baseline_prompt_tokens.append(res_base["prompt_tokens"])
        advanced_prompt_tokens.append(res_adv["prompt_tokens"])

    assert advanced_prompt_tokens[-1] < baseline_prompt_tokens[-1]


def test_profile_correction_replaces_old_value(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)

    agent.reply("user", "one", "Mình đang ở Huế và làm backend engineer.")
    agent.reply(
        "user",
        "two",
        "Mình không còn làm backend engineer nữa, giờ chuyển sang MLOps engineer.",
    )

    facts = agent.profile_store.facts("user")
    assert facts["Nghề nghiệp"] == "MLOps engineer"


def test_recall_question_does_not_overwrite_profile(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)

    agent.reply("user", "one", "Mình tên là DũngCT.")
    before = agent.profile_store.read_text("user")
    agent.reply("user", "two", "Tên mình là gì?")

    assert agent.profile_store.read_text("user") == before


def test_name_extraction_stops_before_following_fact() -> None:
    from memory_store import extract_profile_updates

    facts = extract_profile_updates("Mình tên là Linh và đang làm MLOps engineer.")
    assert facts["name"] == "Linh"
    assert facts["profession"] == "MLOps engineer"


def test_compact_summary_is_bounded(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    from memory_store import CompactMemoryManager

    manager = CompactMemoryManager(threshold_tokens=25, keep_messages=2)
    for idx in range(30):
        manager.append("thread", "user", f"Tin nhắn dài số {idx} về NASA và MLOps.")

    summary = str(manager.context("thread")["summary"])
    assert len(summary) <= 80
    assert manager.compaction_count("thread") > 1


def test_low_confidence_fact_is_not_persisted(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)

    agent.reply("user", "one", "Có lẽ mình đang ở Huế, nhưng mình không chắc.")

    assert "Nơi ở" not in agent.profile_store.facts("user")


def test_conflict_history_keeps_replaced_value(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)

    agent.reply("user", "one", "Mình đang ở Huế.")
    agent.reply("user", "two", "Mình đính chính: hiện tại mình ở Đà Nẵng.")

    metadata = agent.profile_store.metadata("user")
    location = metadata["Nơi ở"]
    assert agent.profile_store.facts("user")["Nơi ở"] == "Đà Nẵng"
    assert location["confidence"] == 0.99
    assert location["history"][-1]["value"] == "Huế"


def test_memory_decay_excludes_stale_fact(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    store = AdvancedAgent(config, force_offline=True).profile_store
    old_timestamp = datetime.now(timezone.utc) - timedelta(days=120)

    store.upsert_facts(
        "user",
        {"Nơi ở": "Huế"},
        confidences={"Nơi ở": 0.9},
        source="Mình đang ở Huế.",
        updated_at=old_timestamp,
    )

    assert store.active_facts("user", max_age_days=90) == {}
    assert store.active_facts("user", max_age_days=0)["Nơi ở"] == "Huế"
