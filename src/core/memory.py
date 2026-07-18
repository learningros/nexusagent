"""
三层记忆系统：STM（短期记忆）/ MTM（中期记忆）/ LTM（长期记忆）。

设计原则：
- STM: 内存中的最近对话记录，FIFO 淘汰
- MTM: JSON 文件持久化的课题摘要
- LTM: JSON 文件持久化的用户画像和偏好
"""

from __future__ import annotations

import json
import logging
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

from .config import get_config

logger = logging.getLogger(__name__)


@dataclass
class MemoryEntry:
    """单条记忆条目"""
    content: str
    memory_type: str  # "conversation", "topic", "fact", "preference"
    timestamp: float = 0.0
    topic: str = ""
    source: str = ""  # 来源（如 "user", "agent", "tool"）

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "memory_type": self.memory_type,
            "timestamp": self.timestamp,
            "topic": self.topic,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryEntry":
        return cls(
            content=data.get("content", ""),
            memory_type=data.get("memory_type", "fact"),
            timestamp=data.get("timestamp", 0.0),
            topic=data.get("topic", ""),
            source=data.get("source", ""),
        )


class ShortTermMemory:
    """
    短期记忆（STM）。

    维护最近 N 轮对话的上下文，FIFO 淘汰策略。
    存储在内存中，会话结束后清空。
    """

    def __init__(self, max_rounds: int = 5):
        self._max_rounds = max_rounds
        self._entries: deque[MemoryEntry] = deque(maxlen=max_rounds)
        logger.info("STM 初始化: max_rounds=%d", max_rounds)

    def add(self, content: str, source: str = "user") -> None:
        """添加一条短期记忆"""
        import time
        entry = MemoryEntry(
            content=content,
            memory_type="conversation",
            timestamp=time.time(),
            source=source,
        )
        self._entries.append(entry)

    def get_recent(self, n: int = 3) -> list[MemoryEntry]:
        """获取最近 n 条记忆"""
        return list(self._entries)[-n:]

    def get_context_text(self, n: int = 3) -> str:
        """获取最近 n 条记忆的文本表示，用于注入提示词"""
        recent = self.get_recent(n)
        if not recent:
            return ""
        lines = ["## 近期对话历史"]
        for e in recent:
            role = "用户" if e.source == "user" else "Agent"
            lines.append(f"{role}: {e.content[:200]}")
        return "\n".join(lines)

    def clear(self) -> None:
        """清空短期记忆"""
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


class MediumTermMemory:
    """
    中期记忆（MTM）。

    存储跨会话的课题摘要和阶段性成果。
    基于 JSON 文件持久化，按 topic 组织。
    """

    def __init__(self, storage_path: str):
        self._path = storage_path
        self._topics: dict[str, list[MemoryEntry]] = {}
        self._load()
        logger.info("MTM 初始化: topics=%d, path=%s", len(self._topics), storage_path)

    def _load(self) -> None:
        """从文件加载"""
        if os.path.exists(self._path):
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for topic, entries_data in data.items():
                    self._topics[topic] = [
                        MemoryEntry.from_dict(e) for e in entries_data
                    ]
            except (json.JSONDecodeError, IOError) as e:
                logger.warning("MTM 加载失败: %s", e)

    def _save(self) -> None:
        """保存到文件"""
        try:
            os.makedirs(os.path.dirname(self._path), exist_ok=True)
            data = {
                topic: [e.to_dict() for e in entries]
                for topic, entries in self._topics.items()
            }
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except IOError as e:
            logger.error("MTM 保存失败: %s", e)

    def add(self, content: str, topic: str, memory_type: str = "topic") -> None:
        """添加一条中期记忆"""
        import time
        entry = MemoryEntry(
            content=content,
            memory_type=memory_type,
            timestamp=time.time(),
            topic=topic,
        )
        if topic not in self._topics:
            self._topics[topic] = []
        self._topics[topic].append(entry)
        # 限制每个 topic 的条目数
        if len(self._topics[topic]) > 20:
            self._topics[topic] = self._topics[topic][-20:]
        self._save()
        logger.info("MTM 添加: topic=%s, len=%d", topic, len(self._topics[topic]))

    def get_by_topic(self, topic: str) -> list[MemoryEntry]:
        """获取指定 topic 的记忆"""
        return self._topics.get(topic, [])

    def search(self, keyword: str) -> list[MemoryEntry]:
        """简单关键词搜索"""
        results = []
        for entries in self._topics.values():
            for e in entries:
                if keyword.lower() in e.content.lower():
                    results.append(e)
        return results

    def list_topics(self) -> list[str]:
        """列出所有 topic"""
        return list(self._topics.keys())

    def get_summary(self, topic: str) -> str:
        """获取指定 topic 的摘要文本"""
        entries = self.get_by_topic(topic)
        if not entries:
            return ""
        lines = [f"## 关于 '{topic}' 的历史记录"]
        for e in entries[-5:]:
            lines.append(f"- {e.content[:150]}")
        return "\n".join(lines)


class LongTermMemory:
    """
    长期记忆（LTM）。

    存储用户画像、偏好、技能使用模式等。
    基于 JSON 文件持久化。
    """

    def __init__(self, storage_path: str):
        self._path = storage_path
        self._profile: dict[str, Any] = {}
        self._experiences: list[MemoryEntry] = []
        self._load()
        logger.info("LTM 初始化: path=%s", storage_path)

    def _load(self) -> None:
        """从文件加载"""
        if os.path.exists(self._path):
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._profile = data.get("profile", {})
                self._experiences = [
                    MemoryEntry.from_dict(e) for e in data.get("experiences", [])
                ]
            except (json.JSONDecodeError, IOError) as e:
                logger.warning("LTM 加载失败: %s", e)

    def _save(self) -> None:
        """保存到文件"""
        try:
            os.makedirs(os.path.dirname(self._path), exist_ok=True)
            data = {
                "profile": self._profile,
                "experiences": [e.to_dict() for e in self._experiences],
            }
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except IOError as e:
            logger.error("LTM 保存失败: %s", e)

    def set_profile(self, key: str, value: Any) -> None:
        """设置用户画像项"""
        self._profile[key] = value
        self._save()

    def get_profile(self, key: str, default: Any = None) -> Any:
        """获取用户画像项"""
        return self._profile.get(key, default)

    def get_profile_text(self) -> str:
        """获取用户画像文本，用于注入提示词"""
        if not self._profile:
            return ""
        lines = ["## 用户画像"]
        for k, v in self._profile.items():
            lines.append(f"- {k}: {v}")
        return "\n".join(lines)

    def add_experience(self, content: str, memory_type: str = "lesson") -> None:
        """添加经验/教训"""
        import time
        entry = MemoryEntry(
            content=content,
            memory_type=memory_type,
            timestamp=time.time(),
        )
        self._experiences.append(entry)
        # 限制条目数
        if len(self._experiences) > 50:
            self._experiences = self._experiences[-50:]
        self._save()

    def get_relevant_experiences(self, keyword: str, n: int = 3) -> list[MemoryEntry]:
        """获取与关键词相关的经验"""
        matched = [e for e in self._experiences if keyword.lower() in e.content.lower()]
        return matched[-n:]

    def get_experiences_text(self, keyword: str = "") -> str:
        """获取经验文本"""
        entries = self.get_relevant_experiences(keyword) if keyword else self._experiences[-3:]
        if not entries:
            return ""
        lines = ["## 历史经验"]
        for e in entries:
            lines.append(f"- {e.content[:150]}")
        return "\n".join(lines)


class MemoryManager:
    """
    记忆管理器：统一管理 STM / MTM / LTM。

    对外提供统一的记忆读写接口，内部按层级处理。
    """

    def __init__(self):
        self._config = get_config()
        self._stm = ShortTermMemory(max_rounds=self._config.stm_max_rounds)
        self._mtm = MediumTermMemory(storage_path=self._config.mtm_storage_path)
        self._ltm = LongTermMemory(storage_path=self._config.ltm_storage_path)
        logger.info("MemoryManager 初始化完成")

    # --- STM 接口 ---
    def add_to_stm(self, content: str, source: str = "user") -> None:
        self._stm.add(content, source)

    def get_stm_context(self) -> str:
        return self._stm.get_context_text()

    def clear_stm(self) -> None:
        self._stm.clear()

    # --- MTM 接口 ---
    def add_to_mtm(self, content: str, topic: str) -> None:
        self._mtm.add(content, topic)

    def get_mtm_context(self, topic: str) -> str:
        return self._mtm.get_summary(topic)

    def search_mtm(self, keyword: str) -> list[MemoryEntry]:
        return self._mtm.search(keyword)

    # --- LTM 接口 ---
    def set_profile(self, key: str, value: Any) -> None:
        self._ltm.set_profile(key, key, value)

    def get_profile(self, key: str, default: Any = None) -> Any:
        return self._ltm.get_profile(key, default)

    def add_experience(self, content: str) -> None:
        self._ltm.add_experience(content)

    def get_ltm_context(self, keyword: str = "") -> str:
        """获取 LTM 上下文（画像 + 相关经验）"""
        parts = []
        profile = self._ltm.get_profile_text()
        if profile:
            parts.append(profile)
        experiences = self._ltm.get_experiences_text(keyword)
        if experiences:
            parts.append(experiences)
        return "\n\n".join(parts)

    # --- 统一上下文构建 ---
    def build_context(self, topic: str = "") -> str:
        """
        构建完整的记忆上下文，用于注入 LLM 提示词。

        包含：短期记忆 + 中期记忆（指定 topic）+ 长期记忆
        """
        parts = []

        stm = self._stm.get_context_text()
        if stm:
            parts.append(stm)

        if topic:
            mtm = self._mtm.get_summary(topic)
            if mtm:
                parts.append(mtm)

        ltm = self._ltm.get_profile_text()
        if ltm:
            parts.append(ltm)

        experiences = self._ltm.get_experiences_text(keyword=topic)
        if experiences:
            parts.append(experiences)

        return "\n\n".join(parts)

    def record_interaction(self, user_input: str, agent_output: str, topic: str = "") -> None:
        """
        记录一次完整的交互。

        自动添加到 STM，如果内容较长或重要则同时添加到 MTM。
        """
        self._stm.add(user_input, source="user")
        self._stm.add(agent_output, source="agent")

        # 如果指定了 topic，同时记录到 MTM
        if topic:
            self._mtm.add(f"用户: {user_input}\nAgent: {agent_output[:300]}", topic)


# 全局记忆管理器单例
_memory_manager: Optional[MemoryManager] = None


def get_memory_manager() -> MemoryManager:
    """获取全局记忆管理器单例"""
    global _memory_manager
    if _memory_manager is None:
        _memory_manager = MemoryManager()
    return _memory_manager


def reset_memory_manager() -> None:
    """重置全局单例（用于测试或清除状态）"""
    global _memory_manager
    _memory_manager = None