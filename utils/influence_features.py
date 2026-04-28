from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple, Union

try:
    import jieba
except ImportError:  # pragma: no cover - optional for lightweight offline usage
    jieba = None


TimestampValue = Union[str, int, float, datetime]


PROFILE_LEVEL_MAP = {
    "低": 0.0,
    "较低": 0.25,
    "中等": 0.5,
    "较高": 0.75,
    "高": 1.0,
}

POSITIVE_TERMS = {
    "支持",
    "赞",
    "赞成",
    "同意",
    "喜欢",
    "感谢",
    "开心",
    "幸福",
    "加油",
    "厉害",
    "不错",
    "好",
    "great",
    "good",
    "support",
    "agree",
    "thanks",
    "love",
    "like",
}

NEGATIVE_TERMS = {
    "反对",
    "讨厌",
    "垃圾",
    "失望",
    "痛心",
    "愤怒",
    "气愤",
    "谣言",
    "无耻",
    "坏",
    "差",
    "悲",
    "angry",
    "hate",
    "bad",
    "terrible",
    "false",
    "oppose",
}

REPOST_MARKERS = {"转发微博", "轉發微博", "repost", "rt"}
STOP_TOKENS = {"", " ", "\n", "\t", "…", ".", ",", "，", "。", "！", "?", "？", ":", "：", "/", "//"}


def parse_timestamp(value: TimestampValue) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value))
    if isinstance(value, str):
        try:
            return datetime.strptime(value, "%Y-%m-%d-%H:%M:%S")
        except ValueError:
            return datetime.fromtimestamp(float(value))
    raise TypeError(f"Unsupported timestamp type: {type(value).__name__}")


def seconds_between(src_time: TimestampValue, tgt_time: TimestampValue) -> float:
    return (parse_timestamp(tgt_time) - parse_timestamp(src_time)).total_seconds()


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def tokenize_text(text: str) -> List[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []

    if jieba is not None:
        raw_tokens = [token.strip() for token in jieba.cut(normalized)]
    else:  # pragma: no cover - fallback path
        raw_tokens = re.findall(r"\w+|[\u4e00-\u9fff]", normalized)

    return [token for token in raw_tokens if token and token not in STOP_TOKENS]


def text_jaccard_similarity(text_a: str, text_b: str) -> float:
    tokens_a = set(tokenize_text(text_a))
    tokens_b = set(tokenize_text(text_b))
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return len(tokens_a & tokens_b) / len(union)


def sentiment_polarity(text: str) -> float:
    normalized = normalize_text(text)
    if not normalized:
        return 0.0

    score = 0.0
    for marker in REPOST_MARKERS:
        if marker in normalized:
            score += 0.2

    for term in POSITIVE_TERMS:
        if term in normalized:
            score += 1.0
    for term in NEGATIVE_TERMS:
        if term in normalized:
            score -= 1.0

    if score == 0.0:
        return 0.0
    return max(-1.0, min(1.0, score / max(1.0, abs(score))))


def sentiment_alignment_score(text_a: str, text_b: str) -> float:
    polarity_a = sentiment_polarity(text_a)
    polarity_b = sentiment_polarity(text_b)
    return 1.0 - abs(polarity_a - polarity_b) / 2.0


def sentiment_label(text: str) -> str:
    polarity = sentiment_polarity(text)
    if polarity > 0.2:
        return "positive"
    if polarity < -0.2:
        return "negative"
    return "neutral"


def map_profile_level(value: str, default: float = 0.5) -> float:
    if value is None:
        return default
    return PROFILE_LEVEL_MAP.get(str(value).strip(), default)


def profile_affinity_score(profile: Mapping[str, str]) -> float:
    influence = map_profile_level(profile.get("# influence ability"))
    activity = map_profile_level(profile.get("# active level"))
    return (influence + activity) / 2.0


def temporal_gap_score(src_time: TimestampValue, tgt_time: TimestampValue, max_positive_delta_seconds: float) -> float:
    delta_seconds = seconds_between(src_time, tgt_time)
    if delta_seconds <= 0:
        return 0.0
    if max_positive_delta_seconds <= 0:
        return 1.0
    return max(0.0, min(1.0, 1.0 - math.log1p(delta_seconds) / math.log1p(max_positive_delta_seconds)))


def cascade_max_positive_delta(timestamp_lookup: Mapping[str, TimestampValue]) -> float:
    if not timestamp_lookup:
        return 0.0
    parsed = [parse_timestamp(value) for value in timestamp_lookup.values()]
    if not parsed:
        return 0.0
    delta = (max(parsed) - min(parsed)).total_seconds()
    return max(0.0, delta)


def aggregate_feature_means(weighted_edges: Sequence[Mapping[str, object]]) -> Dict[str, float]:
    counters: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for edge in weighted_edges:
        features = edge.get("features", {})
        if not isinstance(features, Mapping):
            continue
        for key, value in features.items():
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            counters[key] = counters.get(key, 0.0) + numeric
            counts[key] = counts.get(key, 0) + 1
    return {key: counters[key] / counts[key] for key in counters if counts.get(key)}


def weighted_edge_feature_importance(records: Sequence[Mapping[str, object]]) -> Dict[str, float]:
    totals: Counter = Counter()
    counts: Counter = Counter()
    for record in records:
        for edge in record.get("bias_att_weighted", []):
            features = edge.get("features", {})
            if not isinstance(features, Mapping):
                continue
            for key, value in features.items():
                try:
                    totals[key] += float(value)
                    counts[key] += 1
                except (TypeError, ValueError):
                    continue
    return {key: totals[key] / counts[key] for key in totals if counts[key]}

