"""Choose images before either backend serializes the conversation.

Keep the run's input drawings, then the newest other images. Replace older
images with omission notices in message copies; saved transcripts keep theirs.
"""

import logging
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import BaseMessage

logger = logging.getLogger(__name__)

# The block id the prompt gives the input drawings it attaches.
INPUT_IMAGE_ID = "input_drawing"
# The block id render feedback gives the images it attaches.
FEEDBACK_IMAGE_ID = "render_feedback"


def _is_image(part: Any) -> bool:
    # ArtifactPresenter uses LangChain blocks; load_image uses OpenAI blocks.
    return isinstance(part, dict) and part.get("type") in {"image", "image_url"}


def _batch_start(groups: Sequence[tuple[int, bool]], room: int) -> int:
    """The first kept group, replaying every overflow from the oldest group.

    Groups are each message's (image count, carries render feedback). An
    overflow keeps the newest render feedback and what follows it, or without
    one that fits, the newest groups within half the room.
    """
    start, total = 0, 0
    for newest, (size, _) in enumerate(groups):
        total += size
        if total <= room:
            continue
        feedback = [i for i in range(start + 1, newest + 1) if groups[i][1]]
        kept = feedback[-1] if feedback else None
        if kept is None or sum(s for s, _ in groups[kept : newest + 1]) > room:
            kept, held = newest, size
            while kept > start and held + groups[kept - 1][0] <= room // 2:
                kept -= 1
                held += groups[kept][0]
        start = kept
        total = sum(s for s, _ in groups[start : newest + 1])
    return start


def trim_image_history(
    messages: Sequence[BaseMessage],
    limit: int | None,
    *,
    strict: bool = False,
    batch: bool = False,
) -> list[BaseMessage]:
    """Limit request images to the input drawings and the newest others.

    ``None`` disables pruning. With ``strict=True`` (OpenRouter's hard limit),
    input drawings alone exceeding the limit are an error. With ``batch=True``
    images are dropped whole messages at a time, only when the limit is passed
    again, so requests between drops differ only at their end.
    """
    outgoing = list(messages)
    if limit is None:
        return outgoing

    # Image locations oldest-first.
    inputs, others = [], []
    groups: list[tuple[int, bool]] = []
    for message_index, message in enumerate(messages):
        if not isinstance(message.content, list):
            continue
        size, feedback = 0, False
        for part_index, part in enumerate(message.content):
            if _is_image(part):
                is_input = part.get("id") == INPUT_IMAGE_ID
                (inputs if is_input else others).append((message_index, part_index))
                if not is_input:
                    size += 1
                    feedback |= part.get("id") == FEEDBACK_IMAGE_ID
        if size:
            groups.append((size, feedback))
    if strict and len(inputs) > limit:
        raise ValueError(
            f"Input drawings ({len(inputs)}) exceed image_history_limit ({limit}); "
            "none were dropped."
        )

    # Remove oldest images first; clone only content lists we actually change.
    room = max(0, limit - len(inputs))
    if batch:
        start = _batch_start(groups, room)
        dropped = sum(size for size, _ in groups[:start])
        omitted = dropped + max(0, len(others) - dropped - room)
    else:
        omitted = max(0, len(others) - room)
    copied: dict[int, list[Any]] = {}
    for message_index, part_index in others[:omitted]:
        original = messages[message_index]
        if message_index not in copied:
            copied[message_index] = list(original.content)
            outgoing[message_index] = original.model_copy(
                update={"content": copied[message_index]}
            )
        copied[message_index][part_index] = {
            "type": "text",
            "text": "Image omitted from this request.",
        }
    logger.info(
        "Image history: %s -> %s images (%s input drawings)",
        len(inputs) + len(others),
        len(inputs) + len(others) - omitted,
        len(inputs),
    )
    return outgoing
