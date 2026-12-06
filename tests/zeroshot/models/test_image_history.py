from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.messages.content import create_image_block

from zeroshot.pipeline.models.image_history import (
    FEEDBACK_IMAGE_ID,
    INPUT_IMAGE_ID,
    trim_image_history,
)


def _drawing() -> HumanMessage:
    return HumanMessage(
        content=[
            create_image_block(
                url="https://example.test/drawing.png", id=INPUT_IMAGE_ID
            )
        ]
    )


def _loaded(name: str) -> ToolMessage:
    return ToolMessage(
        content=[
            {
                "type": "image_url",
                "image_url": {"url": f"https://example.test/{name}.png"},
            }
        ],
        tool_call_id=f"call_{name}",
    )


def _feedback(*names: str) -> HumanMessage:
    return HumanMessage(
        content=[
            create_image_block(
                url=f"https://example.test/{name}.png", id=FEEDBACK_IMAGE_ID
            )
            for name in names
        ]
    )


def _shown(messages: list[BaseMessage]) -> list[str]:
    urls = []
    for message in messages:
        for part in message.content if isinstance(message.content, list) else []:
            if part.get("type") == "image":
                urls.append(part["url"].rsplit("/", 1)[-1].removesuffix(".png"))
            elif part.get("type") == "image_url":
                urls.append(
                    part["image_url"]["url"].rsplit("/", 1)[-1].removesuffix(".png")
                )
    return urls


def test_without_render_feedback_an_overflow_keeps_the_newest_half_of_the_room() -> (
    None
):
    history: list[BaseMessage] = [_drawing()]
    omitted = []
    for n in range(10):
        history.append(_loaded(f"crop{n}"))
        shown = _shown(trim_image_history(history, 6, batch=True))
        omitted.append(n + 2 - len(shown))

    assert omitted == [0, 0, 0, 0, 0, 4, 4, 4, 4, 8]
    assert shown == ["drawing", "crop8", "crop9"]


def test_between_overflows_each_request_only_adds_to_the_previous_one() -> None:
    history: list[BaseMessage] = [_drawing()]
    previous: list[BaseMessage] = []
    changed_at = []
    for n in range(10):
        history.append(_loaded(f"crop{n}"))
        sent = trim_image_history(history, 6, batch=True)
        if [m.model_dump() for m in sent[: len(previous)]] != [
            m.model_dump() for m in previous
        ]:
            changed_at.append(n)
        previous = sent

    assert changed_at == [5, 9]


def test_an_overflow_keeps_the_newest_render_feedback_and_what_follows() -> None:
    history = [
        _drawing(),
        _loaded("crop0"),
        _loaded("crop1"),
        _feedback("front", "top"),
        _loaded("crop2"),
        _loaded("crop3"),
    ]

    shown = _shown(trim_image_history(history, 6, batch=True))

    assert shown == ["drawing", "front", "top", "crop2", "crop3"]


def test_render_feedback_larger_than_the_room_keeps_its_newest_images() -> None:
    history = [_drawing(), _loaded("crop0"), _feedback("front", "top", "right")]

    shown = _shown(trim_image_history(history, 3, batch=True))

    assert shown == ["drawing", "top", "right"]


def test_without_batch_each_request_over_the_limit_drops_the_oldest_image() -> None:
    history = [_drawing(), *[_loaded(f"crop{n}") for n in range(7)]]

    shown = _shown(trim_image_history(history, 6, batch=False))

    assert shown == ["drawing", "crop2", "crop3", "crop4", "crop5", "crop6"]
