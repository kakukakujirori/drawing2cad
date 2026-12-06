import asyncio
import json
from typing import Any

import httpx
import pytest
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.messages.content import (
    create_image_block,
    create_text_block,
)
from langchain_core.outputs import ChatGenerationChunk
from openrouter.errors import OpenRouterError
from pydantic import BaseModel

from zeroshot.pipeline.models.image_history import INPUT_IMAGE_ID
from zeroshot.pipeline.models.openrouter import ChatOpenRouter
from zeroshot.pipeline.workflow import create_agent


def _delta(text: str, fmt: str | None = "unknown") -> ChatGenerationChunk:
    """One streamed reasoning delta as langchain-openrouter builds it."""
    return ChatGenerationChunk(
        message=AIMessageChunk(
            content="",
            additional_kwargs={
                "reasoning_content": text,
                "reasoning_details": [
                    {
                        "type": "reasoning.text",
                        "format": fmt,
                        "index": 0,
                        "text": text,
                    }
                ],
            },
        )
    )


def _model(
    monkeypatch: pytest.MonkeyPatch,
    deltas: list[tuple[str, str | None]],
) -> Any:
    model = ChatOpenRouter(model="test", api_key="EMPTY")
    monkeypatch.setattr(
        type(model).__mro__[1],
        "_stream",
        lambda *_args, **_kwargs: iter([_delta(t, f) for t, f in deltas]),
    )
    return model


def _merged(model: Any) -> Any:
    merged = None
    for chunk in model._stream([], None, None):
        merged = chunk if merged is None else merged + chunk
    assert merged is not None
    return merged


def test_merged_stream_keeps_one_format(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(
        monkeypatch, [("a ", "unknown"), ("b ", "unknown"), ("c", "unknown")]
    )

    merged = _merged(model)

    (detail,) = merged.message.additional_kwargs["reasoning_details"]
    assert detail["format"] == "unknown"
    assert detail["text"] == "a b c"
    assert merged.message.additional_kwargs["reasoning_content"] == "a b c"


def test_a_null_first_format_is_still_filled_in_by_a_later_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dropping the repeats must not drop the value that replaces a null.

    `merge_dicts` lets a later value stand in for a `None` one, and the API
    refuses a null `format` as a string that is not a string.
    """
    model = _model(monkeypatch, [("a ", None), ("b ", "unknown"), ("c", "unknown")])

    merged = _merged(model)

    (detail,) = merged.message.additional_kwargs["reasoning_details"]
    assert detail["format"] == "unknown"
    assert detail["text"] == "a b c"


class _Echo(BaseModel):
    value: str


class _Answer(BaseModel):
    done: bool


@pytest.mark.parametrize("supports_forced_tool_choice", [True, False])
def test_a_call_is_forced_only_when_the_answer_is_the_one_tool_left(
    supports_forced_tool_choice: bool,
) -> None:
    """Forced to pick among several tools, GLM submitted near-empty answers."""
    model = ChatOpenRouter(
        model="test",
        api_key="EMPTY",
        supports_forced_tool_choice=supports_forced_tool_choice,
    )

    working: Any = model.bind_tools([_Echo, _Answer], tool_choice="any")
    final: Any = model.bind_tools([_Answer], tool_choice="any")

    assert working.kwargs["tool_choice"] == "auto"
    assert final.kwargs["tool_choice"] == (
        "required" if supports_forced_tool_choice else "auto"
    )


@pytest.mark.parametrize(
    "tool_choice",
    [
        "any",
        "required",
        True,
        "_Answer",
        {"type": "function", "function": {"name": "_Answer"}},
    ],
)
def test_forced_choices_use_auto_when_the_provider_does_not_support_them(
    tool_choice,
) -> None:
    model = ChatOpenRouter(
        model="test", api_key="EMPTY", supports_forced_tool_choice=False
    )

    bound: Any = model.bind_tools([_Answer], tool_choice=tool_choice)

    assert bound.kwargs["tool_choice"] == "auto"


def test_auto_tool_choice_still_validates_and_retries_final_submissions() -> None:
    """Exercise the actual SDK payload and agent validation without network calls."""
    sent = []
    responses = [
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "unadvertised",
                    "type": "function",
                    "function": {"name": "run_shell", "arguments": "{}"},
                }
            ]
        },
        {"content": "Done."},
    ] + [
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": f"submission-{i}",
                    "type": "function",
                    "function": {"name": "_Answer", "arguments": json.dumps(args)},
                }
            ]
        }
        for i, args in enumerate(({}, {"done": True}))
    ]

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["model"] == "minimax/minimax-m3.1-flash"
        assert payload["provider"] == {
            "order": ["MiniMax"],
            "allow_fallbacks": False,
        }
        assert payload["tool_choice"] == "auto"
        assert [item["function"]["name"] for item in payload["tools"]] == ["_Answer"]
        assert "supports_forced_tool_choice" not in payload
        delta = responses[len(sent)]
        sent.append(payload)
        chunk = {
            "id": f"offline-{len(sent)}",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", **delta},
                    "finish_reason": "tool_calls" if "tool_calls" in delta else "stop",
                }
            ],
        }
        return httpx.Response(
            200,
            text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    model = ChatOpenRouter(
        model="minimax/minimax-m3.1-flash",
        api_key="EMPTY",
        supports_forced_tool_choice=False,
        openrouter_provider={"order": ["MiniMax"], "allow_fallbacks": False},
        streaming=True,
        max_retries=0,
    )
    model.client.sdk_configuration.client = httpx.Client(
        transport=httpx.MockTransport(respond)
    )
    agent = create_agent(
        "coder",
        model,
        [],
        output_schema=_Answer,
        response_format_strategy="tool",
        max_turns=1,
        model_call_retries=3,
    )

    result = agent.invoke({"messages": [HumanMessage(content="Submit your answer.")]})

    assert len(sent) == 4
    assert result["structured_response"] == _Answer(done=True)
    assert result["current_turn"] == result["total_turns"] == 1
    assert "not available on this turn: run_shell" in json.dumps(sent[1]["messages"])
    assert "text without a tool call" in json.dumps(sent[2]["messages"])
    assert "field 'done' is required" in json.dumps(sent[3]["messages"])


def test_payload_sends_reasoning_once() -> None:
    model = ChatOpenRouter(model="test", api_key="EMPTY")
    message = AIMessage(
        content="",
        additional_kwargs={
            "reasoning_content": "a b c",
            "reasoning_details": [
                {"type": "reasoning.text", "format": "unknown", "text": "a b c"}
            ],
        },
    )

    (message_dict,), _ = model._create_message_dicts([message], None)

    assert "reasoning" not in message_dict
    assert message_dict["reasoning_details"][0]["text"] == "a b c"


def test_payload_keeps_reasoning_without_detail_text() -> None:
    model = ChatOpenRouter(model="test", api_key="EMPTY")
    message = AIMessage(
        content="",
        additional_kwargs={
            "reasoning_content": "a b c",
            "reasoning_details": [{"type": "reasoning.encrypted", "data": "xx"}],
        },
    )

    (message_dict,), _ = model._create_message_dicts([message], None)

    assert message_dict["reasoning"] == "a b c"


def test_payload_leaves_out_a_null_detail_field() -> None:
    """A null in a string-typed field is refused as 422 when it goes back."""
    model = ChatOpenRouter(model="test", api_key="EMPTY")
    message = AIMessage(
        content="",
        additional_kwargs={
            "reasoning_details": [
                {"type": "reasoning.text", "format": None, "text": "a b c"}
            ],
        },
    )

    (message_dict,), _ = model._create_message_dicts([message], None)

    (detail,) = message_dict["reasoning_details"]
    assert "format" not in detail
    assert detail["text"] == "a b c"


def _failing_model(monkeypatch: pytest.MonkeyPatch) -> Any:
    model = ChatOpenRouter(model="test", api_key="EMPTY")

    def _raise(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("... Input should be a valid string (code: 422)")
        yield  # pragma: no cover - a generator that only ever raises

    monkeypatch.setattr(type(model).__mro__[1], "_stream", _raise)
    return model


def _error_of(model: Any, message: AIMessage) -> str:
    with pytest.raises(ValueError) as raised:
        list(model._stream([message], None, None))
    return str(raised.value)


def test_a_rejected_request_names_a_null_the_repairs_left_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The nulls that are stripped sit at the top of a detail, so one nested
    inside it survives to the wire and is what the rejection is about."""
    model = _failing_model(monkeypatch)
    message = AIMessage(
        content="",
        additional_kwargs={
            "reasoning_details": [
                {"type": "reasoning.text", "text": "a", "extras": {"format": None}}
            ],
        },
    )

    assert "messages[0].reasoning_details[0].extras.format" in _error_of(model, message)


def test_a_rejected_request_names_content_that_is_not_a_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _failing_model(monkeypatch)
    message = AIMessage(content=[{"type": "text", "text": "a"}])

    assert "messages[0].content is list" in _error_of(model, message)


def test_a_rejection_with_nothing_to_blame_is_left_as_it_was(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _failing_model(monkeypatch)

    error = _error_of(model, AIMessage(content="a"))

    assert error == "... Input should be a valid string (code: 422)"


_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}


def test_payload_leaves_out_the_block_id_langchain_stamps_on_a_part() -> None:
    """Fireworks types a content part by its fields and refuses the extra one."""
    model = ChatOpenRouter(model="test", api_key="EMPTY")
    message = HumanMessage(
        content=[
            create_text_block("a sheet"),
            create_image_block(base64="QUJD", mime_type="image/png"),
        ]
    )

    (message_dict,), _ = model._create_message_dicts([message], None)

    assert all("id" not in part for part in message_dict["content"])
    assert message_dict["content"][0] == {"type": "text", "text": "a sheet"}


def test_payload_carries_a_tool_image_in_a_user_message_after_it() -> None:
    """A tool result is typed as a string, so DeepInfra refuses an image in one."""
    model = ChatOpenRouter(model="test", api_key="EMPTY")
    messages = [
        ToolMessage(content=[_IMAGE], tool_call_id="1"),
        HumanMessage(content="what is it"),
    ]

    dicts, _ = model._create_message_dicts(messages, None)

    result, carrier, question = dicts
    assert isinstance(result["content"], str)
    assert "Loaded 1 image" in result["content"]
    assert carrier["role"] == "user"
    assert carrier["content"][1] == _IMAGE
    assert question["content"] == "what is it"


def test_the_images_of_parallel_tool_calls_arrive_after_the_last_result() -> None:
    """A result has to reach the turn that called for it before any other role,
    so two results in a row are not split by the message carrying their images."""
    model = ChatOpenRouter(model="test", api_key="EMPTY")
    messages = [
        ToolMessage(content=[_IMAGE], tool_call_id="1"),
        ToolMessage(content=[_IMAGE], tool_call_id="2"),
    ]

    dicts, _ = model._create_message_dicts(messages, None)

    assert [message_dict["role"] for message_dict in dicts] == [
        "tool",
        "tool",
        "user",
    ]
    assert len(dicts[2]["content"]) == 3


def test_a_tool_result_that_is_only_text_is_left_alone() -> None:
    model = ChatOpenRouter(model="test", api_key="EMPTY")

    dicts, _ = model._create_message_dicts(
        [ToolMessage(content="done", tool_call_id="1")], None
    )

    assert [message_dict["role"] for message_dict in dicts] == ["tool"]
    assert dicts[0]["content"] == "done"


def _image(name: str) -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {"url": f"https://example.test/{name}.png"},
    }


def _input_image(name: str) -> dict[str, Any]:
    return create_image_block(url=f"https://example.test/{name}.png", id=INPUT_IMAGE_ID)


@pytest.mark.parametrize(
    ("limit", "kept"), [(None, range(8)), (8, range(5, 8)), (1, range(0))]
)
def test_image_cap_keeps_sources_newest_images_and_complete_parallel_groups(
    limit, kept
):
    model = ChatOpenRouter(
        model="test",
        api_key="EMPTY",
        **({} if limit is None else {"image_history_limit": limit}),
    )
    assert model.image_history_limit == limit
    messages: list[BaseMessage] = [HumanMessage(content=[_input_image("source")])]
    for start in (0, 4):
        messages.append(
            AIMessage(
                content=f"Inspect group {start}.",
                tool_calls=[
                    {
                        "name": "load_image",
                        "args": {"image_path": f"{i}.png"},
                        "id": str(i),
                    }
                    for i in range(start, start + 4)
                ],
            )
        )
        messages.extend(
            ToolMessage(
                content=[{"type": "text", "text": f"Read {i}."}, _image(str(i))],
                tool_call_id=str(i),
            )
            for i in range(start, start + 4)
        )
    before = [message.model_dump() for message in messages]

    dicts, params = model._create_message_dicts(messages, None)

    urls = [
        part["image_url"]["url"]
        for message in dicts
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    ]
    assert urls == [
        _image(name)["image_url"]["url"] for name in ["source", *map(str, kept)]
    ]
    assert dicts[0]["content"] == [_image("source")]
    assert [message.model_dump() for message in messages] == before
    assert "image_history_limit" not in params
    assert "image_history_limit" not in model.model_kwargs
    for index, message in enumerate(dicts):
        if message["role"] == "assistant":
            calls = [call["id"] for call in message["tool_calls"]]
            results = dicts[index + 1 : index + 1 + len(calls)]
            assert [result["role"] for result in results] == ["tool"] * len(calls)
            assert [result["tool_call_id"] for result in results] == calls
    results = [message for message in dicts if message["role"] == "tool"]
    assert len(results) == 8
    for i, result in enumerate(results):
        assert isinstance(result["content"], str)
        assert f"Read {i}." in result["content"]
        assert ("Image omitted from this request." in result["content"]) == (
            i not in kept
        )
        assert "Loaded 0 images" not in result["content"]


def test_image_cap_retains_newest_parts_within_one_tool_result():
    model = ChatOpenRouter(model="test", api_key="EMPTY", image_history_limit=2)
    messages = [
        ToolMessage(
            content=[
                _image("old"),
                {"type": "text", "text": "Read all three."},
                _image("new"),
                _image("newest"),
            ],
            tool_call_id="images",
        )
    ]

    (result, carrier), _ = model._create_message_dicts(messages, None)

    assert result["tool_call_id"] == "images"
    assert "Read all three." in result["content"]
    assert "Image omitted from this request." in result["content"]
    assert "Loaded 2 images, attached below." in result["content"]
    assert carrier["content"][1:] == [_image("new"), _image("newest")]
    assert len(messages[0].content) == 4


def test_image_cap_refuses_to_drop_original_attachments():
    model = ChatOpenRouter(model="test", api_key="EMPTY", image_history_limit=1)
    message = HumanMessage(content=[_input_image("source_1"), _input_image("source_2")])
    before = message.model_dump()

    with pytest.raises(
        ValueError, match=r"Input drawings \(2\).*image_history_limit \(1\)"
    ):
        model._create_message_dicts([message], None)

    assert message.model_dump() == before


def test_image_cap_keeps_input_drawings_and_the_newest_images():
    model = ChatOpenRouter(model="test", api_key="EMPTY", image_history_limit=6)
    messages: list[BaseMessage] = [
        HumanMessage(
            content=[
                create_text_block("[Input artifacts]"),
                _input_image("source"),
            ]
        )
    ]
    for name in ("old", "middle", "latest"):
        messages.append(
            HumanMessage(
                content=[
                    {"type": "text", "text": "[Execution result]"},
                    *[
                        create_image_block(url=f"https://example.test/{name}{n}.png")
                        for n in range(3)
                    ],
                ]
            )
        )
    messages.append(
        AIMessage(
            content="Inspect",
            tool_calls=[
                {
                    "name": "load_image",
                    "args": {"image_path": f"/work/{n}.png"},
                    "id": str(n),
                }
                for n in range(6)
            ],
        )
    )
    messages.extend(
        ToolMessage(content=[_image(str(n))], tool_call_id=str(n)) for n in range(6)
    )
    messages.append(HumanMessage(content="[Execution result]\nBuild failed"))
    before = [message.model_dump() for message in messages]

    payload, _ = model._create_message_dicts(messages, None)
    kept = [
        part["image_url"]["url"]
        for message in payload
        for part in message.get("content", [])
        if isinstance(message.get("content"), list)
        and isinstance(part, dict)
        and part.get("type") == "image_url"
    ]
    assert kept == [
        _image(name)["image_url"]["url"] for name in ["source", "1", "2", "3", "4", "5"]
    ]
    assert [message.model_dump() for message in messages] == before
    assert "Image omitted from this request." == next(
        m["content"] for m in payload if m.get("tool_call_id") == "0"
    )
    original_call = next(
        call
        for message in payload
        for call in message.get("tool_calls", [])
        if call["id"] == "0"
    )
    assert json.loads(original_call["function"]["arguments"]) == {
        "image_path": "/work/0.png"
    }


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_image_cap_requires_a_positive_integer(limit):
    with pytest.raises(ValueError, match="image_history_limit"):
        ChatOpenRouter(model="test", api_key="EMPTY", image_history_limit=limit)


def _refusal(input_tokens: int) -> str:
    """An InferenceNet refusal as OpenRouter relays it."""
    total = input_tokens + 60000
    said = (
        "Requested token count exceeds the model's maximum context length of 327680"
        f" tokens. You requested a total of {total} tokens: {input_tokens} tokens"
        " from the input messages and 60000 tokens for the completion."
    )
    raw = json.dumps({"error": {"message": f"non-200 status code returned: {said}"}})
    return json.dumps(
        {
            "error": {
                "code": 400,
                "message": "Provider returned error",
                "metadata": {"provider_name": "InferenceNet", "raw": raw},
            }
        }
    )


_ANSWER = (
    "data: "
    + json.dumps(
        {
            "id": "gen",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "done"},
                    "finish_reason": "stop",
                }
            ],
        }
    )
    + "\n\ndata: [DONE]\n\n"
)


def _served(refusals: int, body: str) -> tuple[Any, list[Any]]:
    """A model whose first `refusals` requests get `body` back; later ones an answer.

    Returns the max_tokens of each request as it went out.
    """
    sent: list[Any] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content).get("max_tokens"))
        if len(sent) <= refusals:
            return httpx.Response(
                400, text=body, headers={"content-type": "application/json"}
            )
        return httpx.Response(
            200, text=_ANSWER, headers={"content-type": "text/event-stream"}
        )

    model = ChatOpenRouter(model="test", api_key="EMPTY", max_tokens=60000)
    transport = httpx.MockTransport(respond)
    model.client.sdk_configuration.client = httpx.Client(transport=transport)
    model.client.sdk_configuration.async_client = httpx.AsyncClient(transport=transport)
    return model, sent


def _stream_all(model: Any, asynchronous: bool) -> str:
    messages = [HumanMessage(content="Build the model.")]
    if not asynchronous:
        return "".join(chunk.text for chunk in model.stream(messages))

    async def collect() -> str:
        return "".join([chunk.text async for chunk in model.astream(messages)])

    return asyncio.run(collect())


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_request_beyond_the_providers_context_is_sent_again_to_fit(
    asynchronous: bool,
) -> None:
    model, sent = _served(1, _refusal(273580))

    assert _stream_all(model, asynchronous) == "done"
    assert sent == [60000, 327680 - 273580 - 1024]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_request_refused_again_is_raised_after_the_second_send(
    asynchronous: bool,
) -> None:
    model, sent = _served(2, _refusal(273580))

    with pytest.raises(OpenRouterError):
        _stream_all(model, asynchronous)

    assert len(sent) == 2


@pytest.mark.parametrize(
    "body",
    [_refusal(320000), json.dumps({"error": {"message": "Provider returned error"}})],
    ids=["too little room left", "another refusal"],
)
def test_other_refusals_are_raised_without_sending_again(body: str) -> None:
    model, sent = _served(1, body)

    with pytest.raises(OpenRouterError):
        _stream_all(model, asynchronous=False)

    assert sent == [60000]
