"""What a turn is shown of the run's files, and what it is never shown.

Input instructions and verification feedback translate host paths before the
model receives them. Most of what is checked here is an absence: no host path, no
file contents, and nothing about a sheet the run does not offer.
"""

import base64
from pathlib import Path
from typing import Literal

import pytest
from langchain_core.messages.content import ContentBlock
from PIL import Image

from tests.zeroshot.contracts import UNTURNED
from zeroshot.pipeline.messages.artifact import (
    ArtifactPresenter,
    build_feedback_message_blocks,
)
from zeroshot.pipeline.messages.manifest import FeedbackManifest, InputManifest
from zeroshot.pipeline.models.image_history import FEEDBACK_IMAGE_ID, INPUT_IMAGE_ID
from zeroshot.pipeline.sandbox import SandboxWorkdir
from zeroshot.pipeline.stages._base.prompt import StageInstructions
from zeroshot.pipeline.stages.interpretation.contracts import (
    DrawingView,
    ProjectionMethod,
    Region,
    View,
)


def _write(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".png":
        Image.new("RGB", (10, 10)).save(path)
    else:
        path.write_bytes(content)
    return path


def _view(name: str, role: View, file: Path) -> DrawingView:
    return DrawingView(
        name=name,
        role=role,
        file=str(file),
        region=Region(view=name, box_uv=(0.0, 0.0, 10.0, 10.0)),
        dimensions=[],
        u_axis=UNTURNED[role][0] if role in UNTURNED else None,
        v_axis=UNTURNED[role][1] if role in UNTURNED else None,
    )


def _drawing_sheet(tmp_path: Path) -> DrawingView:
    return _view(
        "view_drawing",
        View.FULL_PAGE,
        _write(tmp_path / "input.dxf", b"RAW_DXF_MUST_NOT_BE_IN_PROMPT"),
    )


def _pictorial(tmp_path: Path, stem: str) -> DrawingView:
    return _view(
        f"view_{stem}",
        View.PERSPECTIVE,
        _write(tmp_path / f"{stem}.png", stem.encode()),
    )


def _input_manifest(tmp_path: Path, *sheets: DrawingView) -> InputManifest:
    return InputManifest(
        sample_id="sample-1",
        drawing=list(sheets) or [_drawing_sheet(tmp_path)],
        projection_method=ProjectionMethod.THIRD_ANGLE,
    )


def _input_blocks(
    manifest: InputManifest,
    workdir: SandboxWorkdir,
    *,
    mode: Literal["path", "image"] = "path",
) -> list[ContentBlock]:
    return (
        StageInstructions(
            input_artifact=manifest.drawing,
            input_presentation_mode=mode,
            prompt_context={},
            workdir=workdir,
            projection_method=ProjectionMethod.THIRD_ANGLE,
        )
        .create_artifact_message()
        .content_blocks
    )


def _feedback_manifest(
    *,
    sheets: tuple[DrawingView, ...] = (),
    errors: dict[str, str] | None = None,
) -> FeedbackManifest:
    return FeedbackManifest(
        verification_id="verification-1",
        drawing=list(sheets),
        errors=errors or {},
    )


def _presenter(
    *, input: str = "path", output_renders: str = "path"
) -> ArtifactPresenter:
    return ArtifactPresenter(
        input=input,  # type: ignore[arg-type]
        output_renders=output_renders,  # type: ignore[arg-type]
    )


@pytest.fixture
def workdir(tmp_path: Path) -> SandboxWorkdir:
    return SandboxWorkdir(host_bind_dir=tmp_path)


def _text(blocks: list[ContentBlock]) -> str:
    return "\n".join(block["text"] for block in blocks if block["type"] == "text")


@pytest.mark.parametrize(
    ("input", "output_renders"),
    [("unknown", "path"), ("path", "unknown"), ("none", "path")],
)
def test_a_mode_the_presenter_cannot_honour_is_refused(
    input: str, output_renders: str
) -> None:
    """The input and final output always offer paths or images."""
    with pytest.raises(ValueError):
        _presenter(input=input, output_renders=output_renders)


def test_a_sheet_is_named_where_the_model_can_open_it_and_nowhere_else(
    tmp_path: Path, workdir: SandboxWorkdir
) -> None:
    manifest = _input_manifest(tmp_path)
    (host,) = (Path(view.file) for view in manifest.drawing)

    text = _text(_input_blocks(manifest, workdir))

    assert str(workdir.host_to_sandbox_path(host)) in text
    assert str(host) not in text
    assert "RAW_DXF_MUST_NOT_BE_IN_PROMPT" not in text


def test_a_sheet_is_announced_with_the_view_it_holds(
    tmp_path: Path, workdir: SandboxWorkdir
) -> None:
    """Without the role a pictorial reads as one more sheet to measure."""
    manifest = _input_manifest(
        tmp_path, _drawing_sheet(tmp_path), _pictorial(tmp_path, "hlg")
    )

    text = _text(_input_blocks(manifest, workdir))

    assert "- view_drawing (full_page):" in text
    assert "- view_hlg (perspective):" in text


def test_a_full_page_says_its_views_are_told_apart_by_position(
    tmp_path: Path, workdir: SandboxWorkdir
) -> None:
    manifest = _input_manifest(tmp_path)

    text = _text(_input_blocks(manifest, workdir))

    assert "where they sit on the page" in text


def test_the_frame_is_not_said_here_because_it_belongs_to_the_round(
    tmp_path: Path, workdir: SandboxWorkdir
) -> None:
    """StageInstructions supplies the shared coordinate convention separately."""
    manifest = _input_manifest(tmp_path)

    text = _text(_input_blocks(manifest, workdir))

    assert "up=+y" not in text


def test_input_lists_files_without_stage_specific_measurement_advice(
    tmp_path: Path, workdir: SandboxWorkdir
) -> None:
    """Drawing measurement advice belongs to the drawings stage guidelines."""
    vector = _input_manifest(
        tmp_path, _drawing_sheet(tmp_path), _pictorial(tmp_path, "hlg")
    )
    raster = _input_manifest(
        tmp_path,
        _view("view_drawing", View.FULL_PAGE, _write(tmp_path / "page.png", b"PNG")),
    )

    vector_text = _text(_input_blocks(vector, workdir))
    raster_text = _text(_input_blocks(raster, workdir))

    assert "/work/input.dxf" in vector_text
    assert "/work/hlg.png" in vector_text
    assert "/work/page.png" in raster_text
    for text in (vector_text, raster_text):
        assert "ezdxf" not in text
        assert "OpenCV" not in text


def test_a_sheet_cut_out_of_another_is_named_like_any_other(
    tmp_path: Path, workdir: SandboxWorkdir
) -> None:
    """A cut-out is saved to a file of its own, so it is opened the same way."""
    page = _drawing_sheet(tmp_path)
    crop = DrawingView(
        name="view_front",
        role=View.FRONT,
        file=str(_write(tmp_path / "front.png", b"FRONT")),
        region=Region(view=page.name, box_uv=(0.0, 0.0, 10.0, 10.0)),
        dimensions=[],
        u_axis="+x",
        v_axis="+z",
    )
    manifest = _input_manifest(tmp_path, page, crop)

    text = _text(_input_blocks(manifest, workdir))

    assert "- view_front (front):" in text


def test_path_mode_attaches_nothing_and_image_mode_attaches_every_raster(
    tmp_path: Path, workdir: SandboxWorkdir
) -> None:
    manifest = _input_manifest(
        tmp_path, _drawing_sheet(tmp_path), _pictorial(tmp_path, "hlg")
    )

    by_path = _input_blocks(manifest, workdir)
    by_image = _input_blocks(manifest, workdir, mode="image")

    assert [block["type"] for block in by_path] == ["text"]
    assert [block["type"] for block in by_image] == ["text", "text", "image"]
    image = by_image[2]
    assert image["type"] == "image"
    assert (
        base64.b64decode(image["base64"]) == Path(manifest.drawing[1].file).read_bytes()
    )
    assert image["mime_type"] == "image/png"


def test_a_verification_that_drew_nothing_is_shown_as_nothing(
    tmp_path: Path, workdir: SandboxWorkdir
) -> None:
    manifest = _feedback_manifest()

    assert build_feedback_message_blocks(manifest, workdir, mode="path") == []


def test_a_projected_sheet_is_named_and_a_missing_one_is_explained(
    tmp_path: Path, workdir: SandboxWorkdir
) -> None:
    drawn = _view(
        "view_projected_front",
        View.FRONT,
        _write(tmp_path / "feedback.dxf", b"FEEDBACK_DXF"),
    )
    manifest = _feedback_manifest(
        sheets=(drawn,), errors={"view_projected_hlg": "renderer failed"}
    )

    text = _text(build_feedback_message_blocks(manifest, workdir, mode="path"))

    assert str(workdir.host_to_sandbox_path(Path(drawn.file or ""))) in text
    assert str(drawn.file) not in text
    assert "- view_projected_hlg: unavailable (renderer failed)" in text


def test_withholding_the_feedback_also_withholds_why_it_is_missing(
    tmp_path: Path, workdir: SandboxWorkdir
) -> None:
    manifest = _feedback_manifest(errors={"view_projected_hlg": "boom"})

    blocks = build_feedback_message_blocks(manifest, workdir, mode="none")

    assert blocks == []


@pytest.mark.parametrize("kind", ["output_renders", "overlay", "unmatched"])
@pytest.mark.parametrize("mode", [True, "unknown"])
def test_feedback_modes_reject_booleans_and_unknown_strings(kind, mode):
    with pytest.raises(ValueError, match=f"invalid {kind}"):
        ArtifactPresenter(input="path", **{kind: mode})


@pytest.mark.parametrize("kind", ["input", "output_renders", "unmatched"])
def test_required_artifact_kinds_cannot_be_hidden(kind):
    with pytest.raises(ValueError, match=f"invalid {kind}"):
        ArtifactPresenter(**{"input": "path", kind: "none"})


@pytest.mark.parametrize("mode", ["none", "path", "image"])
def test_comparison_images_use_the_same_description_and_attachment_builder(
    tmp_path: Path, workdir: SandboxWorkdir, mode
):
    path = _write(tmp_path / "front_unmatched.png", b"unmatched-image")
    blocks = build_feedback_message_blocks(
        {"view_front unmatched": path},
        workdir,
        mode=mode,
        heading="Colored bands identify mismatches.",
    )

    if mode == "none":
        assert blocks == []
    else:
        assert [block["type"] for block in blocks] == ["text", "text"] + (
            ["image"] if mode == "image" else []
        )
        assert _text(blocks) == (
            "Colored bands identify mismatches.\n"
            "view_front unmatched: /work/front_unmatched.png"
        )
        if mode == "image":
            assert base64.b64decode(blocks[-1]["base64"]) == path.read_bytes()

    assert build_feedback_message_blocks({}, workdir, mode=mode) == []


def test_attached_input_drawings_are_marked_for_the_image_history(
    tmp_path: Path, workdir: SandboxWorkdir
) -> None:
    manifest = _input_manifest(tmp_path, _pictorial(tmp_path, "front"))
    blocks = _input_blocks(manifest, workdir, mode="image")

    images = [block for block in blocks if block["type"] == "image"]
    assert images and all(block["id"] == INPUT_IMAGE_ID for block in images)


def test_attached_render_feedback_is_marked_for_the_image_history(
    tmp_path: Path, workdir: SandboxWorkdir
) -> None:
    projected = _view(
        "view_projected_front", View.FRONT, _write(tmp_path / "front.png", b"")
    )
    unmatched = _write(tmp_path / "front_unmatched.png", b"")

    blocks = [
        *build_feedback_message_blocks(
            _feedback_manifest(sheets=(projected,)), workdir, mode="image"
        ),
        *build_feedback_message_blocks(
            {"view_front unmatched": unmatched}, workdir, mode="image"
        ),
    ]

    images = [block for block in blocks if block["type"] == "image"]
    assert len(images) == 2
    assert all(block["id"] == FEEDBACK_IMAGE_ID for block in images)


@pytest.mark.parametrize("mode", ["path", "image"])
@pytest.mark.parametrize("enabled", [False, True])
def test_skeleton_is_not_announced_or_attached_to_stage_inputs(
    tmp_path, workdir, mode, enabled
):
    manifest = _input_manifest(tmp_path, _pictorial(tmp_path, "front"))
    Image.new("L", (10, 10), 255).save(tmp_path / "front_skeleton.png")
    instructions = StageInstructions(
        input_artifact=manifest.drawing,
        input_presentation_mode=mode,
        prompt_context={"drawing_skeleton": "enabled" if enabled else ""},
        workdir=workdir,
        projection_method=ProjectionMethod.THIRD_ANGLE,
    )
    message = instructions.create_artifact_message()
    assert "skeleton" not in message.text.lower()
    assert "/work/front.png" in message.text
    images = [b for b in message.content_blocks if b["type"] == "image"]
    assert len(images) == (1 if mode == "image" else 0)
