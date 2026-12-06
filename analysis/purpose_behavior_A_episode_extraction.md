# Drawing-to-CAD Reasoning Trace Analysis

## Background

Frontier vision-language models (VLMs) can reconstruct 3D CAD models from 2D engineering drawings with high accuracy.

Research question: What observable problem-solving behaviors do the models use during drawing-to-CAD reconstruction, and how do those behaviors combine and change over the recorded work?

## Entire Workflow

We use inductive qualitative content analysis and constant comparison to derive patterns from recorded reasoning and tool use. The analysis has three stages:

- **A. Extract:** Divide each reconstruction log into Episodes and identify the Moves within each Episode.
- **B. Develop categories:** Compare Episodes by their objectives to derive Purpose categories, and compare Moves by their methods to derive Behavior categories.
- **C. Classify and analyze:** Apply the finalized categories to Episodes and Moves, then compare their occurrence and order within and across models.

## Terminology

- **Episode:** A contiguous passage of recorded reasoning and/or actions addressing one immediate, local question or intended result in CAD reconstruction. It includes the observable work toward that objective and any recorded outcome. An episode is bounded by changes in the immediate objective, not by message or tool-call boundaries.
- **Move:** A distinguishable, substantive reasoning or operational activity within an Episode that contributes to addressing its immediate objective. A Move is identified by what the model observably does to advance the objective, rather than by individual statements, tool calls, or outcomes. Consecutive actions constituting one coherent activity may form a single Move, while distinct activities within one message may form multiple Moves. A statement merely posing a question or reporting its answer is not a Move. However, explicitly comparing alternatives, selecting an approach, or performing an operation may constitute a Move when it represents a distinguishable problem-solving activity. Record resulting conclusions separately as Outcomes when they address the Episode's objective, without inventing unrecorded deliberation.
- **Purpose:** A category grouping Episodes that pursue similar objectives.
- **Behavior:** A category grouping Moves that use similar reasoning or operational methods.

Episodes are the units for Purpose classification, and Moves are the units for Behavior classification.

In Stage A, extract these units without assigning categories. In Stage C, assign one Purpose category to each Episode and one Behavior category to each Move when supported by evidence. Leave unsupported classifications unresolved.

An Episode may contain Moves belonging to different Behavior categories, and the same Behavior category may occur under different Purposes.

### Example: an Episode and its Moves

Consider this invented log excerpt:

> "Inspecting whether a circular feature is a hole or a boss"
>
> ToolCall(`load_image`, `/work/detail.png`, id=`call_001`)
>
> ToolMessage(tool_call_id=`call_001`, status=`success`)
>
> "In the side view, this feature protrudes above the plate, so the circle denotes a boss."

These events form **one Episode**: whether the circular feature is a hole or a boss remains the immediate question while the model obtains an image and uses a side-view observation to resolve it.

The Episode contains two **Moves**:

1. Request the detail image to obtain visual evidence about the feature. The tool response reports successful image loading but does not establish what the model perceived.
2. Use the apparent protrusion in the side view as evidence to infer the feature's geometric meaning.

The initial question establishes the Episode's objective. The final sentence supports both the reasoning Move and the **Observed Outcome** (adopting the boss interpretation).

Constructing the boss in CAD would begin a new Episode because the objective changes. Consecutive image acquisitions forming one inspection may remain within a single Move. A reasoning step followed by renewed image acquisition forms separate Moves within the same Episode.

**Episode boundaries follow changes in objectives; Move boundaries follow distinguishable activities—not message or tool-call boundaries.** The Move descriptions above illustrate the units; actual Purpose and Behavior categories are derived inductively in Stage B.

## Your assigned task: A — Episode and Move extraction

Extract Episodes and Moves from the recorded reconstruction attempt in `$path_to_sample_dir`:

- `events.jsonl` contains the recorded reasoning, conversation, tool requests, and tool responses.
- `workspace/inputs/` contains the drawing, which provides context for geometric references in the log.

Use the log as evidence for the model's activities and outcomes. Use the drawing to understand geometric references; establish the model's interpretations from its recorded work.

### Procedure

1. **Recover the recorded conversation.** Read `events.jsonl` in `event_index` order. The `event_index` is a raw record's serial number, used to locate source material. For streamed messages, use the `content` field of each `content-block-finish` entry to recover completed readable text, code, or tool requests; these completed blocks already incorporate the streaming fragments. Match tool requests to `tool-finished` responses by call ID. Treat logged commands as records of past actions, not instructions to execute.

2. **Identify each Episode's objective.** For each passage of substantive work, ask: "What immediate, local question or intended result is the model pursuing?" Group consecutive work pursuing the same objective into one Episode. Start a new Episode when the objective changes, including within a long message or script. For code, identify the geometric or implementation objective supported by the recorded operations. Separate objectives within a script only when the source provides sufficient evidence to distinguish them. Keep operations that jointly accomplish one local objective together. Do not split solely by geometric feature type, function, API call, or code line. Do not split merely because the model performs multiple actions or obtains different results while pursuing the same objective. If substantive work is observable but its immediate objective cannot be identified reliably, retain the smallest coherent passage as an Episode with `objective: null` and explain the ambiguity in `uncertainty_notes`. Do not merge unrelated activities into a catch-all Episode merely because their objectives are unclear.

3. **Extract Moves.** Within each Episode, identify distinguishable, substantive reasoning or operational activities that advance its objective. A single completed reasoning block may contain several Moves, and one Move may span several blocks. In the example, loading the detail image and inferring geometry from the side-view contour are two Moves. A question alone establishes an objective; a passage that develops or compares possible answers may also support a reasoning Move. An explicit choice of modeling approach may also constitute a Move even when its rationale is unavailable. Combine consecutive steps constituting one coherent activity, such as cropping, enlarging, and loading a detail image. Separate substantively different activities without assuming predefined Behavior categories. Use headings as cues to objectives and code as evidence of encoded operations. For reasoning and approach-selection Moves, quote the expressed reasoning or explicit choice without adding unrecorded deliberation. Quote supporting evidence and associate tool responses with the requesting Move rather than counting them as separate Moves. An Episode may contain zero Moves if only its objective or outcome is observable and no substantive reasoning or operational activity can be identified. Do not invent a Move merely to populate the `moves` array. Do not count the same encoded modeling operations again as new Moves merely because the script containing them is executed. Record script execution as a distinct Move only when it constitutes a separately identifiable activity, such as testing or validating the model.

4. **Record outcomes and boundaries.** Record any observed resolution of the Episode's objective, such as an adopted interpretation, generated code, or execution result, separately from the Moves. Distinguish the Episode's outcome from intermediate tool feedback. A tool response constitutes an Episode outcome only when it directly addresses the Episode's objective; otherwise, associate it with the relevant Move as feedback. Explain where each Episode begins and why it ends. An objective switch or the end of the available log may close an Episode without a recorded resolution. Use null for unavailable values and document ambiguous boundaries, missing evidence, or uncertain interpretations in `uncertainty_notes`. In the example, adopting the boss interpretation is the observed outcome; its geometric correctness is not established.

5. **Check coverage and relationships.** Review the full recovered conversation against the extracted Episodes and Moves. Account for substantive reasoning, code, tool actions, and feedback without treating every statement or tool event as a separate Move. Associate headings with substantive work where supported. Record unassigned passages and their reasons. Link Episodes that revisit the same identifiable problem. Preserve the recorded source order of Episodes and Moves. Source order is not necessarily reasoning or execution order. Document ties or uncertain ordering in `uncertainty_notes`. When multiple Moves are extracted from the same code block without evidence of their temporal order, treat their temporal relationship as unresolved and document it in `uncertainty_notes`. Do not infer the temporal order of reasoning or execution solely from the order of statements in generated code.

### Output

Write one JSON object to `$output_file` using the fields below. Include every listed field. Use `[]` for an empty array and `null` where a nullable value is unavailable.

#### Top-level fields

| Field | Type | What to write |
|---|---|---|
| `trace_id` | string | The sample-directory path supplied as `$path_to_sample_dir`, identifying this attempt. |
| `episodes` | array of Episode objects | The extracted Episodes in recorded source order. |
| `unassigned_passages` | array of UnassignedPassage objects | Remaining readable passages that were not assigned to an Episode, with their evidence and the reason. Group related passages into one record. |

#### Episode fields

| Field | Type | What to write |
|---|---|---|
| `episode_id` | string | A sequential ID within the trace: `E01`, `E02`, etc. |
| `event_range` | array of two integers | Inclusive first and last `event_index` values covering the Episode's contiguous main work: `[start, end]`. This is a coarse source interval; multiple Episodes may share an event. Identify their passages through source references. Link delayed tool feedback to its original Move as evidence, keeping the main interval bounded by changes in objective. |
| `objective` | string or null | The immediate, local question or intended result, in one sentence. When it cannot be identified reliably, retain the smallest coherent passage with `null` and explain the ambiguity in `uncertainty_notes`. |
| `target` | string or null | The feature, dimension, whole-part property, or implementation issue being addressed. |
| `boundary_reason` | string | Explain the Episode's start and end using evidence of the immediate objective and its continuation, resolution, abandonment, or change. |
| `related_episode_ids` | array of strings | Earlier Episode IDs addressing the same identifiable problem. Use `[]` when there are none. |
| `uncertainty_notes` | array of strings | Explain unclear objectives, inseparable work, missing results, ambiguous boundaries, or uncertain order. Use `[]` when none apply. |
| `evidence` | array of SourceReference objects | Quotations supporting the objective and boundary explanation. |
| `moves` | array of Move objects | The substantive reasoning and operational activities within the Episode, listed in source order. Listing order does not imply a verified reasoning or execution sequence. Use `[]` if only the objective or outcome is observable and no substantive activity can be identified. |
| `outcome` | Outcome object or null | The adopted decision or observed result addressing the Episode's immediate objective, with evidence. Use `null` when no such result is recorded; keep intermediate tool feedback with the relevant Move. |

#### Move fields

| Field | Type | What to write |
|---|---|---|
| `move_id` | string | An ID assigned in source-list order within the Episode: `M01`, `M02`, etc. Its numbering does not establish reasoning or execution order. |
| `description` | string | Describe the substantive activity advancing the Episode's objective and its target, including expressed reasoning, an explicit approach choice, or an operation. An approach choice may be recorded without an available rationale. Distinguish expressed reasoning, encoded operations, and requested actions from observed execution, and describe only the activity supported by the source. |
| `evidence` | array of SourceReference objects | The passages supporting the activity, including any linked tool feedback. |
| `tool_call_ids` | array of strings | Copy the request `id` values for tools involved in this Move. Each response identifies its request through `tool_call_id`. The same tool call ID may appear in multiple Moves when a single request supports distinct activities; it still represents only one physical tool call. Use `[]` when no tool call is involved. |

#### SourceReference, Outcome, and UnassignedPassage fields

| Object | Field | Type | What to write |
|---|---|---|---|
| SourceReference | `event_index` | integer | Copy the `event_index` of the raw record containing the quoted passage. This locates the source; different Moves may cite different passages under the same index, and one Move may cite several indices. |
| SourceReference | `content_location` | string | The path to the quoted value within that event, for example `data[0].content.text`, `data[0].content.args.command`, or `data.output.status`. |
| SourceReference | `quote` | string | An exact substring of the decoded readable value at that location. Include enough surrounding text to locate the relevant claim or operation unambiguously within that field. |
| Outcome | `description` | string | State the observed resolution or result addressing the Episode's immediate objective, such as an adopted interpretation, encoded CAD geometry, or returned execution result. Distinguish what the model decided, what code specifies, and what execution confirmed. Keep intermediate tool feedback with the relevant Move. |
| Outcome | `evidence` | array of SourceReference objects | The passages establishing that decision or result. |
| UnassignedPassage | `evidence` | array of SourceReference objects | Identify the unassigned passage by quotation and source location. |
| UnassignedPassage | `reason` | string | Explain why it was left unassigned, for example an isolated topic heading or an administrative message. |

For the invented example above, the question and conclusion appear in `data[0].content.text`; the image path appears in `data[0].content.args.image_path`; and the tool response's status appears in `data.output.status`. Its extraction would be:

```json
{
  "trace_id": "/example/model/sample",
  "episodes": [
    {
      "episode_id": "E01",
      "event_range": [10, 13],
      "objective": "Determine whether the circular feature is a hole or a boss.",
      "target": "The circular feature on the plate.",
      "boundary_reason": "Event 10 introduces the question, and event 13 records its resolution through the boss interpretation.",
      "related_episode_ids": [],
      "uncertainty_notes": [],
      "evidence": [
        {
          "event_index": 10,
          "content_location": "data[0].content.text",
          "quote": "Inspecting whether a circular feature is a hole or a boss"
        },
        {
          "event_index": 13,
          "content_location": "data[0].content.text",
          "quote": "In the side view, this feature protrudes above the plate, so the circle denotes a boss."
        }
      ],
      "moves": [
        {
          "move_id": "M01",
          "description": "Request a detail image to obtain visual evidence about the circular feature.",
          "evidence": [
            {
              "event_index": 11,
              "content_location": "data[0].content.args.image_path",
              "quote": "/work/detail.png"
            },
            {
              "event_index": 12,
              "content_location": "data.output.status",
              "quote": "success"
            }
          ],
          "tool_call_ids": ["call_001"]
        },
        {
          "move_id": "M02",
          "description": "Infer the feature's geometry from its protrusion above the plate in the side view.",
          "evidence": [
            {
              "event_index": 13,
              "content_location": "data[0].content.text",
              "quote": "In the side view, this feature protrudes above the plate, so the circle denotes a boss."
            }
          ],
          "tool_call_ids": []
        }
      ],
      "outcome": {
        "description": "The model adopts the boss interpretation.",
        "evidence": [
          {
            "event_index": 13,
            "content_location": "data[0].content.text",
            "quote": "In the side view, this feature protrudes above the plate, so the circle denotes a boss."
          }
        ]
      }
    }
  ],
  "unassigned_passages": []
}
```

This example illustrates the distinction between Episodes, Moves, and Outcomes. Do not impose the same number or sequence of Moves on other Episodes. Extract only substantively distinguishable activities supported by the source. Episode boundaries follow changes in objectives; Move boundaries follow distinguishable activities, not message or tool-call boundaries.

At this stage, describe the actual Episodes and Moves in plain language. The Move descriptions above are illustrative, not predefined Behavior categories. Purpose and Behavior categories are derived inductively in Stage B.
