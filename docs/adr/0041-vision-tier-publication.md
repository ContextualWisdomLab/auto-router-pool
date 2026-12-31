# ADR 0041: The vision tier publishes on declared vision evidence

## Context

On 2026-12-31 Seongho reported that attaching an image to the s1 LiteLLM
`auto` router failed (issue #276). Live measurement that morning: a text
request to `auto` answered in 12.7 seconds, while an image request ended
after 105.4 seconds with HTTP 429, every deployment of the selected model
in cooldown. The published `auto` tiers named only
`nemotron-3.5-lightning` and `glm-5.3-flash`, no vision tier was
published, the router row declared no `supports_vision`, and the
classifier carried no vision settings.

The watch tick named the mechanism. The vision tier's anchor model
declared no vision, so `tiers.derived_tiers` withheld the whole tier.
The declared-vision candidates were excluded by the capability contract
as `input_unknown`: the contract required an explicit `image` token in
`input_modalities`, `supported_parameters` or `supported_openai_params`,
and no registration path writes that token. The rows publish
`supports_vision: true` from the catalogue and LiteLLM's model map, and
nothing else.

## Decision

Declared vision evidence is the contract's evidence, with the explicit
declarations still outranking it:

- `contracts._input_status` accepts `supports_vision is True` on a chat
  deployment that names no image generation or edit endpoint or mode.
  An explicit `supports_vision is False`, or a declared input modality
  list without `image`, is `input_unsupported` even beside an image
  parameter token. No declaration at all stays `input_unknown`.
- `tiers._anchor_blocking` treats a vision-input gap in the anchor like
  a tool gap: the anchor's measured multimodal coordinate sets the
  floor, and image acceptance is judged per candidate.
- `tiers.redundant` never withholds a vision tier that has a live unit,
  for the same reason media tiers are kept: the text fallback tier
  cannot serve an image request. A vision tier with no live unit is
  still withheld.
- `apply.plan` publishes the declaration with the tier: a router with a
  vision tier gets `modality_routing: true`, `supports_vision: true`
  and `input_modalities: ["text", "image"]` on its row, and the
  classifier receives image settings only when its own deployment
  declares vision.

## Verification

Unit tests cover the declared-vision contract, the explicit no-vision
override, the anchor gap, the single-live-unit vision tier and its dead
counterpart, and the published declaration with both classifier shapes.
Live verification is the `auto` row in `/model/info` after the next
applied refresh and an image request answered through `auto`.

## Addendum (2026-12-31, live apply)

The first tick that planned the vision tier ended `apply_incomplete`:
"cannot apply fields without a supported rollback removal". The live
`auto` row carries `supports_vision: null` and no `input_modalities`
field at all, and the apply guard treated a null rollback value as an
unsupported removal, refusing the whole batch. A field present as null
rolls back by patching null back, which is its exact previous value;
only a field absent from the previous `model_info` cannot be restored.
`apply.plan` therefore writes `input_modalities` only when the row
already carries it, and the declaration rests on `supports_vision`.
