# ADR 0018 — Keep transcription deployments out of chat probes

- Status: accepted
- Date: 2026-12-20

## Context

The catalogue sync registers ordinary conversational models with `mode: chat`,
and missing-capability refresh selects rows by that mode before calling the
one-token `/v1/chat/completions` probe. LiteLLM's registry mode is a routing
instruction, not proof that the selected deployment implements chat. A
transcription-only deployment can therefore be registered as chat and receive a
request it cannot serve. The upstream's refusal may explicitly name
`/v1/audio/transcriptions`; asking for its JSON body is not required to identify
that route. Repeating a known-bad chat probe wastes a request, and a mislabeled
mode can admit the deployment to a chat tier.

## Decision

When a supported endpoint is explicitly declared, chat admission requires the
chat-completions endpoint or the Responses endpoint. When a deployment refuses a
chat probe and explicitly names the known audio-transcription endpoint, store
that endpoint and its corresponding `audio_transcription` mode on the deployment
record. Unknown routes are not inferred or stored. Rows with no endpoint
information remain eligible for measurement, and the existing provider error
classification remains the source of the refusal verdict.

## Consequences

A future capability refresh skips a deployment once it has been identified as
transcription-only, and pool admission uses the same endpoint evidence. Other
chat routes and undeclared registrations remain unchanged. The fix does not add
fallbacks, change credentials, or alter gateway code.

## Alternatives considered

- Infer the route from the model name: rejected because suffixes and names are
  not reliable identity or capability evidence.
- Record every route named in an error: rejected because an arbitrary or
  malformed path is not a supported capability contract.
- Leave `mode: chat` unchanged and skip only one probe: rejected because later
  refreshes would repeat the request and tier admission could still treat the
  deployment as chat.
- Change Gateway behavior or credentials: rejected because the mismatch is in
  this pool's own registration and selection path.
