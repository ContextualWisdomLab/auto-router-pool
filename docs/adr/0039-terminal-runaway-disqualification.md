# ADR 0039 — Observed reasoning runaway disqualifies the terminal resort

Date: 2026-12-30.

## Incident

The chat fallback terminal was `nemotron-3-nano-omni-30b-a3b-reasoning`,
ending 437 of 438 fallback chains. It passed every ADR 0029 gate:
instruction and reasoning construct evidence, linked value 40.525 above
the quality floor 27.883, 262,144-token window, 2 unblocked deployments.

On 2026-12-30 15:20:47 KST a MacBook Air Hermes session
(`local-9015a0086794a8fc817ec7c14faa8dd687998d7916722c9d879055d3438a0c4a`,
API call #30, model `auto`, latency 283.3 s) was cut by repetition
detection: a reasoning runaway loop. The SpendLogs row
`chatcmpl-f13be400-cb43-47f8-b850-db77a47095cb`
(2026-12-30 06:16:06–06:20:47 UTC) shows prompt_tokens 131,351,
completion_tokens 16,384, reasoning_tokens 16,384 — every output token
was reasoning, nothing was answered. The same client log recorded 54
runaway stream cuts that day. This is not the laguna-xs-2.1 failure:
that model lacked instruction/reasoning evidence. This one had the
evidence and the value, and still loops on long context. Construct
evidence cannot see it; only observed traffic can.

## Measurement

SpendLogs carries no `finish_reason` and no requested `max_tokens` for
the serving group. Checked 2026-12-30 over 84,595 successful rows from
the prior 2 days: `finish_reason` appears in neither `metadata` nor
`response`; `max_tokens` appears only inside routing-decision tier
params of router-served rows, absent on the incident row. Truncation
must therefore be read from proxies, and a fixed
`completion_tokens >= 16384` rule is wrong twice over: 16,384 is not
this model's output limit (catalogue `max_output_tokens` 65,536), and
normal long generation crosses it — `claude-opus-5-5` ran 28/518 =
5.41% of successful rows past 16,384 over 7 days, maximum 57,874, with
no cap pile-up.

A row is a runaway row (`spend_logs.is_runaway_row`, mirrored in SQL)
when it succeeded and either:

- completion_tokens >= 8,192 and reasoning_tokens >= completion_tokens
  (all output was reasoning; nothing was answered), or
- completion_tokens is exactly a power-of-two cap
  (8,192 / 16,384 / 32,768 / 65,536 / 131,072), whoever imposed it.

Rates over the 7 days before 2026-12-30 20:58 KST, successful rows:

| Group | n | Runaway | Rate |
| --- | ---: | ---: | ---: |
| nemotron-3-nano-omni-30b-a3b-reasoning | 3,772 | 79 | 2.09% |
| claude-opus-5-5 | 510 | 1 | 0.20% |
| k-exaone_v2.5 | 4,811 | 2 | 0.04% |
| glm-5.3-flash | 10,843 | 2 | 0.02% |
| nemotron-3.5-super-vl-120b-a12b | 22,121 | 2 | 0.01% |

The incident group also piled up exactly on 16,384 in 58 rows, all 58
with prompt_tokens >= 32,768 (mean 203,679 against 123,250 overall):
the loop is a long-context behaviour, which is exactly the traffic a
terminal resort inherits.

## Decision

1. Terminal eligibility gains an observed-failure gate beside the
   ADR 0029 evidence gate. A chat group is disqualified as terminal
   and as a non-member chat hop when, over the last 7 days of
   successful SpendLogs rows, its sample is at least 200 rows and the
   95% Wilson lower bound of its runaway rate clears 0.5%.
2. The ceiling sits in the measured tenfold gap (2.09% against 0.20%)
   and means the resort may loop on at most one call in 200. The
   minimum sample and the lower bound, not the raw rate, decide: a
   1/100 = 1.00% blip disqualifies nobody, because it does not prove
   the rate. The 7-day window matches the other spend-log reads and
   lets a group that stops looping requalify within a week; SpendLogs
   retention is 30 days.
3. No model name is hardcoded. Any group observed looping past the
   ceiling is out, including a future incumbent; the incumbent
   stability rule does not protect it, because exclusion is a
   qualification failure, not a rank change.
4. A group with no SpendLogs rows is not excluded. Qualification
   still comes from construct evidence and the live probe; this gate
   only removes groups observed failing. Absence of traffic is not
   absence of evidence in the ADR 0029 sense.
5. An unreadable SpendLogs fails closed. `live.main` reports
   `spend_logs_unreadable`, writes nothing, and leaves the existing
   graph untouched; `choose_terminal` with `runaway=None` qualifies
   no chat group, the same shape as `measured=None`. Keeping the
   incumbent on a failed read was rejected: the incumbent is exactly
   the group that may have been observed looping, and a transient
   database failure must not silently requalify it. The cost is that
   a terminal change waits for the database; the graph it waits with
   is the last verified one.
6. Media families are exempt, as with construct evidence: the
   runaway shape is a text-reasoning shape.
7. Every run reports the excluded groups with n, runaway count, rate
   and lower bound, the window and the ceiling, and the chosen
   terminal's own counts, so the log line carries the reason.

## Limits

The proxy cannot see a loop that ends below 8,192 completion tokens,
a loop whose reasoning tokens are not reported, or repetition inside
an otherwise answered response; `response_guard_callback.py` still
cannot stop reasoning that has already streamed. A client that
legitimately requests exactly a power-of-two cap and fills it with a
real answer counts as runaway; at the observed rates that shape is
rare outside the incident group, and a truncated answer from the
resort is a failure either way. If LiteLLM starts recording
`finish_reason = "length"`, that field should replace the cap proxy.
