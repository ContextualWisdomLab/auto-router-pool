# ADR 0043: Scraping and Playwright difficulty in the classifier prompt

## Context

On 2026-12-31 the operator directed that a scraping (crawling) prompt be
written and reflected in auto-router-pool (#286), then corrected the scope
twice: official-API preference, robots.txt and terms compliance, access
control, provenance recording, parser failure handling and fixture tests
belong to the scraping software, not to this prompt; and Playwright browser
control, as agentic work, belongs in the difficulty judgment. Two further
corrections followed the same day: JavaScript-heavy rendering sites (static
HTML holding only template placeholders, data filled after script execution)
and AST analysis of JavaScript bundles are judged by the data path that must
be traced, not by script volume or bundle size. The tier
definitions and examples named no scraping or Playwright criterion, so a
collection request was classified without regard to how much judgment it
still needed, and the vision step named screen manipulation generally,
which also captures DOM-driven Playwright control.

## Decision

- `tiers.classifier_prompt` states the scraping and Playwright criterion in
  its code step, only when a code tier is published, naming only published
  tiers: fixed URL/selector/field/pagination rules or fixed locator and
  wait conditions go to the lowest published code tier; designing for a new
  site or page (selectors, auth flow, block handling, modal/iframe/new tab,
  infinite scroll, download/upload, session keeping, DOM-change retry) is
  agentic design and goes to the higher published code tiers. Page, click
  and tool-call counts alone never raise difficulty.
- `AUTO_DEFINITIONS` and `AUTO_EXAMPLES` carry the same ladder: explicit
  field extraction from given HTML is the simple tier; summarizing given
  page content is chat, not scraping; fixed-rule collection and fixed
  Playwright scripts are the low-effort code tier; new-site crawler design
  and new-page Playwright design are the code tier; multi-site collection
  pipelines, data-quality verification, collection-failure analysis,
  re-login flow design, intermittent UI failure analysis and parallel
  browser operation are the ops tier.
- DOM and accessibility-tree Playwright control is not vision. Only
  screenshot visual-layout judgment is the vision tier, and the prompt's
  vision step now says so instead of naming screen manipulation generally.
- JavaScript rendering follows the same ladder: a known data API endpoint
  and parameters collectable without a browser is the low-effort code tier;
  tracing network requests to find the data API, or fixing render-complete
  conditions and dynamic locators and contrasting screen with API response,
  is the code tier; multi-menu/search-condition collection, session-dependent
  data, and chart/dashboard data-path divergence are the ops tier.
- AST analysis likewise: mechanical AST queries with a fixed pattern and
  tool are the low-effort code tier; reverse-tracing endpoints, parameters,
  call conditions and state/data-flow links in a minified bundle (source map
  or not) is the code tier; obfuscation, dynamic code generation, multi-chunk
  module relations, missing source maps, WebAssembly linkage and
  static-versus-runtime trace divergence are the ops tier. AST work is
  frontier only when the existing frontier criteria are separately met.
- Reverse-engineering an undocumented site API follows the same ladder:
  running a recording tool by a fixed procedure is the low-effort code tier;
  writing and testing a single-endpoint client from already-recorded requests
  is the code tier; exploring the site, recording requests, inferring
  endpoints, schema, auth, session and pagination, generating a typed client
  and verifying live behaviour is the ops tier by default, including request
  signing or token-generation logic traced by static analysis against runtime
  traces. Duration alone never makes it frontier.
- Software concerns stay out of the prompt. The classifier judges
  difficulty only.

## Verification

- `tests/test_contract_consistency.py::ScrapingAndPlaywrightPromptTest`
  proves the definitions and examples carry the criteria, the scraping
  sentence appears only with a published code tier, no published subset
  names an unpublished tier, and software-concern phrases stay out.
- Live proof is the applied refresh on s1 publishing the new
  `classification_prompt` and `tier_definitions` on the `auto` row of
  `/model/info`.
