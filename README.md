# synthetic-panel

An open-source synthetic customer panel for testing marketing copy. No API key required.

[![CI](https://github.com/StartupBros-com/synthetic-panel/actions/workflows/ci.yml/badge.svg)](https://github.com/StartupBros-com/synthetic-panel/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`synthetic-panel` shows you how a synthetic customer panel reacts to different messages, offers, headlines, or product ideas, so you can find objections and ideas before you launch. It also ranks the variants, but don't use the ranking to choose a winner: on 98 published email tests, it did about as well as a coin flip. See [How Well It Picks Winners](#how-well-it-picks-winners).

Scoring uses Semantic Similarity Rating (SSR), following the method described in arXiv:2510.08338. The default setup runs embeddings locally with `all-MiniLM-L6-v2`, so you can score reactions without an API key.

## Quickstart

On Linux, select the CPU backend to avoid downloading unneeded CUDA dependencies:

```bash
uv tool install --torch-backend cpu git+https://github.com/StartupBros-com/synthetic-panel@v0.1.1
synthetic-panel --help
```

On macOS and other platforms, omit `--torch-backend cpu` and use the default backend. Run only the install command for your platform.

For local development from a checkout:

```bash
uv venv
uv pip install -e .
uv run synthetic-panel --help
```

## Example

A real run from November 7, 2026, from a checkout of this repo: the three example personas included in the package (a SaaS founder, a skills learner and a local-services customer), two samples each, against [`examples/saas_headline_trio.json`](examples/saas_headline_trio.json).

```bash
synthetic-panel emit-prompts \
  --persona-file synthetic_panel/data/personas.example.yaml \
  --variants-file examples/saas_headline_trio.json \
  --stimulus-type headline --n-samples 2 --output prompts.json
# Claude wrote one reaction per prompt, each in its own context, into reactions.json
synthetic-panel score-reactions reactions.json
```

```text
Comparability: comparable
Comparable directional ranking. Absolute scores are directional only.
         Directional Ranking
┏━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━┓
┃ Rank ┃ Variant ┃ Directional Score ┃
┡━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━┩
│ 1    │ plain   │ 3.052             │
│ 2    │ outcome │ 2.999             │
│ 3    │ proof   │ 2.913             │
└──────┴─────────┴───────────────────┘
```

The spread is small because only the founder is the audience for these headlines; the founder alone scored them 3.39, 3.20 and 3.19. The reactions and the full results are in [`examples/sample-run/`](examples/sample-run/).

## How It Works

Your AI agent generates short customer-reaction text for each persona and variant. `synthetic-panel` then scores those reactions locally by embedding the reaction and comparing it with ordered SSR anchor statements. The output is a probability distribution across a 1-5 Likert scale plus a weighted score.

The included anchors are generic. Scores can only be compared among variants tested in the same run, with the same personas, anchors, embedding model, and temperature settings.

## How Well It Picks Winners

We ran it on 98 published email subject-line A/B tests with the winners hidden. Claude wrote one reaction for each of three personas, and the tool scored them with its default local embeddings and anchors. It ranked the real winner first in 44 of 98 tests: 45%, with a 95% range of 35% to 55%. A coin flip gets 50%.

If you have to choose between two subject lines without a live test, ask Claude directly instead. Show it both, ask which one more people would open, then ask again in a new chat with the order swapped. If the two answers disagree, it is too close to tell. On the same 98 tests, Claude Opus asked this way was right about 3 times in 4.

We have not tested other kinds of copy, the OpenAI or Gemini embedding options, or whether the objections the panel raises match what real customers say.

## What v1 Is Good For

- Reading how a target persona reacts to copy, positioning, offer, CTA, and pricing-message variants.
- Finding objections and questions to answer in your next draft.
- Running zero-key local scoring in an agent workflow.
- Keeping the scoring instrument inspectable through YAML personas and anchors.

## What v1 Is Not

- A way to choose a winner. Let real people do that.
- A replacement for customer interviews, analytics, or paid research panels.
- A source of calibrated market-size, conversion-rate, or revenue forecasts.
- A guarantee that a 4.2 means the same thing across categories, niches, or anchor revisions.
- A direct-API generation product. In v1, generation is handled by your AI agent; this package handles prompts, scoring, and packaging utilities.

## Configuration

Default `.env`:

```bash
SSR_EMBEDDING_PROVIDER=local
```

No API key is needed for the default. The first local scoring run downloads the sentence-transformers model once.

Optional API embedding providers can be configured with `SSR_EMBEDDING_PROVIDER=openai` or `SSR_EMBEDDING_PROVIDER=gemini` plus the relevant API key and provider model. Local embeddings remain the documented default.

## Limitations

- Neither the ranking nor the 1-5 scores have been shown to predict how real people will respond.
- Default anchors are generic and may not reflect the language of your niche.
- Synthetic responses inherit the strengths and weaknesses of the AI agent that generated them.
- Local embedding quality depends on the selected sentence-transformers model.
- Calibration against real customers, domain-specific anchors, and benchmark datasets is planned future work.

## License

MIT. See `LICENSE`.

## Contributions

Contributions are welcome. Please keep changes generic, avoid project-specific fixtures, include tests for behavior changes, and document any scoring or anchor changes clearly. For anchor updates, include validation showing that the ordered Likert ladder still ranks negative, neutral, and positive reactions in the expected order.

---

Built by [Will Mitchell](https://willmitchell.com) at [House of Vibe](https://houseofvibe.ai/?utm_source=github&utm_medium=repo&utm_campaign=synthetic-panel).
