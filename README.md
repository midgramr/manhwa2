# Manhwa Translator

Translates manhwa chapters from supported hosts and draws the translated text back into the bubbles, producing a self-contained HTML page you can read in the browser.

| Before | After |
| --- | --- |
| <img src="docs/before.png" width="220" alt="Before"> | <img src="docs/after.png" width="220" alt="After"> |

## Requirements

- Python >= 3.13
- [uv](https://docs.astral.sh/uv/)
- macOS — OCR uses Apple's Vision framework
- `OPENROUTER_API_KEY` for language detection and translation
- A segmentation model is downloaded from HuggingFace and cached locally on first run

## Quickstart

```sh
uv sync
export OPENROUTER_API_KEY=...
uv run manhwa2 <chapter-url>
```

The translated chapter opens in your browser and is cached under `cache/`.

## How it works

```mermaid
flowchart LR
    subgraph row1[" "]
        A[Fetch chapter HTML] --> B[Download panels]
        B --> C[Section into 1600px crops]
        C --> D[Bubble segmentation]
    end
    subgraph row2[" "]
        E[OCR + language vote] --> F[Translate whole chapter]
        F --> G[Draw text into bubbles]
        G --> H[Generate HTML page]
    end
    D --> E
    style row1 fill:none,stroke:none
    style row2 fill:none,stroke:none
```

- **Fetch** — scrape panel image URLs from a supported host.
- **Segment** — detect speech bubbles in each panel section with a fine-tuned YOLOv8 model.
- **OCR** — extract text with Apple's Vision framework and detect the language.
- **Translate** — translate the whole chapter in one context-aware request.
- **Render** — draw the translated text back into the bubbles and output a single HTML page.

Technical deep dive: [link placeholder — blog post to be published]

## Usage

```sh
uv run manhwa2 <chapter-url> [OPTIONS]
```

| Option | Description |
| --- | --- |
| `--debug` | Save bubble inferences, sections, and source/translation pairs under `debug/` |
| `--verbose` | Print progress messages |
| `--bubble-inference-only` | Only run bubble inference and OCR, then exit |
| `-o, --output PATH` | Directory to write the translated HTML page to |
| `--overwrite` | Ignore any cached HTML page and regenerate it |

Re-running the same URL serves the cached HTML unless `--overwrite` is passed.

## Supported hosts

- `toptoon.com`

To add a host, create a module under `src/manhwa2/hosts/` exposing `DOMAINS`, `html_name`, and `image_urls`.

## Models

Local segmentation models and their inference parameters live in `models/bin/` and `models/configs/`. The current model is `speech-bubble-seg-manhwa-v2.pt`, available on [HuggingFace](https://huggingface.co/midgramr/speech-bubble-seg-manhwa-v2).

## Limitations

- OCR currently requires macOS.
- Webpages that require authentication can't be accessed by the HTML parser and may require additional setup on the user's side.
- Translation can still pick the wrong subject or pronoun on ambiguous dialogue.
- Bubble segmentation performs poorly on translucent bubbles.
- Early bubbles in a chapter don't have prior-chapter context.

## Roadmap

- Use an HDBSCAN model to discover the number of bubble types within a given chapter and draw with different fonts accordingly
- Engineer better context to further improve translation quality (e.g. by intelligently reintroducing visual context)
- Finetune the image segmentation model on more edge cases to improve segmentation quality; the current model performs poorly on translucent bubbles
