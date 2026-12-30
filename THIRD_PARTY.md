# Third-party sources

[The Mojolearn reference](scripts/mojo_reference.py) is an unchanged copy of
[reference_torch.py](https://huggingface.co/mojolearn-ai/mojolearn-162m/blob/7bb97ffcf51412d3140c70db9f46184e524c27ff/reference_torch.py)
at revision `7bb97ffcf51412d3140c70db9f46184e524c27ff`, renamed for import.
Its SHA-256 is `c50c7fcb0029453c12a41fb3b63fc363f13bae794191139a885144bdc1cdec99`.
The [model card](https://huggingface.co/mojolearn-ai/mojolearn-162m/blob/7bb97ffcf51412d3140c70db9f46184e524c27ff/README.md)
declares [Apache-2.0](licenses/Apache-2.0.txt). Credit belongs to the Mojolearn contributors. The source has no separate copyright header. No separate NOTICE appeared in the inspected upstream file list.

The extended diagnostic studies consulted three evaluators. The studies implement their own assays. The original evaluator files are excluded. Their notices are retained for attribution.

| Evaluator | Source | Notice |
|---|---|---|
| Word scoring | [copy-first-translate-later](https://github.com/mainlp/copy-first-translate-later) | [MIT](experiments/dolma/batch6/LICENSE-2604.17633) |
| Energy | [concept-energy](https://github.com/YpLarryWang/concept-energy) | [Apache-2.0](experiments/dolma/batch6/LICENSE-2611.18933) |
| Head graph | [communication-map](https://github.com/richardzhewang/communication-map) | [MIT](experiments/dolma/batch6/LICENSE-2608.22007) |

These notices apply to their respective sources. External datasets, software, tokenizer files and model weights remain subject to their own terms. The [project MIT License](LICENSE) covers the original code and documentation.
