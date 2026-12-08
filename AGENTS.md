# AGENTS.md

## Project overview

This neuroscience course project uses an MNIST classifier to study neural encoding, decoding, and information in an artificial neural network.

- Read the relevant sections of the [experiment outline](documents/outline.md) before changing experiment code or analysis. See the [collaboration guide](documents/introduction.md) for file ownership, interfaces, and deliverables.
- Check `git status --short` before editing and preserve unrelated work. When a task changes a shared interface, dataset split, or metric definition, update the affected callers and documentation together.

## Setup commands

- Use Python 3.12 as specified in `.python-version`. From the repository root, run `uv sync --locked` to install the locked environment and `uv run --locked` to run project commands.
- When the task requires a dependency change, use `uv` to update `pyproject.toml` and `uv.lock` together.

## Repository structure

| Path | What belongs there |
| --- | --- |
| `src/neural_coding/` | The importable Python package, including data loading, MLP training, activation extraction, and reusable analysis code. |
| `src/neural_coding/utils/` | Small helpers shared across experiments. Keep experiment-specific logic with the code that uses it. |
| `notebooks/` | Experiment configuration, exploratory analysis, and plots. Import reusable logic from the package and read data through repository-relative paths or explicit configuration. |
| `documents/` | The experiment plan and collaboration documentation. |
| `report/` | Presentation slides and any required final report. |

Create planned directories when a deliverable needs them. Reuse existing modules before adding files, and keep imports and documentation aligned with any structural changes.

## Python style and comments

- Follow PEP 8 conventions for new Python code. Use four spaces for indentation, `snake_case` for modules, functions, and variables, and `PascalCase` for classes. Keep formatting consistent with surrounding code.
- Use descriptive names and add type hints to new or changed public function signatures. Keep functions focused and make experiment settings such as seeds and thresholds easy to find.
- Write new code comments and docstrings in English. Use concise docstrings on public functions and classes to describe their purpose and, where relevant, input shapes, axis order, return values, units, and assumptions.
- Use inline comments to explain why a choice was made when the reason is easy to miss, especially for data leakage safeguards, numerical stability, or interpretation of a metric. Update comments and docstrings when the behavior they describe changes.

## Experiment conventions

- Use the same MLP checkpoint and 128 post-ReLU activations from the second hidden layer across all three main experiments. Keep sample IDs, labels, split assignments, and activation rows aligned, with consistent neuron ordering.
- Fit the MLP on the training split, fit the Gaussian decoder and determine bin boundaries on the calibration split, and use the official test split for final evaluation. Compare decoders on the same test examples. Use true classes as confusion matrix rows and predicted classes as columns.
- Record seeds for splitting, training, and sampling, along with preprocessing settings and the checkpoint identifier. Label plots with the split, metric units, and the meaning of any error bars.
- Report binned single-neuron mutual information in bits and the population-size curve in terms of Gaussian decoding accuracy. Check that the 128-neuron result matches the full Gaussian decoder in the decoding experiment. Treat input noise as an optional extension described in the experiment outline.
- Report metrics and plots from actual runs. Clearly label examples and analyses that have yet to run.

## Verification and handoff

- For documentation changes, check local links, paths, and equations, then run `git diff --check`.
- For Python changes, run the checks relevant to the change. Until a test suite is configured, use `uv run --locked python -c "import neural_coding"` as a package import check and validate the changed behavior through its normal entry point on a small sample.
- For experiment or notebook changes, use a small sample to check shapes, label alignment, and metric calculations. Before delivering full results, run the relevant notebook or script from the start and inspect the generated plots.
- Summarize the changes, the checks actually run, and the relevant experiment settings. If data, dependencies, or runtime constraints limit verification, state what remains to be checked.

## Pull requests

- Use a short English title in the form `<type>: <imperative summary>`, following the repository's commit subjects. Use `docs:` for documentation-only changes, for example `docs: add pull request guidelines`.
- Keep the PR focused on one change. In the description, use **Summary** to explain what changed and why, and **Validation** to list the checks actually run and their results. State what remains unverified and why. Link related issues when applicable.
- For experiment changes, identify the affected experiment and describe any changes to the data split, model checkpoint, or metric. Include relevant plots or results when available and provide enough information for reviewers to reproduce them.
