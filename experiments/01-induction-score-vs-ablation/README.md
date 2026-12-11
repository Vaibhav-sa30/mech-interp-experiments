# Do induction scores predict causal importance?

## Research question

Across GPT-2 Small attention heads, how well does an induction-style attention score predict the effect of ablating that head on next-token prediction for repeated-token sequences?

Disclaimer: This is a replication-inspired, exploratory experiment, not a claim of discovering induction heads or a novel circuit.

## Hypothesis

Heads with higher induction scores will tend to cause a larger increase in next-token loss when ablated on repeated sequences. The relationship may be imperfect because of redundancy, distributed computation, and limitations of the score.

## Operational definitions

- **Induction score:** for a repeated sequence `[A B C ...][A B C ...]`, measure attention from a query position in the second copy to the position immediately preceding the earlier occurrence of the query's previous token. Exclude positions where that earlier match is not defined.
- **Causal effect:** change in next-token cross-entropy on the evaluated second-copy positions when one head's output is ablated, relative to the unablated model.
- **Unit of analysis:** attention head, with repeated sequences treated as repeated evaluation examples rather than independent heads.

The exact indexing and token-position convention must be checked in the notebook before interpreting results.

## Design

1. Load pretrained GPT-2 Small using TransformerLens.
2. Generate deterministic repeated-token sequences from ordinary GPT-2 vocabulary IDs, avoiding special tokens.
3. Compute per-head induction scores across multiple sequences.
4. Measure baseline next-token cross-entropy on aligned second-copy prediction positions.
5. Ablate one head at a time and recompute the same loss.
6. Compare induction score with ablation-induced loss change.
7. Compare high-scoring heads with a random-head control and inspect uncertainty across sequences.

## Controls and checks

- Fix and report random seeds.
- Use identical token sequences and target positions for baseline and ablated runs.
- Verify that ablation changes the selected head's activations and leaves tensor shapes intact.
- Include random-head comparisons.
- Report per-sequence effects, not only a pooled mean.
- Consider a shuffled-score or rank-based analysis.
- Do not infer that a head is unimportant from a small single-head ablation effect: redundancy and the chosen task may mask its contribution.

## Limitations

Synthetic repeated-token sequences are narrow and may favour the behaviour being measured. Attention scores are descriptive proxies, not proof of a complete algorithm. Zero-ablation is an intervention that can create out-of-distribution activations. Correlation across heads does not establish that the score is a generally valid measure of causal importance.

## Outputs

Save lightweight CSV summaries and plots under `results/` and `figures/`. Do not commit model weights or large activation dumps.

## Primary reference

Olsson et al. (2022), *In-context Learning and Induction Heads*: https://arxiv.org/abs/2209.11895
