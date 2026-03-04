## Objective
The objective of this experiment is to evaluate whether iterative prompt refinement improves the quality of LLM-generated abstracts relative to a human-written baseline.

Rather than relying on a single prompt attempt, we treat prompting as an iterative optimization process:

1. Generate an initial (naive) abstract.
2. Evaluate weaknesses using a structured rubric.
3. Modify the prompt to address identified deficiencies.
4. Repeat until the output improves and stabilizes.

We then compare:

- Human-written abstract (gold standard)
- Naive LLM output
- Final refined LLM output

Performance is evaluated using the statistical and rubric-based metrics defined below.

## Formulation of Success

Prompt refinement is considered successful if the refined LLM output:

- Achieves higher human preference rates,
- Demonstrates lower distance to the human baseline,
- Shows measurable improvement over the naive attempt.

Statistical significance and quantitative improvement are determined using the evaluation metrics defined in the next section.
