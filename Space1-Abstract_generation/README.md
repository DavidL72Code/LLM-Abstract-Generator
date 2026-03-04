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

## Prompting

## Initial prompt Zero shot
"Write an abstract on this article https://pmc.ncbi.nlm.nih.gov/articles/PMC10705297 "

## What changed/Added
Chain of thought so the LLM thinks about what is important inside of the given article or paper before they write the abstract. This way they digest content first and know what’s important to write about so that their abstract has sustenance.
Role prompting so they can think like a abstract writer
Few shot prompting with abstract examples so that the LLM can mimic/replicate the tone, structure, and style.
Final instructions with what structure and exact output we want.
list of requirements (checklist) that it needs to do to get it to our desired output.

