Primary metric:

The primary metric is preference rate, where it's the proportion at which the LLM abstract is selected, similar to A/B test metrics(example: click through rate). 
However, we cannot truly tell with preference rate alone if the LLM abstracts are better than the human baseline, because it could have been luck, similar to how the accuracy trap hides underlying issues.
To validate it, we will use a binomial test to judge whether the LLM-generated abstract is worse than the human baseline. We will ask the judges(both LLM and human) to choose which abstract better represents the paper, and it will be conducted blind.

Test Statistic:
We are going to take the estimated LLM selection rate, which is # of times LLM is chosen/total evaluations into a percentage. 


<img width="561" height="446" alt="Screenshot 2026-03-04 at 1 43 38 PM" src="https://github.com/user-attachments/assets/1701a729-2eea-444b-a580-ce34ab75e362" />

Supporting Secondary metric:

We are measuring the success by using a mixture of human and LLM ratings. 
We are going to ask another LLM and a person(not in our group) to blindly rate the human baseline, 
and the LLM generated prompt on the following categories: accuracy, completeness, clarity, tone, and grammar and groundness.
We are then going to compute the MAE  to calculate the size of the deviation from the output of the LLM from the human baseline and adjust our prompting styles 
and prompts according to the overall score and category score to try to close the gap.

<img width="346" height="412" alt="Screenshot 2026-03-04 at 1 46 21 PM" src="https://github.com/user-attachments/assets/00f0612a-444e-4afa-9d9b-da570c051201" />






