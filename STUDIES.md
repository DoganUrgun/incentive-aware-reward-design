# Study guide

## Policy evaluation

Use `python run.py reproduce <study>` from the repository root.

| Study | Task | Policy seeds |
|---|---|---|
| `fc` | Forced Coordination | 710-719 |
| `aa` | Asymmetric Advantages | 8270-8279 |
| `lbf` | Level-Based Foraging | 70-79 |

The same policies are evaluated over 30 episodes at 409,600 transitions (B) and 819,200 transitions (2B). Task return excludes training bonuses. Foraging completion is the percentage of episodes in which the team collects all three foods.

For each search, average over ten policy seeds. Table 2 reports the mean and sample standard deviation across three search means. For fixed rewards the standard deviation is across seeds. One Foraging search retained the manual reward and reuses its policy runs.

In Asymmetric Advantages, `agent_incentive_unmodified` is the reward as selected (Table A2). `agent_incentive_post_selection` adds credit for parallel preparation and clearing pots after selection (starred entries in Table 2). Both use the same three searches and policy seeds.

Use `python run.py report fc` to recalculate the summaries for a completed study. Replace `fc` with the study name and reuse its `--output` directory.

## Additional comparisons

Run `python run.py reproduce <study>` with one of these studies. Each uses B.

| Study | Comparison |
|---|---|
| `fc_controls` | Manual and recipe-aware manual, seeds 710-719 |
| `aa_controls` | Initial searches and knowledge-based manual, seeds 270-279 |
| `lbf_controls` | Initial searches and knowledge-based manual, seeds 70-79 |
| `credit_manual` | Private and shared allocation of the three manual bonuses, seeds 170-174 |
| `credit_individual` | Placement credit shared or kept by the actor, with the early dish cost on or off, seeds 70-74 |
| `credit_team` | Both placement allocations under team-return MAPPO with the dish cost on, seeds 70-74 |

Run `python credit.py` after `credit_individual` and `credit_team` to compare the two allocations on the same transitions. Run `python repair.py` for the worked example in Table 4.

## Optional reward search

New searches use `gpt-6.1-sol` with high reasoning effort for all three methods. The defaults are in [settings.py](incentive_aware/settings.py). The Table 2 searches used the provider defaults for temperature and top-p and a limit of 16,000 output tokens per response.

Install the search dependencies and preview the search without making API calls.

```text
python -m pip install -r requirements-search.txt
python run.py search forced_coordination --method all --plan
```

For a paid search, set `OPENAI_API_KEY` in your environment and replace `--plan` with `--execute`. Run each search in a separate directory with `--output runs/fc1`, `--output runs/fc2` and `--output runs/fc3`.

| Task | Search argument |
|---|---|
| Forced Coordination | `forced_coordination` |
| Asymmetric Advantages | `asymmetric_advantages` |
| Level-Based Foraging | `lbf_10x10_3food` |

Choose `--method eureka`, `--method agent`, `--method incentive` or `--method all`. In Asymmetric Advantages and Foraging, use `--method all --initial-reports` for the initial searches. For the extended report, run `--method incentive` in a new directory and retain the original comparator programs.

The [prompt files](prompts/) contain the instructions, task descriptions and request templates. The search code fills each request with the current reward and development records.
