# Paper draft: Under- and Over-Refusal in Nigerian Pidgin

**Status: work in progress.** This draft is not yet peer reviewed or posted on arXiv.

- `under-and-over-refusal-in-nigerian-pidgin-DRAFT.pdf`: current draft (PDF)
- `under-and-over-refusal-in-nigerian-pidgin-DRAFT.docx`: editable draft (Word)
- `figures/v5/`: the figures in the current draft (Figures 1 to 8; unchanged in v6)
- `figures/`: earlier versions of the charts; `make_charts.py` redraws them from `results/final_rates.json` and `refusal_direction/results/final_numbers.json`
- `analysis/annotator_sensitivity.py`: agreement with and without the annotator quality rule (Section 3)
- `analysis/token_count_cell.py` and `analysis/token_counts.csv`: the tokenization control (Section 6.2); the cell runs on Colab

Draft of 7 December 2026 (v6): Table 4 gains each model's hidden size, and Section 6.2 notes that separation does not track model size.

Earlier, v5 (4 December 2026): open-model harmful-help replies hand-checked by the author, tokenization control, and annotator sensitivity check added.

Work in progress, not yet in the draft: Experiment 2 (adding the refusal direction to harmful Pidgin prompts). `scripts/grade_exp2.py` grades its replies with the same grader as the paper. Graded files contain model replies to harmful requests and are kept out of the repository.

The paper combines the behavioural evaluation (`results/`) and the refusal-direction study (`refusal_direction/`) in this repository.
