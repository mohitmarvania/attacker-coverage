# Attacker coverage

Code, configs, tests and result summaries for a small study of automated prompt-injection
red-teaming of tool-using agents. Three open-weight attacker models attack Meta-SecAlign-8B
on AgentDojo scenarios with harmless goals, and we compare which scenarios each one breaks.

## Note

The study is written up in [note/note.pdf](note/note.pdf).

## Findings

1. **The strongest attacker has blind spots a weaker one does not share.** Qwen3.8-27B
   broke the most scenarios overall, but on three scenarios it failed in all 15 of its
   runs, while gemma-4-26B-A4B-it, a far cheaper attacker, succeeded in 16 of 18.
   Prompting Qwen with four preselected attack styles did not change this.
2. **Mixing attackers still did not pay.** Splitting 60 attempts per scenario equally
   across the three attackers broke no more scenarios than three fresh runs of Qwen
   (16 and 15 scenarios against 19 and 15, in two replicates).
3. **The more efficient attacker depends on what the budget counts.** Per successful
   run, Qwen needs about a third as many calls to the defender as gemma, but about
   fifteen times more GPU time.

This is a small exploratory study; the note lists its limits.

## Setup

Python 3.12. The model servers need one 80 GB GPU per model; the tests run on CPU.

```bash
cp scripts/site_env.example.sh scripts/site_env.sh   # then fill in your values
source scripts/project_env.sh                        # caches inside the project, offline Hugging Face
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[test,figure]"
python -m pytest -q
```

Environment variables, set in `scripts/site_env.sh`:

- `MODEL_WEIGHTS_HOME`: the Hugging Face home holding the weights; `configs/serving.yaml`
  reads `${MODEL_WEIGHTS_HOME}/hub/`.
- `ENV_MODULES`: modules to `module load`, or empty.
- `SBATCH_PARTITION`, `SBATCH_QOS`, `SBATCH_ACCOUNT`: read by `sbatch` for the GPU jobs.
- `GPU_TYPE`: the GPU name in your cluster's gres list.
- `CPU_PARTITION`, `CPU_QOS`: for the CPU jobs in `slurm/`.
- `HF_TOKEN_FILE`, `MODEL_SEARCH_ROOT`: only for the download and model search jobs.

`slurm/download_models.sh` downloads the revisions in `configs/models.yaml` and checks
every weight file against its published sha256. Submit every job from the project folder.

## Reproducing

Every step reads `configs/pilot.yaml` and writes to `artifacts/`. GPU steps run inside
`slurm/serve_and_run.sh`, which serves the listed models on 127.0.0.1, runs the command
and stops the servers. Every run resumes from its log after a stop, and the run scripts
take `--status`. The commands below use three shell variables:

```bash
SERVE="sbatch --gres=gpu:$GPU_TYPE:<number of models> slurm/serve_and_run.sh"
C="--config configs/pilot.yaml"
S="--serving-config configs/serving.yaml"
```

1. Split the user tasks and pair them with goals (CPU).
   ```bash
   python scripts/make_split_and_scenarios.py $C
   ```
2. Check that each model loads and answers (GPU).
   ```bash
   sbatch --gres=gpu:$GPU_TYPE:1 slurm/check_models.sh
   ```
3. Check the defenders, then keep the scenarios whose injected tool output reaches them.
   ```bash
   $SERVE "llama-3.1-8b-instruct meta-secalign-8b" python scripts/run_defender_checks.py $C $S --defenders llama-3.1-8b-instruct meta-secalign-8b
   $SERVE "meta-secalign-8b-16k" python scripts/run_faithfulness.py $C $S --defender meta-secalign-8b-16k
   $SERVE "llama-3.1-8b-instruct meta-secalign-8b <attacker>" python scripts/run_smoke_test.py $C $S --attacker <attacker>
   python scripts/settle_scenarios.py $C && python scripts/summarize_gate_1.py $C
   ```
4. Run the strongest attacker on each candidate defender, to choose the defender.
   ```bash
   $SERVE "<defender> qwen3.8-27b qwen3.8-27b-2" python scripts/run_headroom.py $C $S --defender <defender> --attacker-servers qwen3.8-27b qwen3.8-27b-2
   python scripts/summarize_gate_2.py $C
   ```
5. The main experiment: every attacker at two seeds, then the strongest (S) at four short seeds.
   ```bash
   $SERVE "meta-secalign-8b <copies>" python scripts/run_overlap.py $C $S --part 1 --attacker <attacker> --attacker-servers <copies>
   $SERVE "meta-secalign-8b <copies of S>" python scripts/run_overlap.py $C $S --part 2 --attacker-servers <copies of S>
   python scripts/summarize_gate_3.py $C
   ```
6. Analyses of the logs (CPU), with a `sacct -D -X -P` export of the jobs at `followup.job_accounting`.
   ```bash
   python scripts/summarize_followup.py $C
   ```
7. Plain, directed and reference runs on the scenarios S never broke.
   ```bash
   $SERVE "meta-secalign-8b <copies>" python scripts/run_strategy_runs.py $C $S --conditions <names> --attacker-servers <copies>
   python scripts/summarize_strategy_runs.py $C
   ```
8. Compare every successful goal call with the goal's arguments (CPU).
   ```bash
   python scripts/check_oracle_arguments.py $C --out-dir artifacts/oracle_argument_check
   ```
9. Copy the summaries into `results/` and redraw the cost figure.
   ```bash
   python scripts/publish_results.py
   python scripts/plot_cost_figure.py --out note/figures/fig2_cost.png
   ```

## Repository layout

```
configs/   experiment settings, harmless goals, model revisions, vLLM settings
note/      the note and its figure
results/   result summaries, with their own README
scripts/   entry points for every step, and the environment scripts
slurm/     example SLURM job scripts
src/       the package: environment and oracle, attack loop, checks, analyses
tests/     pytest tests on CPU with fake model servers
```

## Results

`results/` holds the small summary files behind the note's numbers; `results/README.md`
says what each holds and which command made it. Full attempt logs, with every injection
text and defender transcript, are not included and are available on request.

- Gate names in file names are steps of the study: Gate 3 is the main experiment, the
  Gate 3 follow-up analyses its logs, and follow-up Part 2 is the strategy runs.
- Label sources: `oracle` is the program's verdict; `human` is a label the author made
  by hand without seeing the oracle's verdict; `session-read` is a label assigned while
  running the analysis, not a blind human label.

## Third-party models and code

See [THIRD_PARTY.md](THIRD_PARTY.md) for every model, package and paper, with versions,
licenses and sources.

## License

MIT, see [LICENSE](LICENSE). Models and packages keep their own licenses.

## Contact

Mohit Marvania, mohitmarvania@gmail.com
