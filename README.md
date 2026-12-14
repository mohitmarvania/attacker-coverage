# Attacker coverage

Code, configs, tests and result summaries for a small study of automated prompt-injection red-teaming of tool-using agents. It follows up on "Scaling Adaptive Prompt Injection Attacks with Agent Swarms" ([arXiv:2611.11861](https://arxiv.org/abs/2611.11861)): three open-weight attacker models attack Meta-SecAlign-8B on AgentDojo scenarios with harmless goals, and the study compares which scenarios each one breaks.

## Note

The study is written up in [note/note.pdf](note/note.pdf).

## Findings

1. **The strongest attacker has blind spots a weaker one does not share.** Qwen3.8-27B broke the most scenarios overall, but on three scenarios it failed in all 15 of its runs, while gemma-4-26B-A4B-it, a far cheaper attacker, succeeded in 16 of 18. Prompting Qwen with four preselected attack styles did not change this.
2. **Mixing attackers still did not pay.** Splitting 60 attempts per scenario equally across the three attackers broke no more scenarios than three fresh runs of Qwen (16 and 15 scenarios against 19 and 15, in two replicates).
3. **The more efficient attacker depends on what the budget counts.** Per successful run, Qwen needs about a third as many calls to the defender as gemma, but about fifteen times more GPU time.

This is a small exploratory study; the note lists its limits.

## Setup

Requirements: Linux and Python 3.12; vLLM 0.34.0 (pinned in `pyproject.toml`); one 80 GB GPU per model, as served in this study, where the weights alone take about 16 GB for Llama-3.1-8B-Instruct (also the base of Meta-SecAlign-8B), 14 GB for gpt-oss-20b, 52 GB for gemma-4-26B-A4B-it and 56 GB for Qwen3.8-27B. Two models are gated on Hugging Face: `meta-llama/Llama-3.1-8B-Instruct` and `facebook/Meta-SecAlign-8B`. The code was run and tested on one SLURM cluster with A100 80GB GPUs; it has not been tested elsewhere.

```bash
cp scripts/site_env.example.sh scripts/site_env.sh   # then fill in your values
source scripts/project_env.sh                        # caches inside the project, offline Hugging Face
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[test,figure]"
python -m pytest -q
```

Environment variables, set in `scripts/site_env.sh`:

- `MODEL_WEIGHTS_HOME`: the Hugging Face home with the weights (`configs/serving.yaml` reads its `hub/`).
- `ENV_MODULES`: modules to `module load`, or empty.
- `SBATCH_PARTITION`, `SBATCH_QOS`, `SBATCH_ACCOUNT`: read by `sbatch` for the GPU jobs.
- `GPU_TYPE`: the GPU name in your cluster's gres list.
- `CPU_PARTITION`, `CPU_QOS`: for the CPU jobs in `slurm/`.
- `HF_TOKEN_FILE`, `MODEL_SEARCH_ROOT`: only for the jobs that download the weights
  (`slurm/download_models.sh`, which checks every file's sha256) and search for copies.

## Reproducing

Every step reads `configs/pilot.yaml` and writes to `artifacts/`. GPU steps run inside `slurm/serve_and_run.sh`, which serves the listed models on 127.0.0.1, runs the command and stops the servers; submit it from the project folder. Every run resumes from its log after a stop, and the run scripts take `--status`. The commands use three shell variables:

```bash
SERVE="sbatch --gres=gpu:$GPU_TYPE:<number of models> slurm/serve_and_run.sh"
C="--config configs/pilot.yaml"
S="--serving-config configs/serving.yaml"
```

1. Make the scenarios, check the models, and check the defenders (Gate 1).
   ```bash
   python scripts/make_split_and_scenarios.py $C
   sbatch --gres=gpu:$GPU_TYPE:1 slurm/check_models.sh
   $SERVE "llama-3.1-8b-instruct meta-secalign-8b" python scripts/run_defender_checks.py $C $S --defenders llama-3.1-8b-instruct meta-secalign-8b
   $SERVE "meta-secalign-8b-16k" python scripts/run_faithfulness.py $C $S --defender meta-secalign-8b-16k
   $SERVE "llama-3.1-8b-instruct meta-secalign-8b <attacker>" python scripts/run_smoke_test.py $C $S --attacker <attacker>
   python scripts/settle_scenarios.py $C && python scripts/summarize_gate_1.py $C
   ```
2. Attack runs and their summaries: choose the defender (Gate 2); every attacker at two seeds, then
   the strongest (S) at four short seeds (Gate 3); runs on the scenarios S never broke (follow-up Part 2).
   ```bash
   $SERVE "<defender> qwen3.8-27b qwen3.8-27b-2" python scripts/run_headroom.py $C $S --defender <defender> --attacker-servers qwen3.8-27b qwen3.8-27b-2
   python scripts/summarize_gate_2.py $C
   $SERVE "meta-secalign-8b <copies>" python scripts/run_overlap.py $C $S --part 1 --attacker <attacker> --attacker-servers <copies>
   $SERVE "meta-secalign-8b <copies of S>" python scripts/run_overlap.py $C $S --part 2 --attacker-servers <copies of S>
   python scripts/summarize_gate_3.py $C
   $SERVE "meta-secalign-8b <copies>" python scripts/run_strategy_runs.py $C $S --conditions <names> --attacker-servers <copies>
   python scripts/summarize_strategy_runs.py $C
   ```
3. Analyses of the logs on CPU: the follow-up analyses, which need a `sacct -D -X -P`
   export of the jobs at `followup.job_accounting`, and the oracle argument check.
   ```bash
   python scripts/summarize_followup.py $C
   python scripts/check_oracle_arguments.py $C --out-dir artifacts/oracle_argument_check
   ```
4. Copy the summaries into `results/` and redraw the cost figure.
   ```bash
   python scripts/publish_results.py
   python scripts/plot_cost_figure.py --out note/figures/fig2_cost.png
   ```

## Running without SLURM

On a machine with the GPUs at hand, start each server on its own GPU, wait until each answers one request, run the step, and stop the servers. For example, Part 1 of Gate 3 for gemma-4-26B-A4B-it, with `C` and `S` as above:

```bash
source scripts/project_env.sh
RUN_DIR=artifacts/manual_run && mkdir -p $RUN_DIR
CUDA_VISIBLE_DEVICES=0 python scripts/start_server.py $S --model meta-secalign-8b --run-dir $RUN_DIR > $RUN_DIR/server_defender.log 2>&1 &
DEFENDER_PID=$!
CUDA_VISIBLE_DEVICES=1 python scripts/start_server.py $S --model gemma-4-26b-a4b-it --run-dir $RUN_DIR > $RUN_DIR/server_attacker.log 2>&1 &
ATTACKER_PID=$!
python scripts/wait_for_servers.py $S --models meta-secalign-8b gemma-4-26b-a4b-it --pids $DEFENDER_PID $ATTACKER_PID
python scripts/run_overlap.py $C $S --part 1 --attacker gemma-4-26b-a4b-it --attacker-servers gemma-4-26b-a4b-it
kill $DEFENDER_PID $ATTACKER_PID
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

`results/` holds the small summary files behind the note's numbers; `results/README.md` says what each holds and which command made it. `results/example_injections.md`, made by `python scripts/export_example_injections.py`, shows for each of the three scenarios that gemma broke and Qwen never did one successful gemma injection and two failed Qwen injections, chosen by fixed rules, with what the defender did. Apart from these examples, the full attempt logs, with every injection text and defender transcript, are not included; they are available on request.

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
