<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
  <img src="assets/banner-light.png" alt="GSQ-RCO model evaluation" width="100%">
</picture>

<div align="center">

[![arXiv: GSQ](https://img.shields.io/badge/arXiv-GSQ_2604.18556-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2604.18556)
[![arXiv: RCO](https://img.shields.io/badge/arXiv-RCO_2605.00649-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.00649)
[![GSQ code](https://img.shields.io/badge/code-GSQ-181717?logo=github&logoColor=white)](https://github.com/IST-DASLab/GSQ)
[![RCO code](https://img.shields.io/badge/code-RCO-181717?logo=github&logoColor=white)](https://github.com/IST-DASLab/RCO)
[![DASLab](https://img.shields.io/badge/DASLab-GitHub-101048?logo=github&logoColor=white)](https://github.com/IST-DASLab)
[![license](https://img.shields.io/badge/license-MIT-19a34a)](#license)
[![Models: GSQ-RCO GGUF](https://img.shields.io/badge/models-GSQ--RCO_GGUF-ffd21e?logo=huggingface&logoColor=white)](https://huggingface.co/collections/ISTA-DASLab/gsq-rco-gguf)

</div>

# GSQ-RCO model evaluation

We use LightEval for GPQA-Diamond and AIME25, the LiveCodeBench source runner for code generation on the `v6` subset, and mini-SWE-agent for [DeepSWE 1.1](#4-run-deepswe-11) and [Terminal-Bench 2.1](#5-run-terminal-bench-21). All benchmarks send requests to a local OpenAI-compatible server. The examples use `inkling-2-mini` as the model name.

## 1. Serve the model

**vLLM.** For faster evaluation, we usually dequantize the GGUF weights and save them as a Hugging Face BF16 checkpoint with the model's tokenizer and chat template. Use a converter that supports Inkling 2 Mini and a vLLM build with Inkling and DSpark support. Keep the matching `mtp.safetensors` drafter and the `mtp_config` metadata in the Hugging Face checkpoint directory. Set the API model name with `--served-model-name`. [vLLM Inkling 2 Mini recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini) · [Inkling 2 Mini checkpoint files](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/main)

```bash
vllm serve /path/to/inkling-2-mini-bf16 \
  --port 8000 \
  --served-model-name inkling-2-mini \
  --reasoning-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
  --default-chat-template-kwargs '{"thinking":true,"reasoning_effort":"xhigh"}' \
  --enable-auto-tool-choice --tool-call-parser inkling
```

**llama.cpp.** Use a build with Inkling 2 Mini and DSpark support, the target GGUF with its Inkling chat template, and a matching DSpark draft GGUF. Set the API model name with `--alias`. With `--jinja`, llama.cpp selects the Inkling parser for reasoning and tool calls from the model's chat template. [llama.cpp server reference](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) · [DSpark setup and draft conversion](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md#dspark-draft-dspark) · [Inkling chat parser](https://github.com/ggml-org/llama.cpp/pull/32381)

```bash
llama-server --model /path/to/inkling-2-mini.gguf \
  --model-draft /path/to/inkling-2-mini-dspark.gguf \
  --host 127.0.0.1 --port 8080 \
  --alias inkling-2-mini --ctx-size 256000 \
  --parallel 10 --kv-unified \
  --flash-attn on --jinja \
  --reasoning on --reasoning-effort xhigh \
  --spec-type draft-dspark --spec-draft-n-max 7 \
  --spec-draft-sampling probabilistic \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0
```

The evaluation clients request up to 128,000 output tokens per completion. With llama.cpp, `--parallel 10` allows the ten completions in an AIME25 request, and `--kv-unified` shares the 256,000-token context pool across the slots. The pool must fit the active prompts and generations. Before running a benchmark, check that `/v1/models` lists `inkling-2-mini` on the port you chose. [llama.cpp completion limits](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-schema.cpp)

## 2. Run GPQA-Diamond and AIME25 with LightEval

Install LightEval with its LiteLLM extra in a Python environment. [LightEval installation](https://huggingface.co/docs/lighteval/en/installation)

```bash
python -m pip install 'lighteval[litellm]'
```

For GPQA-Diamond, accept the dataset's access terms on Hugging Face and authenticate with `hf auth login` in the evaluation environment. [GPQA dataset](https://huggingface.co/datasets/Idavidrein/gpqa) · [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

For vLLM, save the following as `inkling_vllm_litellm.yaml`. The part after `hosted_vllm/` must match `--served-model-name`. [LightEval LiteLLM setup](https://huggingface.co/docs/lighteval/en/use-litellm-as-backend)

```yaml
model_parameters:
  provider: "hosted_vllm"
  model_name: "hosted_vllm/inkling-2-mini"
  base_url: "http://localhost:8000/v1"
  api_key: ""
  timeout: 10000
  concurrent_requests: 100
  max_model_length: 256000
  generation_parameters:
    temperature: 1.0
    top_p: 1.0
    min_p: 0.0
    max_new_tokens: 128000
```

For llama.cpp, save the following as `inkling_llama_litellm.yaml`. The part after `openai/` must match `--alias`. If the OpenAI client requires a key for the unauthenticated local server, set `api_key` to a placeholder such as `local`.

```yaml
model_parameters:
  provider: "openai"
  model_name: "openai/inkling-2-mini"
  base_url: "http://localhost:8080/v1"
  api_key: ""
  timeout: 10000
  concurrent_requests: 1
  max_model_length: 256000
  generation_parameters:
    temperature: 1.0
    top_p: 1.0
    min_p: 0.0
    max_new_tokens: 128000
```

Run GPQA-Diamond with three samples per question and report mean accuracy (`pass@1`).

```bash
lighteval endpoint litellm inkling_vllm_litellm.yaml "gpqa:diamond@n=3|0" --output-dir results
```

Run AIME25 with ten samples per problem and report average accuracy (`avg@10`).

```bash
lighteval endpoint litellm inkling_vllm_litellm.yaml "aime25@n=10|0" --output-dir results
```

In both commands, `|0` selects zero-shot evaluation. Use `inkling_llama_litellm.yaml` in either command to run against llama.cpp. The server must support returning the requested number of completions per chat request. [GPQA task definition](https://github.com/huggingface/lighteval/blob/main/src/lighteval/tasks/tasks/gpqa.py) · [AIME task definition](https://github.com/huggingface/lighteval/blob/main/src/lighteval/tasks/tasks/aime.py)

## 3. Run LiveCodeBench v6

Clone LiveCodeBench and install it in its own Python environment. The `datasets` constraint keeps support for the dataset loader used by the runner. [LiveCodeBench installation](https://github.com/LiveCodeBench/LiveCodeBench#installation) · [Dataset loader compatibility](https://github.com/LiveCodeBench/LiveCodeBench/issues/107)

```bash
git clone https://github.com/LiveCodeBench/LiveCodeBench.git
cd LiveCodeBench
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e . 'datasets>=3.2,<4'
```

In `lcb_runner/lm_styles.py`, add this entry inside `LanguageModelList`. [LiveCodeBench model registry](https://github.com/LiveCodeBench/LiveCodeBench/blob/main/lcb_runner/lm_styles.py)

```python
    LanguageModel(
        "inkling-2-mini",  # Must match --served-model-name or --alias
        "inkling-2-mini",  # Name used for output paths
        LMStyle.OpenAIChat,
        datetime(2026, 1, 1),
        link=None,
    ),
```

Point the runner at the local server. Use port `8080` for llama.cpp. `local` is a placeholder for a server with authentication disabled. [LiveCodeBench API runner](https://github.com/LiveCodeBench/LiveCodeBench/blob/main/lcb_runner/runner/oai_runner.py)

```bash
export OPENAI_BASE_URL="http://localhost:8000/v1"
export OPENAI_KEY="local"
```

From the LiveCodeBench checkout, run code generation and grade the resulting solutions.

```bash
python -m lcb_runner.runner.main \
  --model inkling-2-mini \
  --scenario codegeneration \
  --release_version v6 \
  --evaluate \
  --n 3 \
  --temperature 1.0 \
  --top_p 1.0 \
  --max_tokens 128000 \
  --multiprocess 100 \
  --openai_timeout 100000 \
  --use_cache \
  --cache_batch_size 175
```

`--n 3` requests three solutions per problem. `--multiprocess 100` uses up to 100 workers for concurrent generation requests. Report `pass@1` from the `*_eval.json` file under `output/inkling-2-mini/`. The `v6` tag selects the problems added in version 6. The `release_v6` tag includes all problems through version 6. [Runner arguments](https://github.com/LiveCodeBench/LiveCodeBench/blob/main/lcb_runner/runner/parser.py) · [Dataset version definitions](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/main/code_generation_lite.py)

If the runner fails to import `HUMAN_PROMPT` or `AI_PROMPT`, run `uv pip install 'anthropic==0.42.0'` in the LiveCodeBench environment and retry. [LiveCodeBench import issue](https://github.com/LiveCodeBench/LiveCodeBench/issues/163) · [Anthropic SDK v0.42.0 exports](https://github.com/anthropics/anthropic-sdk-python/blob/v0.42.0/src/anthropic/__init__.py)

## 4. Run DeepSWE 1.1

[DeepSWE](https://github.com/datacurve-ai/deep-swe) evaluates coding agents on 113 long-horizon software engineering tasks. We use [Pier](https://github.com/datacurve-ai/pier) to run **mini-SWE-agent** against a local OpenAI-compatible inference server. Each task runs in an isolated Docker environment and is graded using held-out tests in a separate verifier environment.

The examples below use `inkling-2-mini`, served through vLLM as described in Section 1. Replace the model name and sampling parameters when evaluating another checkpoint.

### Install DeepSWE and Pier

Clone the benchmark and install Pier. DeepSWE v1.1 requires Pier newer than version 0.3.0 for separate-environment verification.

```bash
git clone https://github.com/datacurve-ai/deep-swe
uv tool install datacurve-pier
```

Make sure Docker is running:

```bash
docker info
pier run --help
```

All commands below assume the current working directory contains the `deep-swe/` checkout.

### Connect Pier to the local vLLM server

Check that the inference server responds and exposes the correct model name:

```bash
curl http://127.0.0.1:8000/v1/models
```

Pier runs mini-SWE-agent inside a restricted Docker environment. In some Pier versions, the egress proxy rejects model connections to nonstandard ports such as `8000`. A simple workaround is to forward port `80` on the Docker bridge to the vLLM server on port `8000`.

Find the current Docker bridge gateway:

```bash
BRIDGE_IP=$(docker network inspect bridge \
  -f '{{(index .IPAM.Config 0).Gateway}}')

echo "$BRIDGE_IP"
```

Install `socat` if necessary, then start the forwarder:

```bash
sudo apt-get install -y socat

sudo socat TCP-LISTEN:80,bind="$BRIDGE_IP",reuseaddr,fork \
  TCP:127.0.0.1:8000
```

Keep this process running in a separate terminal. In the terminal used for evaluation, set the bridge address again:

```bash
BRIDGE_IP=$(docker network inspect bridge \
  -f '{{(index .IPAM.Config 0).Gateway}}')

export DEEPSWE_API_BASE="http://${BRIDGE_IP}:80/v1"
```

Verify connectivity from the host and a regular Docker container:

```bash
curl --noproxy '*' "$DEEPSWE_API_BASE/models"

docker run --rm curlimages/curl \
  "$DEEPSWE_API_BASE/models"
```

These checks verify basic connectivity. They do not independently verify Pier's egress-proxy rules. The bridge gateway may change after restarting Docker, so always retrieve its current value instead of hardcoding `172.17.0.1`.

On a shared server, bind the forwarder only to the intended Docker bridge and restrict access to the inference API.

### Configure generation parameters

Pier uses its own managed mini-SWE-agent installation. An existing host installation or its configuration is not automatically reused.

Create `deepswe-generation.yaml`:

```yaml
model:
  model_kwargs:
    temperature: 1.0
    top_p: 1.0
    drop_params: true
    extra_body:
      min_p: 0.0
```

These sampling parameters follow the Inkling evaluation settings used in this repository. For other models, substitute the model's recommended settings. vLLM-specific parameters, including `top_k`, `min_p`, and `repetition_penalty`, can be supplied through `extra_body`.

For example, a model requiring `top_k=20` and `repetition_penalty=1.0` can add:

```yaml
    extra_body:
      top_k: 20
      min_p: 0.0
      repetition_penalty: 1.0
```

The existing vLLM recipe enables Inkling thinking mode and sets its reasoning effort through the server's chat-template configuration. Preserve those server settings during evaluation.

### Run a single task

Test the complete pipeline before launching the benchmark:

```bash
pier run \
  -p deep-swe/tasks \
  --env docker \
  --agent mini-swe-agent \
  --model openai/inkling-2-mini \
  --ak model_class=litellm \
  --ak config_file="$(pwd)/deepswe-generation.yaml" \
  --ae OPENAI_BASE_URL="$DEEPSWE_API_BASE" \
  --ae OPENAI_API_KEY=EMPTY \
  --n-concurrent 1 \
  --n-tasks 1 \
  --sample-seed 0
```

The `model_class=litellm` override is important. Pier otherwise selects the Responses API for model names beginning with `openai/`, while the local setup uses the Chat Completions API.

If the agent crashes on its first inference request with missing LiteLLM dependencies, add:

```bash
--ak extra_python_packages='["litellm[proxy]"]'
```

This addresses dependency issues observed in some Pier/mini-SWE-agent combinations. It is not necessary if the installed version works without it.

A successful task reports `Reward = 1.0` with no exceptions. Confirm that requests reached vLLM and that the verifier ran before proceeding.

### Run the full benchmark

For a complete evaluation, remove `--n-tasks` and `--sample-seed`:

```bash
pier run \
  -p deep-swe/tasks \
  --env docker \
  --agent mini-swe-agent \
  --model openai/inkling-2-mini \
  --ak model_class=litellm \
  --ak config_file="$(pwd)/deepswe-generation.yaml" \
  --ae OPENAI_BASE_URL="$DEEPSWE_API_BASE" \
  --ae OPENAI_API_KEY=EMPTY \
  --n-concurrent 2
```

Use `--n-concurrent` to control how many tasks run simultaneously. For example, `--n-concurrent 2` allows two trials at a time; it does not limit the total number of tasks.

Each task creates Docker resources and sends inference requests to the shared vLLM server. Start with low concurrency, particularly on a shared machine, and increase only after checking CPU, RAM, Docker network availability, and inference throughput.

To evaluate a reproducible 10-task subset instead, add:

```bash
--n-tasks 10 --sample-seed 0
```

### Inspect results

Pier stores trial results under `jobs/<job-name>/`. Open the interactive viewer:

```bash
pier view jobs
```

The main reported metrics are:

| Metric | Meaning |
|---|---|
| Reward | Fraction of tasks fully solved |
| F2P | Fraction of failing-to-passing tests passed |
| P2P | Fraction of previously passing tests preserved |
| Partial | Partial-credit test score |
| Exceptions | Trials that ended with execution errors |

For the full 113-task benchmark, the primary resolution score is the mean binary reward:

\[
\text{Resolution rate} =
\frac{\text{Successfully solved tasks}}{113}
\times 100\%.
\]

A task receives reward `1` when it passes the benchmark's success criteria and `0` otherwise. F2P, P2P, and Partial are useful diagnostics but should not be reported as the overall resolution rate.

Inspect exceptions before interpreting the final score. Infrastructure failures should be distinguished from normal unsuccessful agent attempts. Keep the denominator at 113 when reporting the benchmark, and document any rerun policy.

For reproducibility, record the DeepSWE Git commit, Pier and mini-SWE-agent versions, model checkpoint, serving configuration, sampling parameters, context length, concurrency, and number of exceptions.

### Troubleshooting

**Docker subnet exhaustion.** Concurrent evaluations may fail with:

```text
all predefined address pools have been fully subnetted
```

This means Docker has exhausted its available network subnets, not that the model failed to solve the task. On a dedicated evaluation host, remove unused networks after stopping the evaluation:

```bash
docker network prune
```

If the problem persists, configure larger Docker address pools in `/etc/docker/daemon.json`. For example, the following setting provides up to 1,024 `/24` subnets:

```json
"default-address-pools": [
  {
    "base": "10.200.0.0/14",
    "size": 24
  }
]
```

Merge this into the existing Docker JSON configuration; do not overwrite runtime settings such as the NVIDIA runtime. Check for overlaps with existing network routes before applying it. Restarting Docker may interrupt other running workloads.

**No requests reach vLLM.** Verify that vLLM is listening on the expected port, the `socat` forwarder is running, and `DEEPSWE_API_BASE` uses the current Docker bridge gateway. A host-level connection test alone does not establish that the Pier agent's restricted proxy permits the connection.

**Comparing benchmark scores.** DeepSWE scores depend on the agent harness, benchmark revision, inference configuration, and context-management policy. Only compare results directly when these settings match. For example, a result using mini-SWE-agent should not automatically be treated as equivalent to a published result obtained with Claude Code or another coding agent.

References: [DeepSWE](https://github.com/datacurve-ai/deep-swe), [Pier](https://github.com/datacurve-ai/pier), [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent), and [vLLM OpenAI-compatible serving](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/).

## 5. Run Terminal-Bench 2.1

[Terminal-Bench 2.1](https://www.tbench.ai/news/terminal-bench-2-1) evaluates agents on 89 terminal tasks. We use [Harbor](https://docs.harborframework.com/jobs/run-a-job) with Docker and mini-SWE-agent. The commands below pin the dataset to [revision 6](https://hub.harborframework.com/orgs/terminal-bench/datasets/terminal-bench-2-1/6) with `@6` to reproduce the exact task set used in our runs.

### Connect the agent to vLLM

Start vLLM with tool calling enabled as in [Section 1](#1-serve-the-model). The following commands assume Bash, [uv](https://docs.astral.sh/uv/), and Docker Engine on the same Linux host as vLLM. Run them from one working directory in a separate terminal. Set `MODEL` to the exact `--served-model-name` and adjust port `8000` if needed. Use `EMPTY` only for an unauthenticated server.

```bash
docker info
docker compose version
docker system df
BRIDGE_IP=$(docker network inspect bridge -f '{{(index .IPAM.Config 0).Gateway}}')
export TB_API_BASE="http://${BRIDGE_IP}:8000/v1"
export MODEL=inkling-2-mini
export VLLM_API_KEY=EMPTY

docker run --rm curlimages/curl -fsS \
  -H "Authorization: Bearer $VLLM_API_KEY" "$TB_API_BASE/models"
```

Check that the response lists `$MODEL`. For an authenticated endpoint, supply the key through `VLLM_API_KEY` in your shell and omit the placeholder assignment above.

Inside the task container, `127.0.0.1` points to the container itself. If the host can reach vLLM but the container cannot, check that vLLM listens on the Docker bridge address and the firewall allows access from the task network. A loopback-only server needs a bridge-bound forwarder like the one in Section 4. In that case, change `TB_API_BASE` to the forwarder's address and port. Recheck the gateway after restarting Docker.

### Configure mini-SWE-agent

Create `tb21.yaml` in your working directory. This example uses the Inkling sampling settings from Section 1.

```yaml
agent:
  step_limit: 500
model:
  context_window: 256000
  model_kwargs:
    temperature: 1.0
    top_p: 1.0
    extra_body:
      min_p: 0.0
```

Set `context_window` to the actual context limit served by vLLM, in tokens. Check `max_model_len` in the model listing or the vLLM startup log. For a different checkpoint, update the sampling parameters and use the matching tool-call and reasoning parsers in vLLM. The 500-step limit applies to each agent attempt. A task's time limit can end it earlier.

### Run a smoke test and the full suite

Define this Bash function once in the evaluation shell. It pins Harbor and the agent separately and selects OpenAI Chat Completions for the local server. Harbor installs the agent inside the task environment.

```bash
run_tb21() {
  uvx --from 'harbor==0.25.0' harbor run \
    -d terminal-bench/terminal-bench-2-1@6 \
    --env docker \
    --agent mini-swe-agent \
    --ak version=3.1.0 \
    --ak config_file="$PWD/tb21.yaml" \
    --model "openai/$MODEL" \
    --base-url "$TB_API_BASE" \
    --api-key-name VLLM_API_KEY \
    --api-format openai_chat_completions \
    -k 1 --max-retries 0 "$@"
}
```

Check the configuration, then run one task end to end.

```bash
run_tb21 -n 1 -i '*log-summary-date-ranges' --dry-run
run_tb21 -n 1 -i '*log-summary-date-ranges'
```

The dry run checks task selection and configuration. The actual smoke test should show requests reaching vLLM, tool calls in the agent trajectory, and a verifier reward. A reward of `0` can be a valid failed solution. Investigate missing rewards or setup errors before starting the full run.

```bash
run_tb21 -n 16 --dry-run
run_tb21 -n 16
```

Expect **89 trials**. We use `-n 16` for up to 16 concurrent trials per model, `-k 1` for one attempt per task, and `--max-retries 0` to disable automatic retries. Reduce `-n` if Docker pulls, CPU, RAM, or vLLM request queues become bottlenecks. The first run downloads task images and can take longer. Check available disk space before launching multiple jobs.

### Inspect results and report accuracy

Harbor writes each job to a separate directory under `jobs/`. Open the viewer or inspect the full run's directory directly. Keep the smoke test separate.

```bash
uvx --from 'harbor==0.25.0' harbor view jobs
```

For our single-attempt evaluation, report **100 × tasks with reward 1 / 89**. This check lists exceptions, keeps missing rewards in the denominator, and rejects duplicate tasks or an incomplete job. Set `JOB` to the full run's directory.

```bash
JOB='jobs/<job-name>'
python3 - "$JOB" <<'PY'
import json
import sys
from pathlib import Path

scores = {}
for path in sorted(Path(sys.argv[1]).glob("*/result.json")):
    trial = json.loads(path.read_text())
    name = trial["config"]["task"]["name"]
    if name in scores:
        raise SystemExit(f"Duplicate task: {name}")
    rewards = (trial.get("verifier_result") or {}).get("rewards") or {}
    scores[name] = rewards.get("reward")
    error = (trial.get("exception_info") or {}).get("exception_type")
    if error or scores[name] is None:
        print(name, error, "reward", scores[name])

if len(scores) != 89:
    raise SystemExit(f"Expected 89 distinct tasks, found {len(scores)}")
passed = sum(value == 1 for value in scores.values())
print(f"{passed}/89 passed ({passed / 89:.2%}), {list(scores.values()).count(None)} unscored")
PY
```

- For **setup failures**, check `job.log` and the trial's `trial.log` for image pull errors, Docker subnet exhaustion, or an unreachable API. If the agent requests `model.context_window`, verify the YAML file and the path passed to `--ak config_file`.
- For **timeouts**, check the agent trajectory and `verifier/test-stdout.txt`. A timed-out agent can still leave a passing solution. A verifier timeout with no reward leaves the task unscored.
- To **check benchmark integrity**, review `agent/mini-swe-agent.trajectory.json` for use of published benchmark solutions, hidden tests, or grader modifications. Record the network policy and disclose any exclusions alongside the raw score.

If a confirmed infrastructure issue prevented tasks from starting, fix it first, then select only those tasks in a separate job. Replace the two example names with the affected tasks.

```bash
run_tb21 -n 1 -i '*compile-compcert' -i '*sqlite-db-truncate'
```

Harbor matches the quoted patterns against namespaced task names. Check the selection with `--dry-run` before retrying. Keep one result per task, replace only the invalid attempts, and report the original score and the replacements. Keep `config.json`, `lock.json`, `tb21.yaml`, and the serving command with your results so others can reproduce the run.
