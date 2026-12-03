# Grounded Policy Learning for Computer Use Agents

<p align="center">
  <a href="https://yanghyeonseo.github.io/grounded-policy-learning"><img src="https://img.shields.io/badge/Project-Page-blue?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZXNtb2tlIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCI%2BPGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiLz48ZWxsaXBzZSBjeD0iMTIiIGN5PSIxMiIgcng9IjQuMiIgcnk9IjEwIi8%2BPHBhdGggZD0iTTIgMTJoMjAiLz48L3N2Zz4%3D" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.04357"><img src="https://img.shields.io/badge/arXiv-2612.04357-b31b1b?logo=arxiv" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/yanghs1018/GPL-Data"><img src="https://img.shields.io/badge/Dataset-GPL--Data-ffd21e?logo=huggingface" alt="GPL-Data"></a>
  <a href="https://huggingface.co/datasets/yanghs1018/CUASense"><img src="https://img.shields.io/badge/Benchmark-CUASense-ffd21e?logo=huggingface" alt="CUASense"></a>
</p>

> [Hyunseo Yang](https://hsyang.com)<sup>1,2\*</sup>, [Byungwoo Jeon](https://rootyjeon.github.io/)<sup>1\*</sup>, [Jinheon Baek](https://jinheonbaek.github.io/)<sup>1&dagger;</sup>, [Jinwoo Shin](https://alinlab.kaist.ac.kr/)<sup>1&dagger;</sup><br>
> <sup>1</sup>KAIST, <sup>2</sup>Seoul National University
>
> <sup>\*</sup>Equal contribution, <sup>&dagger;</sup>Equal advising

This repository provides the training data of **Grounded Policy Learning (GPL)** and the code to run **CUASense**.

## Setup

```bash
pip install -r requirements.txt
python setup_agents.py    # official agent code of Qwen3.5 and UI-Venus-2, at pinned commits
```

## GPL-Data

**GPL-Data** is the training data of Grounded Policy Learning (GPL). It holds counterfactual state pairs built from 1K AgentNet trajectories, and the [dataset card](https://huggingface.co/datasets/yanghs1018/GPL-Data) describes its files and formats.

```bash
hf download yanghs1018/GPL-Data --repo-type dataset --local-dir data/GPL-Data
```

## CUASense

**CUASense** measures how much the action of an agent changes when only the current screenshot changes, reported as the Screen Sensitivity Index (SSI). The [dataset card](https://huggingface.co/datasets/yanghs1018/CUASense) describes its files and the protocol.

```bash
hf download yanghs1018/CUASense --repo-type dataset --local-dir data/CUASense
```

Serve the model with an OpenAI-compatible server, for example vLLM (tested with 0.25.1).

```bash
vllm serve Qwen/Qwen3.5-9B --served-model-name qwen35 --generation-config vllm \
    --max-model-len 32768 --limit-mm-per-prompt '{"image": 3}'
```

`--policy` is `qwen35` for `Qwen/Qwen3.5-9B` or `venus2` for `inclusionAI/UI-Venus-2-9B`, and `--model` is the name the server gives the model.

```bash
python -m cuasense.run   --policy qwen35 --data data/CUASense --model qwen35 --out runs/qwen35
python -m cuasense.score --data data/CUASense --run runs/qwen35
```

`cuasense.run` samples 8 responses per context at temperature 1.0 and top-p 0.9, the protocol of the benchmark. `cuasense.score` prints the SSI over all inputs and per edit level, with 95% confidence intervals.

`--images` sets the number of screenshots in a prompt, and `--max-pixels` scales every screenshot down to at most that many pixels. With `--images`, serve the model with the same limit of images per prompt. `--max-tokens` sets the longest response.

## Other policies

A policy is one file in `gpl/policies/`, and `--policy` takes its name. To add a model, copy `gpl/policies/template.py` and fill in its prompt and response format. The docstrings give the formats of the arguments and the return values. No other file changes.

- The server must return several responses per request.
- To change the prompt format of a policy beyond the options above, copy its file under a new name.

## Acknowledgements

The Qwen3.5 policy uses the agent of [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B) in [OSWorld](https://github.com/xlang-ai/OSWorld), and the UI-Venus-2 policy uses the agent of [UI-Venus](https://github.com/inclusionAI/UI-Venus). GPL-Data and CUASense are built on AgentNet and AgentNetBench of [OpenCUA](https://github.com/xlang-ai/OpenCUA).

## License

The code is released under the [MIT License](LICENSE). The agent code that `setup_agents.py` downloads is not part of this repository and remains under the terms of its sources.

## Citation

```bibtex
@article{yang2026gpl,
  title={Grounded Policy Learning for Computer Use Agents},
  author={Yang, Hyunseo and Jeon, Byungwoo and Baek, Jinheon and Shin, Jinwoo},
  journal={arXiv preprint arXiv:2612.04357},
  year={2026}
}
```
