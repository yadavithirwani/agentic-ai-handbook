<div align="center">

# 📘 The Agentic AI Handbook

### From "I've called an LLM API" to "I ship agents people trust"

Hands-on notebooks for **LangGraph**, **Pydantic AI**, **MCP**, **coding agents** and **agent evals**,<br/>written from lessons learned building LLM agents for real forecasting teams.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](#-quickstart)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](notebooks/01_langgraph_starter.ipynb)
[![Pydantic AI](https://img.shields.io/badge/Pydantic_AI-2.x-E92063?style=for-the-badge&logo=pydantic&logoColor=white)](notebooks/02_pydantic_ai_starter.ipynb)
[![MCP](https://img.shields.io/badge/MCP-SDK_v2-000000?style=for-the-badge)](notebooks/03_mcp_tools_for_agents.ipynb)
[![No API key needed](https://img.shields.io/badge/runs_offline-no_API_key_needed-2ea44f?style=for-the-badge)](#-quickstart)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

</div>

---

## ✨ Why this exists

Most agent tutorials stop at the demo. In production I learned that the hard parts are different: **structured outputs, tool design, human approval, and evaluation**. This handbook teaches those from day one.

Every notebook **runs offline first** with test models and plain Python, so you can learn the mechanics for free. Then set one environment variable to swap in a real LLM.

## 🗺️ The path

| # | Notebook | You'll learn | Time |
|---|---|---|---|
| 01 | [**LangGraph starter**](notebooks/01_langgraph_starter.ipynb) | State, nodes, conditional edges, reducers, checkpointer memory, **human-in-the-loop with `interrupt`** | 25 min |
| 02 | [**Pydantic AI starter**](notebooks/02_pydantic_ai_starter.ipynb) | Typed outputs, tools, dependency injection, self-correction with `ModelRetry`, **unit-testing agents** | 25 min |
| 03 | [**MCP: tools for any agent**](notebooks/03_mcp_tools_for_agents.ipynb) | Build an MCP server, call it from a raw client, plug it into an agent, **MCP design tips** | 20 min |
| 04 | [**Build a coding agent**](notebooks/04_build_a_coding_agent.ipynb) | The read → edit → test loop behind Claude Code / Codex / Cursor, sandboxing, stop conditions | 25 min |
| 05 | [**Evals & human-in-the-loop**](notebooks/05_evals_and_human_in_the_loop.ipynb) | Output checks, **trajectory checks**, LLM-as-judge, acceptance rate as your north-star metric | 25 min |
| 06 | [**Async subagents**](notebooks/06_async_subagents.ipynb) | Sequential vs parallel vs **background subagents** (start / check / collect / cancel), timeouts, LangGraph `Send` fan-out | 20 min |
| 📓 | [**Field notes**](LESSONS.md) | 12 lessons from putting agents in front of real users | 10 min |

```mermaid
flowchart LR
    A[01 LangGraph<br/>workflows as graphs] --> B[02 Pydantic AI<br/>typed, testable agents]
    B --> C[03 MCP<br/>reusable tools]
    C --> D[04 Coding agent<br/>the agent loop]
    D --> E[05 Evals + HITL<br/>earning trust]
```

## 🚀 Quickstart

```bash
git clone https://github.com/yadavithirwani/agentic-ai-handbook.git
cd agentic-ai-handbook
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/
```

**Want a real model?** Set one variable before launching Jupyter. Any [Pydantic AI model string](https://ai.pydantic.dev/models/) works:

```bash
export HANDBOOK_MODEL="anthropic:claude-sonnet-5-5"   # plus ANTHROPIC_API_KEY
# or
export HANDBOOK_MODEL="openai:gpt-4.1-mini"           # plus OPENAI_API_KEY
```

## 🧠 The big ideas, in one screen

> **1. Agents are workflows first, LLMs second.** Draw the graph. Most nodes don't need a model.
>
> **2. Type everything.** `output_type=MyModel` turns an LLM into a function you can trust and test.
>
> **3. Tools are your product.** A good MCP server outlives every agent built on top of it.
>
> **4. The agent proposes, a human approves.** Human-in-the-loop is a feature, not a fallback.
>
> **5. Measure acceptance, not vibes.** If users don't accept the agent's suggestions, nothing else matters.

## 🤝 Contributing

Found a bug, have a better example, or want a notebook on a new framework? Open an issue or a PR. Notebooks are generated from [`build_notebooks.py`](build_notebooks.py), so edit that file and run it.

For a deeper dive on *what* to measure, see the companion repo **[eval-atlas](https://github.com/yadavithirwani/eval-atlas)**.

🎨 **New to machine learning itself?** The sister handbook **[visual-ml-handbook](https://github.com/yadavithirwani/visual-ml-handbook)** teaches ML from zero, one picture at a time: gradient descent, PCA, and a neural network built from scratch.

---

<div align="center">
Made by <a href="https://www.linkedin.com/in/yadavi/">Yadavi Thirwani</a> · If this helped you, a ⭐ helps others find it.
</div>
