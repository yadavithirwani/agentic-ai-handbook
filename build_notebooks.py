"""Generates the handbook notebooks. Run: python build_notebooks.py"""
import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).parent / "notebooks"
OUT.mkdir(exist_ok=True)

MODEL_CELL = '''import os
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")  # keep notebook output clean
# Every notebook runs offline first (TestModel / FunctionModel / plain Python).
# Set a real model to try the "with a real LLM" cells, e.g.:
#   export HANDBOOK_MODEL="anthropic:claude-sonnet-5-5"   (needs ANTHROPIC_API_KEY)
#   export HANDBOOK_MODEL="openai:gpt-4.1-mini"           (needs OPENAI_API_KEY)
REAL_MODEL = os.getenv("HANDBOOK_MODEL")
print("Real model:", REAL_MODEL or "not set, running offline only")'''


def nb(name, cells):
    book = nbf.v4.new_notebook()
    book.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, src in cells:
        book.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    nbf.write(book, OUT / name)


# ---------------------------------------------------------------- 01 LangGraph
nb("01_langgraph_starter.ipynb", [
("md", """# 01 · LangGraph starter: state, nodes, edges, memory, human-in-the-loop

**Who this is for:** you know Python, you have called an LLM API, and now you want an agent you can *reason about*.

LangGraph's big idea: **an agent is a state machine.** You define
1. **State**: a typed dict every node reads and updates,
2. **Nodes**: plain Python functions `state -> partial update`,
3. **Edges**: fixed or conditional routes between nodes.

We build a small *signal-review agent* (the kind of loop I used in forecasting work): it gathers market signals, scores them, and either auto-recommends or escalates to a human. Everything here runs **without an API key**; the LLM slots in at the end."""),
("code", MODEL_CELL),
("md", "## 1. State\n`Annotated[list, operator.add]` tells LangGraph to **append** to that key instead of overwriting it: that's a *reducer*."),
("code", '''import operator
from typing import Annotated, TypedDict

class ReviewState(TypedDict):
    topic: str
    signals: Annotated[list[dict], operator.add]   # appended by each node
    risk_score: float
    decision: str
    log: Annotated[list[str], operator.add]'''),
("md", "## 2. Nodes are just functions\nEach node returns **only the keys it changes**."),
("code", '''SIGNAL_DB = {
    "competitor launch": [{"source": "news", "impact": 0.7}, {"source": "pricing", "impact": 0.4}],
    "supply delay":      [{"source": "logistics", "impact": 0.9}],
    "minor label update": [{"source": "regulatory", "impact": 0.1}],
}

def gather_signals(state: ReviewState) -> dict:
    found = SIGNAL_DB.get(state["topic"], [])
    return {"signals": found, "log": [f"gathered {len(found)} signals"]}

def score(state: ReviewState) -> dict:
    s = max((x["impact"] for x in state["signals"]), default=0.0)
    return {"risk_score": s, "log": [f"risk score = {s:.2f}"]}

def auto_recommend(state: ReviewState) -> dict:
    return {"decision": "auto: keep forecast, monitor weekly", "log": ["low risk, auto-recommended"]}

def escalate(state: ReviewState) -> dict:
    return {"decision": "escalated to analyst", "log": ["high risk, escalated"]}'''),
("md", "## 3. Edges, including a conditional route\nA router function returns the **name of the next node**."),
("code", '''from langgraph.graph import StateGraph, START, END

def route(state: ReviewState) -> str:
    return "escalate" if state["risk_score"] >= 0.6 else "auto_recommend"

g = StateGraph(ReviewState)
g.add_node("gather_signals", gather_signals)
g.add_node("score", score)
g.add_node("auto_recommend", auto_recommend)
g.add_node("escalate", escalate)
g.add_edge(START, "gather_signals")
g.add_edge("gather_signals", "score")
g.add_conditional_edges("score", route, ["auto_recommend", "escalate"])
g.add_edge("auto_recommend", END)
g.add_edge("escalate", END)
app = g.compile()

for topic in ["minor label update", "supply delay"]:
    out = app.invoke({"topic": topic, "signals": [], "risk_score": 0.0, "decision": "", "log": []})
    print(f"{topic!r:24} -> {out['decision']}  | trace: {out['log']}")'''),
("md", "See the graph as a diagram (paste the output into https://mermaid.live):"),
("code", "print(app.get_graph().draw_mermaid())"),
("md", """## 4. Memory with a checkpointer
A **checkpointer** saves state after every step, keyed by `thread_id`. That gives you conversation memory, crash recovery, and time travel for free."""),
("code", '''from langgraph.checkpoint.memory import InMemorySaver

app_mem = g.compile(checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "forecast-42"}}
app_mem.invoke({"topic": "competitor launch", "signals": [], "risk_score": 0.0, "decision": "", "log": []}, cfg)

snap = app_mem.get_state(cfg)
print("saved decision:", snap.values["decision"])
print("steps in history:", len(list(app_mem.get_state_history(cfg))))'''),
("md", """## 5. Human-in-the-loop with `interrupt`
In production the most valuable pattern I used was **"the agent proposes, a human approves"**. `interrupt()` pauses the graph and persists it; `Command(resume=...)` continues it with the human's answer."""),
("code", '''from langgraph.types import interrupt, Command

def human_review(state: ReviewState) -> dict:
    answer = interrupt({"question": f"Approve action for '{state['topic']}'?", "risk": state["risk_score"]})
    return {"decision": f"{state['decision']} | human said: {answer}", "log": [f"human: {answer}"]}

g2 = StateGraph(ReviewState)
for name, fn in [("gather_signals", gather_signals), ("score", score), ("auto_recommend", auto_recommend),
                 ("escalate", escalate), ("human_review", human_review)]:
    g2.add_node(name, fn)
g2.add_edge(START, "gather_signals"); g2.add_edge("gather_signals", "score")
g2.add_conditional_edges("score", route, ["auto_recommend", "escalate"])
g2.add_edge("escalate", "human_review"); g2.add_edge("human_review", END); g2.add_edge("auto_recommend", END)
hitl = g2.compile(checkpointer=InMemorySaver())

cfg = {"configurable": {"thread_id": "hitl-1"}}
first = hitl.invoke({"topic": "supply delay", "signals": [], "risk_score": 0.0, "decision": "", "log": []}, cfg)
print("paused with:", first["__interrupt__"][0].value)

final = hitl.invoke(Command(resume="approved, cut Q3 forecast by 8%"), cfg)
print("final:", final["decision"])'''),
("md", """## 6. Swap a node for an LLM
Any node can call a model. Keep the **graph deterministic** and let the LLM do the fuzzy part (here: summarising why). Runs only if `HANDBOOK_MODEL` is set."""),
("code", '''if REAL_MODEL:
    from pydantic_ai import Agent
    explainer = Agent(REAL_MODEL, instructions="Explain forecast risk to a business user in 2 sentences.")

    async def explain(state: ReviewState) -> dict:
        r = await explainer.run(f"Topic: {state['topic']}. Signals: {state['signals']}. Risk {state['risk_score']}.")
        return {"log": [f"LLM: {r.output}"]}

    g3 = StateGraph(ReviewState)
    g3.add_node("gather_signals", gather_signals); g3.add_node("score", score); g3.add_node("explain", explain)
    g3.add_edge(START, "gather_signals"); g3.add_edge("gather_signals", "score"); g3.add_edge("score", "explain"); g3.add_edge("explain", END)
    print((await g3.compile().ainvoke({"topic": "supply delay", "signals": [], "risk_score": 0.0, "decision": "", "log": []}))["log"][-1])
else:
    print("Set HANDBOOK_MODEL to run this cell.")'''),
("md", """## Takeaways
- **Model the workflow as a graph first**, then decide which nodes need an LLM. Most don't.
- **Reducers** (`operator.add`) stop nodes from overwriting each other's work.
- **Checkpointers** give you memory, resumability and an audit trail.
- **`interrupt` + `Command(resume=...)`** is the cleanest human-in-the-loop pattern I know.

Next: [02 · Pydantic AI starter](02_pydantic_ai_starter.ipynb)"""),
])

# ---------------------------------------------------------------- 02 Pydantic AI
nb("02_pydantic_ai_starter.ipynb", [
("md", """# 02 · Pydantic AI starter: typed agents you can test

Pydantic AI feels like FastAPI for agents: **typed inputs, typed outputs, dependency injection, and a test model** so you can unit-test agent code without paying for tokens.

We cover: a first agent → structured output → tools → dependencies → validation retries → testing with `TestModel` and `FunctionModel`."""),
("code", MODEL_CELL),
("md", "## 1. A first agent, run offline with `TestModel`\n`TestModel` is a fake LLM that returns schema-valid data. Perfect for wiring things up."),
("code", '''from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

agent = Agent(TestModel(), instructions="You are a concise assistant.")
result = await agent.run("Say hi")
print(result.output)
print(result.usage)'''),
("md", "## 2. Structured output\nGive `output_type` a Pydantic model and the agent **must** return that shape. No regex-parsing of LLM text."),
("code", '''from pydantic import BaseModel, Field

class Recommendation(BaseModel):
    action: str = Field(description="What the user should do")
    confidence: float = Field(ge=0, le=1)
    reasons: list[str]

rec_agent = Agent(TestModel(), output_type=Recommendation,
                  instructions="Recommend a forecast adjustment with reasons.")
out = (await rec_agent.run("Competitor launched early. Adjust?")).output
print(type(out).__name__, out)'''),
("md", "## 3. Tools\nDecorate a function with `@agent.tool_plain` (no context) or `@agent.tool` (gets `RunContext`). The docstring becomes the tool description the model sees, so **write it for the model**.\n\n> `TestModel` fills tool arguments with dummy values (like `'a'`), so the metric comes back as `0.0`. That's expected: it proves the wiring works. Section 6 scripts realistic calls."),
("code", '''tool_agent = Agent(TestModel(), instructions="Use tools to answer.")

@tool_agent.tool_plain
def get_metric(name: str) -> float:
    """Return the latest value of a business metric by name, e.g. 'weekly_sales'."""
    return {"weekly_sales": 1250.0}.get(name, 0.0)

r = await tool_agent.run("What are weekly sales?")
calls = [p.tool_name for m in r.all_messages() for p in getattr(m, "parts", []) if p.part_kind == "tool-call"]
print("tools called:", calls)
print("output:", r.output)'''),
("md", "## 4. Dependencies (`deps_type`)\nPass DB clients, user info or config into tools **without globals**. This is what makes agents testable and multi-tenant."),
("code", '''from dataclasses import dataclass
from pydantic_ai import RunContext

@dataclass
class Deps:
    client_name: str
    metrics: dict[str, float]

dep_agent = Agent(TestModel(), deps_type=Deps)

@dep_agent.instructions
def who(ctx: RunContext[Deps]) -> str:
    return f"You help analysts at {ctx.deps.client_name}."

@dep_agent.tool
def metric(ctx: RunContext[Deps], name: str) -> float:
    """Look up a metric for the current client."""
    return ctx.deps.metrics.get(name, 0.0)

r = await dep_agent.run("weekly sales?", deps=Deps("Acme", {"weekly_sales": 99.0}))
print(r.output)'''),
("md", "## 5. Validation and self-correction with `ModelRetry`\nRaise `ModelRetry` inside a tool or output validator and the error goes **back to the model** so it can fix itself."),
("code", '''from pydantic_ai import ModelRetry

strict = Agent(TestModel(), output_type=Recommendation, retries=2)

@strict.output_validator
def must_have_reasons(out: Recommendation) -> Recommendation:
    if not out.reasons:
        raise ModelRetry("Give at least one reason.")
    return out

print((await strict.run("Adjust?")).output)'''),
("md", "## 6. Scripted tests with `FunctionModel`\n`FunctionModel` lets you script exactly what the \"LLM\" does, so you can test that your agent handles a tool call and then a final answer."),
("code", '''from pydantic_ai.models.function import FunctionModel, AgentInfo
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart

def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:                                    # first turn: call the tool
        return ModelResponse(parts=[ToolCallPart("get_metric", {"name": "weekly_sales"})])
    return ModelResponse(parts=[TextPart("Weekly sales are 1250.")])  # after tool result

with tool_agent.override(model=FunctionModel(scripted)):
    r = await tool_agent.run("weekly sales?")
assert r.output == "Weekly sales are 1250."
print("test passed:", r.output)'''),
("md", "## 7. With a real model"),
("code", '''if REAL_MODEL:
    real = Agent(REAL_MODEL, output_type=Recommendation,
                 instructions="You advise demand forecasters. Be specific and cautious.")
    print((await real.run("A competitor launched 2 months early in our biggest market. Adjust the forecast?")).output)
else:
    print("Set HANDBOOK_MODEL to run this cell.")'''),
("md", """## Takeaways
- **`output_type`** turns an LLM into a typed function.
- **Tool docstrings are prompts.** Write them for the model.
- **`deps_type`** keeps agents testable; no globals.
- **`TestModel` / `FunctionModel`** let you put agents in CI.

Next: [03 · MCP tools for agents](03_mcp_tools_for_agents.ipynb)"""),
])

# ---------------------------------------------------------------- 03 MCP
nb("03_mcp_tools_for_agents.ipynb", [
("md", """# 03 · MCP: give any agent your tools

**Model Context Protocol (MCP)** is a standard way to expose tools and data to *any* agent or AI app. Write the server once; Claude, Cursor, Pydantic AI, LangGraph and others can all use it.

In forecasting work, the MCP server was the most reusable piece: it encoded the domain logic (1,500+ metrics) once, and every agent we built plugged into it. Here we build a tiny version."""),
("code", MODEL_CELL),
("md", "## 1. Write an MCP server with `MCPServer` (MCP Python SDK v2)\nType hints become the tool schema; the docstring becomes the description."),
("code", '''from pathlib import Path

Path("metrics_server.py").write_text(\'\'\'
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("metrics")
METRICS = {"weekly_sales": 1250.0, "market_share": 0.18, "price_index": 1.04}

@mcp.tool()
def list_metrics() -> list[str]:
    """List the names of all available business metrics."""
    return sorted(METRICS)

@mcp.tool()
def get_metric(name: str) -> float:
    """Return the latest value of one metric. Call list_metrics first if unsure of the name."""
    if name not in METRICS:
        raise ValueError(f"Unknown metric {name!r}. Valid: {sorted(METRICS)}")
    return METRICS[name]

if __name__ == "__main__":
    mcp.run()
\'\'\')
print("wrote metrics_server.py")'''),
("md", "## 2. Talk to it with the raw MCP client\nThis is what every MCP host does under the hood: start the server, list tools, call one."),
("code", '''import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

params = StdioServerParameters(command=sys.executable, args=["metrics_server.py"])
async with stdio_client(params) as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()
        print("tools:", [t.name for t in tools.tools])
        res = await session.call_tool("get_metric", {"name": "market_share"})
        print("market_share =", res.content[0].text)'''),
("md", "## 3. Plug the server into a Pydantic AI agent\nThe agent discovers the tools itself. Offline, `TestModel` calls them to prove the wiring works."),
("code", '''from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset, StdioTransport
from pydantic_ai.models.test import TestModel

# MCPToolset accepts a URL, a script path, or a transport. We pass a stdio transport explicitly.
server = MCPToolset(StdioTransport(sys.executable, ["metrics_server.py"]))
agent = Agent(TestModel(call_tools=["list_metrics"]), toolsets=[server])

async with agent:
    r = await agent.run("Which metrics exist?")
calls = [p.tool_name for m in r.all_messages() for p in getattr(m, "parts", []) if p.part_kind == "tool-call"]
print("agent called:", calls)
print("output:", r.output)'''),
("code", '''if REAL_MODEL:
    real = Agent(REAL_MODEL, toolsets=[server], instructions="Answer using the metrics tools. Cite metric names.")
    async with real:
        print((await real.run("Is our market share above 15%? And what is the price index?")).output)
else:
    print("Set HANDBOOK_MODEL to run this cell.")'''),
("md", """## Design tips for MCP servers (learned the hard way)
- **Few, well-named tools beat many tiny ones.** Models choose better from 8 tools than from 80.
- **Errors should teach.** `Unknown metric 'sales'. Valid: [...]` lets the model self-correct.
- **Return small, structured results.** Don't dump a 5 MB table into context; return the top rows plus a summary.
- **Put domain logic in the server, not the prompt.** It's versioned, testable and shared by every agent.

Next: [04 · Build a coding agent](04_build_a_coding_agent.ipynb)"""),
])

# ---------------------------------------------------------------- 04 coding agent
nb("04_build_a_coding_agent.ipynb", [
("md", """# 04 · Build a (tiny) coding agent from scratch

Coding agents like Claude Code, Codex and Cursor look magical, but the core is a short loop:

```
while not done:
    model looks at the task + what it has seen so far
    model picks a tool: list files / read / write / run tests
    we run the tool and show it the result
```

The magic is in **tools, context and feedback (tests)**. We build that loop in ~60 lines with Pydantic AI, inside a sandbox folder."""),
("code", MODEL_CELL),
("md", "## 1. A sandbox workspace with a bug and a test"),
("code", '''import tempfile, subprocess, sys
from pathlib import Path

WS = Path(tempfile.mkdtemp(prefix="coding-agent-"))
(WS / "mathx.py").write_text("def mean(xs):\\n    return sum(xs) / len(xs) + 1   # bug\\n")
(WS / "test_mathx.py").write_text("from mathx import mean\\n\\ndef test_mean():\\n    assert mean([1, 2, 3]) == 2\\n")
print("workspace folder:", WS.name)'''),
("md", "## 2. Tools: the agent's hands\nNote the guardrail: every path is resolved **inside the workspace**, so the agent can't touch anything else."),
("code", '''from pydantic_ai import Agent, ModelRetry

def safe(path: str) -> Path:
    p = (WS / path).resolve()
    if WS.resolve() not in p.parents and p != WS.resolve():
        raise ModelRetry(f"{path} is outside the workspace")
    return p

coder = Agent(None, instructions=(
    "You are a careful coding agent. Read before you write. "
    "After every change run the tests. Stop when tests pass and summarise the fix."))

@coder.tool_plain
def list_files() -> list[str]:
    """List files in the workspace."""
    return sorted(p.name for p in WS.iterdir())

@coder.tool_plain
def read_file(path: str) -> str:
    """Read a text file from the workspace."""
    return safe(path).read_text()

@coder.tool_plain
def write_file(path: str, content: str) -> str:
    """Overwrite a file in the workspace with new content."""
    safe(path).write_text(content)
    return f"wrote {len(content)} chars to {path}"

@coder.tool_plain
def run_tests() -> str:
    """Run pytest in the workspace and return the tail of the output."""
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=WS, capture_output=True, text=True)
    return f"exit={r.returncode}\\n" + r.stdout[-1500:]'''),
("md", "## 3. Run the loop offline with a scripted model\nThis `FunctionModel` plays the LLM, so you can watch the loop deterministically: explore → read → test (fail) → fix → test (pass) → report."),
("code", '''from pydantic_ai.models.function import FunctionModel, AgentInfo
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart

PLAN = [
    ToolCallPart("list_files", {}),
    ToolCallPart("read_file", {"path": "mathx.py"}),
    ToolCallPart("run_tests", {}),
    ToolCallPart("write_file", {"path": "mathx.py", "content": "def mean(xs):\\n    return sum(xs) / len(xs)\\n"}),
    ToolCallPart("run_tests", {}),
]
def scripted(messages, info: AgentInfo) -> ModelResponse:
    step = sum(1 for m in messages if m.kind == "response")
    if step < len(PLAN):
        return ModelResponse(parts=[PLAN[step]])
    return ModelResponse(parts=[TextPart("Fixed off-by-one in mean(): removed the stray +1. Tests pass.")])

r = await coder.run("The test in test_mathx.py fails. Fix it.", model=FunctionModel(scripted))
for m in r.all_messages():
    for p in getattr(m, "parts", []):
        if p.part_kind == "tool-call":
            print("→", p.tool_name, p.args if p.tool_name != "write_file" else "(new content)")
        elif p.part_kind == "tool-return":
            print("   ←", str(p.content).splitlines()[0][:80])
print("\\nAGENT:", r.output)'''),
("md", "## 4. Now let a real model drive"),
("code", '''if REAL_MODEL:
    (WS / "mathx.py").write_text("def median(xs):\\n    xs = sorted(xs)\\n    return xs[len(xs)//2]\\n")
    (WS / "test_mathx.py").write_text("from mathx import median\\n\\ndef test_even():\\n    assert median([1,2,3,4]) == 2.5\\n\\ndef test_odd():\\n    assert median([3,1,2]) == 2\\n")
    r = await coder.run("Tests are failing. Fix mathx.py.", model=REAL_MODEL)
    print(r.output); print(run_tests())
else:
    print("Set HANDBOOK_MODEL to run this cell.")'''),
("md", """## What makes real coding agents good
| Ingredient | Why it matters |
|---|---|
| **Tests as the reward signal** | The agent knows when it's done without asking you |
| **Read before write** | Most bad edits come from editing code the model hasn't looked at |
| **Small, sharp tools** | `read_file`, `edit`, `run`, `search` beat one giant "do anything" tool |
| **Context management** | Show the relevant 1% of the repo, not all of it; summarise long tool output |
| **Sandboxing & permissions** | Path guards, no network by default, human approval for risky commands |
| **A stop condition** | Budget on steps and tokens; stop and ask when stuck |

Next: [05 · Evals and human-in-the-loop](05_evals_and_human_in_the_loop.ipynb)"""),
])

# ---------------------------------------------------------------- 05 evals + HITL
nb("05_evals_and_human_in_the_loop.ipynb", [
("md", """# 05 · Evals and human-in-the-loop: how you know your agent works

The hardest lesson from shipping agents: **demos are easy, trust is hard.** Users trusted our recommendations because every one was evaluated and every action needed one-click human approval. The number we watched most was **acceptance rate** (how often humans approved what the agent proposed), not accuracy.

This notebook builds a small eval harness with four kinds of checks:
1. **Output checks**: is the answer right / well-formed?
2. **Trajectory checks**: did the agent take a sensible path (right tools, no loops)?
3. **LLM-as-judge**: graded quality for things code can't check.
4. **Human approval**: the final gate, and your best production metric.

For much more on *what* to evaluate, see the companion repo **[eval-atlas](https://github.com/yadavithirwani/eval-atlas)**."""),
("code", MODEL_CELL),
("md", "## 1. The agent under test"),
("code", '''from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.function import FunctionModel, AgentInfo
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart

class Answer(BaseModel):
    metric: str
    value: float
    summary: str

METRICS = {"weekly_sales": 1250.0, "market_share": 0.18}
agent = Agent(None, output_type=Answer, instructions="Answer metric questions using get_metric.")

@agent.tool_plain
def get_metric(name: str) -> float:
    """Return the latest value of a metric."""
    return METRICS[name]

def fake_llm(messages, info: AgentInfo) -> ModelResponse:
    """Stands in for a real model so the eval harness runs offline."""
    question = messages[0].parts[-1].content
    name = "market_share" if "share" in question else "weekly_sales"
    if sum(1 for m in messages if m.kind == "response") == 0:
        return ModelResponse(parts=[ToolCallPart("get_metric", {"name": name})])
    out_tool = info.output_tools[0].name
    return ModelResponse(parts=[ToolCallPart(out_tool, {"metric": name, "value": METRICS[name],
                                                       "summary": f"{name} is {METRICS[name]}"})])
MODEL = REAL_MODEL or FunctionModel(fake_llm)'''),
("md", "## 2. An eval set: cases with expectations, not just answers"),
("code", '''from dataclasses import dataclass, field

@dataclass
class Case:
    question: str
    expected_metric: str
    expected_value: float
    must_call: list[str] = field(default_factory=lambda: ["get_metric"])
    max_tool_calls: int = 3

CASES = [
    Case("What are weekly sales?", "weekly_sales", 1250.0),
    Case("What's our market share right now?", "market_share", 0.18),
]'''),
("md", "## 3. Checks: output, trajectory, judge"),
("code", '''def tool_calls(result):
    return [p.tool_name for m in result.all_messages() for p in getattr(m, "parts", [])
            if p.part_kind == "tool-call" and p.tool_name in {"get_metric"}]

def check_output(case, out: Answer):
    return {"right_metric": out.metric == case.expected_metric,
            "right_value": abs(out.value - case.expected_value) < 1e-9}

def check_trajectory(case, result):
    calls = tool_calls(result)
    return {"called_required_tools": all(t in calls for t in case.must_call),
            "no_tool_loops": len(calls) <= case.max_tool_calls}

class Verdict(BaseModel):
    score: int        # 1-5
    reason: str

def judge_fn(messages, info: AgentInfo) -> ModelResponse:
    """Offline judge: rewards summaries that mention the metric name. Swap in a real model for real grading."""
    text = messages[0].parts[-1].content
    good = "summary" in text and ("is" in text.split("summary")[-1])
    out_tool = info.output_tools[0].name
    return ModelResponse(parts=[ToolCallPart(out_tool, {"score": 5 if good else 2, "reason": "states the value plainly" if good else "vague"})])

judge = Agent(REAL_MODEL or FunctionModel(judge_fn), output_type=Verdict,
              instructions="Grade 1-5 how clearly the summary states the metric and value for a business user.")'''),
("md", "## 4. Run the suite"),
("code", '''import pandas as pd

rows = []
for c in CASES:
    r = await agent.run(c.question, model=MODEL)
    v = (await judge.run(f"question: {c.question}\\nsummary: {r.output.summary}")).output
    rows.append({"question": c.question, **check_output(c, r.output), **check_trajectory(c, r),
                 "judge_score": v.score, "tool_calls": len(tool_calls(r))})
report = pd.DataFrame(rows)
report'''),
("code", '''print("pass rate (all binary checks):", report.drop(columns=["question", "judge_score", "tool_calls"]).all(axis=1).mean())
print("mean judge score:", report.judge_score.mean())'''),
("md", """## 5. Human-in-the-loop as an eval signal
In production, put a human gate in front of any action with consequences, and **log every decision**. That log *is* your best eval set: real cases, real judgments."""),
("code", '''import random
random.seed(7)

decisions = []
async def propose_and_review(question: str, reviewer) -> dict:
    out = (await agent.run(question, model=MODEL)).output
    verdict = reviewer(out)                 # in real life: a button in your UI
    decisions.append({"question": question, "proposal": out.summary, "approved": verdict})
    return decisions[-1]

simulated_reviewer = lambda out: random.random() < 0.7   # stand-in for a real analyst
for q in ["What are weekly sales?", "What's our market share right now?"] * 10:
    await propose_and_review(q, simulated_reviewer)

log = pd.DataFrame(decisions)
print(f"acceptance rate: {log.approved.mean():.0%} over {len(log)} proposals")
log.groupby("question").approved.mean()'''),
("md", """## Takeaways
- Evaluate the **path**, not only the answer: right tools, no loops, bounded cost.
- Use **LLM-as-judge** for fuzzy quality, but calibrate it against human labels.
- **Human approval logs are gold**: acceptance rate is the metric your stakeholders actually believe.
- Run the suite in CI with a scripted model, and nightly with the real one.

Where next? Read [eval-atlas](https://github.com/yadavithirwani/eval-atlas) for evaluation ideas by system type."""),
])
print("notebooks written to", OUT)
