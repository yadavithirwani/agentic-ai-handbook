# 📓 Field notes: 12 lessons from putting LLM agents in front of real users

These come from building an agent platform for demand forecasters: an MCP server exposing 1,500+ business metrics, a reusable agent harness, evaluation, and one-click human approval, used by 30+ forecasters. No client details here, just the lessons.

### Design

**1. Start from the decision, not the model.** We didn't ask "what can an LLM do?" We asked "which decision does a forecaster make every week, and what do they need to see to make it faster?" The agent exists to shorten that loop.

**2. Put domain logic in tools, not prompts.** Prompts drift and are hard to test. An MCP server with typed, documented tools is versioned, unit-tested and shared by every agent you build afterwards.

**3. Fewer, sharper tools.** Agents choose well among ~10 clearly named tools and badly among 80 overlapping ones. Merge tools that answer the same kind of question.

**4. Errors should teach the model.** `Unknown metric 'sales'. Valid names: weekly_sales, market_share` lets the agent fix itself. A stack trace doesn't.

**5. Return less.** Large tool outputs fill the context window and dilute attention. Return the top rows plus a summary, and offer a follow-up tool for detail.

### Trust

**6. The agent proposes, a human approves.** One-click approval made users comfortable letting the agent act. It also gave us a labelled dataset for free.

**7. Show your work.** Every recommendation came with the signals behind it. Users accept what they can check.

**8. Structured outputs everywhere.** A typed recommendation (`action`, `confidence`, `reasons`) can be validated, rendered in a UI, logged and compared. Free text can't.

### Evaluation

**9. Acceptance rate is the north-star metric.** Accuracy on a test set convinced us; **~70% of recommendations accepted** convinced the business.

**10. Evaluate the trajectory, not only the answer.** Right answer via the wrong tools, or after 14 loops, is a bug waiting to happen. Check tool choice, step count and cost.

**11. Calibrate your LLM judge.** LLM-as-judge is great for fuzzy quality, but check it against human labels before you trust its scores.

### Shipping

**12. Build the harness once.** We wrote one agent harness (model, tools, evals, approval, logging) that plugs into any MCP server. Every new use case after that took days, not months.

---

Want the hands-on version? Start with [notebook 01](notebooks/01_langgraph_starter.ipynb).
