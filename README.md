# Module 5: AI Agents, Tools & Automation

A stateful Python AI Agent built with the Google GenAI SDK (`gemini-3.5-flash-lite`) that connects an LLM to a local SQLite database and a live external exchange-rate API for multi-step workflows.

## Objectives Covered

### 1. AI Agents, State Management & Chatbots vs. Agents
- **Chatbot**: Single-turn or conversational text generator without autonomous tool execution.
- **AI Agent**: Goal-driven loop (`Understand Task → Decide Action → Use Tool → Process Result → Respond`) that plans actions, calls external tools, observes outputs, and updates state until the task is solved.
- **State Management**: Tracks message history, intermediate tool calls, and tool outputs across steps and turns.

### 2. Function/Tool Calling & External Integrations
- **`get_order_details(order_id)`**: Queries a local SQLite database (`orders.db`).
- **`convert_usd_to_inr(amount_usd)`**: Calls a live REST API (`open.er-api.com`) to convert USD totals into INR.

### 3. Memory, Frameworks & Safety
- **Memory**: Short-term conversational and tool-execution state stored in `self.history`.
- **Frameworks Explored**: Native SDK function calling (used here for transparency), LangGraph (stateful graph workflows), CrewAI (multi-agent roles), and Google ADK.
- **Safety Guardrails**: `MAX_STEPS = 5` loop cap, read-only DB queries, exception handling around tool execution, and `.env` secret isolation.

### 4. Working Agent Architecture
`User Query → LLM Planner → SQLite Tool → Live Currency API → State Update → Final Response`

## Setup & Run

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=your_api_key_here" > .env
python agent.py
