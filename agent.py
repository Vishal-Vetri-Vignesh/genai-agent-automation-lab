import os
import json
import sqlite3
import urllib.request
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"
MAX_STEPS = 5  # Safety guardrail against infinite tool loops


# --- 1. Local SQLite Database Setup ---
def init_db():
    conn = sqlite3.connect("orders.db")
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            customer TEXT,
            item TEXT,
            status TEXT,
            amount_usd REAL
        )
    """)
    cur.executemany(
        "INSERT OR IGNORE INTO orders VALUES (?, ?, ?, ?, ?)",
        [
            ("ORD-101", "Aarav", "AI Starter Kit", "Shipped", 120.0),
            ("ORD-102", "Priya", "GPU Cloud Credit", "Pending", 50.0),
        ],
    )
    conn.commit()
    conn.close()


# --- 2. Tools (Database + External API) ---
def get_order_details(order_id: str) -> dict:
    """Look up an order from the SQLite database by order_id (e.g., ORD-101)."""
    conn = sqlite3.connect("orders.db")
    cur = conn.cursor()
    cur.execute("SELECT * FROM orders WHERE order_id = ?", (order_id.upper(),))
    row = cur.fetchone()
    conn.close()
    if not row:
        return {"error": f"Order {order_id} not found."}
    return {
        "order_id": row[0],
        "customer": row[1],
        "item": row[2],
        "status": row[3],
        "amount_usd": row[4],
    }


def convert_usd_to_inr(amount_usd: float) -> dict:
    """Fetch live USD to INR exchange rate from a public API and convert the amount."""
    url = "https://open.er-api.com/v6/latest/USD"
    with urllib.request.urlopen(url, timeout=10) as resp:
        data = json.loads(resp.read().decode())
    rate = data["rates"]["INR"]
    return {
        "amount_usd": amount_usd,
        "inr_rate": round(rate, 2),
        "amount_inr": round(amount_usd * rate, 2),
    }


TOOLS = [get_order_details, convert_usd_to_inr]
TOOL_MAP = {fn.__name__: fn for fn in TOOLS}


# --- 3. Stateful Agent Loop ---
class OrderSupportAgent:
    def __init__(self):
        self.history = []  # Short-term conversation state/memory
        self.system_instruction = (
            "You are a helpful AI Support Agent. Use tools to check orders in the "
            "database and convert currencies when asked. Never guess database values."
        )

    def run(self, user_query: str) -> str:
        print(f"\n[1. UNDERSTAND TASK] User: {user_query}")
        self.history.append(
            types.Content(role="user", parts=[types.Part.from_text(text=user_query)])
        )

        for step in range(1, MAX_STEPS + 1):
            response = client.models.generate_content(
                model=MODEL,
                contents=self.history,
                config=types.GenerateContentConfig(
                    system_instruction=self.system_instruction,
                    tools=TOOLS,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(
                        disable=True
                    ),
                ),
            )

            model_content = response.candidates[0].content
            self.history.append(model_content)

            if not response.function_calls:
                print(f"[5. RESPOND] Agent: {response.text.strip()}")
                return response.text.strip()

            tool_parts = []
            for fc in response.function_calls:
                print(f"[2. DECIDE ACTION] Step {step}: Calling `{fc.name}` with {fc.args}")
                fn = TOOL_MAP.get(fc.name)
                try:
                    result = fn(**fc.args) if fn else {"error": f"Unknown tool: {fc.name}"}
                except Exception as e:
                    result = {"error": str(e)}

                print(f"[3. USE TOOL -> 4. PROCESS RESULT] Output: {result}")
                tool_parts.append(
                    types.Part.from_function_response(
                        name=fc.name, response={"result": result}
                    )
                )

            self.history.append(types.Content(role="user", parts=tool_parts))

        fallback = "Stopped: reached maximum reasoning steps without a final answer."
        print(f"[SAFETY GUARDRAIL] {fallback}")
        return fallback


if __name__ == "__main__":
    init_db()
    agent = OrderSupportAgent()
    # Multi-step workflow: DB lookup -> Live API currency conversion -> Final answer
    agent.run("Check order ORD-101 and tell me its total price in INR.")
    # Follow-up proving state/memory retention across turns
    agent.run("What was the status of that same order?")
