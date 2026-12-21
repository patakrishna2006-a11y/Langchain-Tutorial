import time

import dotenv
from ddgs import DDGS
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_nvidia_ai_endpoints import ChatNVIDIA

dotenv.load_dotenv()

llm = ChatNVIDIA(model="nvidia/nemotron-3-ultra-550b-a55b", temperature=0)

searches = {"n": 0}  # searches used for the current question


@tool
def web_search(query: str) -> str:
    """Search the internet using DuckDuckGo."""
    if searches["n"] >= 3:
        return "Search limit reached. Write the Final Answer now from previous Observations."
    for _ in range(3):  # silent retries on timeout
        try:
            with DDGS(timeout=10) as d:
                results = list(d.text(query, max_results=5))
            searches["n"] += 1
            return "\n\n".join(
                f"{r['title']}\n{r['href']}\n{r['body']}" for r in results
            ) or "No results found."
        except Exception:
            time.sleep(1.5)
    return "Search failed. Do not invent results."


prompt = PromptTemplate.from_template("""
You are a web research assistant. Answer using the tools below.

{tools}

Rules:
- Your memory is outdated. Search results are newer and always correct, even if they contradict what you remember. Never call official sources rumours.
- Snippets are enough evidence. You cannot open pages, so never search just to "verify".
- If sources conflict, trust the one with the most recent date.
- As soon as the Observation has the answer, give the Final Answer with dates, prices and source URLs.
- Never invent facts. Do not repeat a query. One action at a time.

Format:
Question: the question
Thought: your next step
Action: one of [{tool_names}]
Action Input: the search query
Observation: result (provided by the system)
... (repeat if needed)
Thought: I now know the final answer.
Final Answer: the answer with sources

Question: {input}
Thought:{agent_scratchpad}
""")

agent_executor = AgentExecutor(
    agent=create_react_agent(llm, [web_search], prompt),
    tools=[web_search],
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=8,
    early_stopping_method="force",
    return_intermediate_steps=True,
)

while True:
    q = input("\nAsk something (or type exit): ").strip()
    if q.lower() == "exit":
        break
    if not q:
        continue
    searches["n"] = 0
    try:
        res = agent_executor.invoke({"input": q})
        out = res["output"]
        if out.startswith("Agent stopped"):  # fallback: answer from collected results
            evidence = "\n\n".join(str(o) for _, o in res["intermediate_steps"])
            out = llm.invoke(
                f"Question: {q}\n\nSearch results:\n{evidence}\n\n"
                "Answer using ONLY these results (they are newer than your memory). "
                "Prefer the most recent dated source. Include dates, prices and URLs."
            ).content
        print("\nFinal Answer:\n" + out)
    except Exception as e:
        print("Agent failed:", e)