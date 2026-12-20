import wikipedia

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

# Set a descriptive User-Agent
wikipedia.set_user_agent(
    "LangChainLearningProject/1.0 (student@example.com)"
)

api_wrapper = WikipediaAPIWrapper(
    top_k_results=2,
    doc_content_chars_max=2000
)

wiki_tool = WikipediaQueryRun(
    api_wrapper=api_wrapper
)

try:
    result = wiki_tool.invoke("2026 america election result")
    print(result)

except Exception as e:
    print("Wikipedia search failed:", repr(e))