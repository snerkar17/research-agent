
##simple agent in that when you ask a question, claude will think about what it has to search for,
## Tavilly will then go thru real-time website content
## Claude reads the content and decides if it's enough (yes or no)
## if no --> then it will continue to search again 

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from tavily import TavilyClient

load_dotenv()

## python function that calls Tavily 
@tool
def search_web(query: str) -> str:
    client = TavilyClient()

    ## tavily will return a dictionary 
    results = client.search(query, max_results=3, include_raw_content=True)

    formatted = []
    for r in results["results"]:
        formatted.append(f"Source: {r['url']}\n{r['content']}")

    return "\n\n---\n\n".join(formatted)

