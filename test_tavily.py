from dotenv import load_dotenv
from tavily import TavilyClient

# Load your API keys from .env file
load_dotenv()

# Create the Tavily client
# It automatically reads TAVILY_API_KEY from your environment
client = TavilyClient()

print("Searching Tavily...")
print("=" * 50)

# Run a search relevant to your research agent
results = client.search(
    query="spaced repetition vocabulary learning research",
    max_results=3,
    include_raw_content=True  # this gets the full page content, not just snippets
)
## 

# Print each result so you can see what your agent will actually read
for i, result in enumerate(results["results"]):
    print(f"\nResult {i + 1}:")
    print(f"Title:   {result['title']}")
    print(f"URL:     {result['url']}")
    print(f"Snippet: {result['content'][:300]}...")
    print("-" * 50)

print("\nTavily is working correctly!")
print(f"Total results returned: {len(results['results'])}")