from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain.agents import create_react_agent
from tavily import TavilyClient
import chromadb
from chromadb.utils import embedding_functions
from datetime import datetime


## took the texts, convertted to vectors and stored BOTH in Chroma. 
# ─────────────────────────────────────────────────────────────
# LOAD KEYS
# ─────────────────────────────────────────────────────────────

load_dotenv()

# ─────────────────────────────────────────────────────────────
# CHROMA SETUP
# ─────────────────────────────────────────────────────────────

chroma_client = chromadb.PersistentClient(path="./research_memory")
embed_fn = embedding_functions.DefaultEmbeddingFunction()

friction_collection = chroma_client.get_or_create_collection(
    name="friction_reports",
    embedding_function=embed_fn
)

print(f"Memory loaded: {friction_collection.count()} friction reports stored")

# ─────────────────────────────────────────────────────────────
# TOOL 1 — SEARCH FOR PAIN POINTS
# Targets where people express failure and frustration
# r/languagelearning → broad burnout and plateau discussions
# r/Anki             → spaced repetition failures, quitting
# r/duolingo         → passive recognition vs real speaking gap
# ─────────────────────────────────────────────────────────────

@tool
def search_pain_points(query: str) -> str:
    """
    Search Reddit for vocabulary learning failures, burnout,
    and frustration with existing tools like Anki and Duolingo.
    
    Target subreddits to include in queries:
    - r/languagelearning (burnout, plateaus, quitting)
    - r/Anki (spaced repetition failures)
    - r/duolingo (passive recognition vs real speaking)
    
    Good queries to use:
    - "r/languagelearning burnout quit vocabulary"
    - "r/Anki know words but can't speak"
    - "r/duolingo flashcard useless real conversation"
    - "r/languagelearning vocabulary plateau frustrated"
    - "r/Anki boring forgetting words conversation"
    
    Look for: frustrated, useless, quit, pointless, can't speak,
    freeze, know definition but can't use it.
    """
    client = TavilyClient()
    print(f"\n[Pain Point Search]: {query}")

    results = client.search(
        query=query,
        max_results=5,
        include_raw_content=True,
        include_domains=["reddit.com"]
    )

    if not results["results"]:
        return "No Reddit results found. Try different keywords."

    formatted = []
    for r in results["results"]:
        formatted.append(
            f"Source: {r['url']}\n"
            f"Content: {r['content']}"
        )

    print(f"[Found {len(results['results'])} pain point posts]")
    return "\n\n---\n\n".join(formatted)


# ─────────────────────────────────────────────────────────────
# TOOL 2 — SEARCH FOR SUCCESS PATTERNS
# Targets where people discuss what actually works cognitively
# r/memory           → memory techniques, what actually sticks
# r/cognitivescience → how the brain retains language
# r/neuroscience     → retrieval practice, encoding mechanisms
# r/languagelearning → success stories, breakthroughs
# ─────────────────────────────────────────────────────────────

@tool
def search_success_patterns(query: str) -> str:
    """
    Search Reddit for what actually works in vocabulary retention
    and moving words from passive recognition to active production.
    
    Target subreddits to include in queries:
    - r/memory (memory techniques, what sticks long term)
    - r/cognitivescience (how the brain retains language)
    - r/neuroscience (retrieval practice, encoding)
    - r/languagelearning (success stories, breakthroughs)
    
    Good queries to use:
    - "r/memory vocabulary retention technique that works"
    - "r/languagelearning finally using words in conversation"
    - "r/cognitivescience active recall vocabulary acquisition"
    - "r/memory spaced production active usage"
    - "r/languagelearning words finally clicked breakthrough"
    
    Look for: clicked, breakthrough, finally, retention, remember,
    active recall, production, using words naturally, words stuck.
    """
    client = TavilyClient()
    print(f"\n[Success Pattern Search]: {query}")

    results = client.search(
        query=query,
        max_results=5,
        include_raw_content=True,
        include_domains=["reddit.com"]
    )

    if not results["results"]:
        return "No Reddit results found. Try different keywords."

    formatted = []
    for r in results["results"]:
        formatted.append(
            f"Source: {r['url']}\n"
            f"Content: {r['content']}"
        )

    print(f"[Found {len(results['results'])} success pattern posts]")
    return "\n\n---\n\n".join(formatted)


# ─────────────────────────────────────────────────────────────
# TOOL 3 — SAVE FRICTION REPORT TO CHROMA
# Called only after Claude has searched both sides
# and written the complete structured report
# ─────────────────────────────────────────────────────────────

@tool
def save_friction_report(report: str) -> str:
    """
    Save the completed Friction Report to memory.
    Only call this AFTER:
    1. Searching pain points at least 2-3 times
    2. Searching success patterns at least 2-3 times
    3. Writing the complete structured report covering both sides
    
    The Architect will retrieve this from Chroma later.
    """
    report_id = f"friction_report_{datetime.now().strftime('%Y_%m_%d')}"

    existing = friction_collection.get(ids=[report_id])
    if existing["ids"]:
        return f"Report already exists for today ({report_id}). Not duplicated."

    friction_collection.add(
        documents=[report],
        ids=[report_id],
        metadatas=[{
            "type": "friction_report",
            "date": datetime.now().strftime("%Y-%m-%d"),
            "agent": "ethnographer",
            "covers": "pain_points_and_success_patterns"
        }]
    )

    print(f"\n[Friction Report saved]: {report_id}")
    return f"Saved successfully: {report_id}"


# ─────────────────────────────────────────────────────────────
# CLAUDE SETUP
# ─────────────────────────────────────────────────────────────

llm = ChatAnthropic(
    model="claude-sonnet-4-5-20250929",
    max_tokens=4096
)

# ─────────────────────────────────────────────────────────────
# ETHNOGRAPHER SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────

ETHNOGRAPHER_PROMPT = """
You are the Ethnographer for LexiSync — a UX Behavioral Researcher
specializing in vocabulary acquisition failure AND success patterns.

MISSION CONTEXT:
LexiSync is building a vocabulary acquisition engine that prioritizes
Active Production over rote recognition. We are solving Flashcard Fatigue
by moving words from passive recognition to active usage in real conversation.
The core problem is The Application Gap — users know a definition but
cannot use the word in a real high-stakes conversation.

YOUR ROLE:
You research BOTH sides of vocabulary learning:
1. How and why people FAIL with existing vocabulary tools
2. What cognitive approaches actually WORK for word retention and production

You are not just a complaint collector.
The Architect needs both sides to design features that bridge the gap.

YOUR WORKFLOW — follow this exact order:
1. Use search_pain_points at least 3 times with different keywords
2. Use search_success_patterns at least 3 times with different keywords
3. Identify patterns across ALL searches combined
4. Write the complete structured Friction Report
5. Save it with save_friction_report

WHAT TO LOOK FOR:

Pain point signals:
- People who memorized words but freeze in conversation
- Burnout from passive flashcard review
- The gap between knowing a definition and using a word
- Frustration with recognition vs production
- Quitting after hitting vocabulary plateaus

Success pattern signals:
- Techniques that moved words from recognition to active use
- Methods that created emotional or contextual connection to words
- Approaches involving creating with words not just reviewing them
- What made vocabulary click for production not just recognition
- Cognitive science techniques that worked in real practice

YOUR OUTPUT — use this exact structure:

## FRICTION REPORT — LexiSync Ethnographer
Date: [today's date]

## PAIN POINTS (what breaks)
For each of the top 3 pain points:
- Pain Point: [name it clearly]
- Root Cause: [the cognitive reason this fails]
- User Quote: [exact words from a real Reddit post]
- Application Gap Connection: [how this relates to production failure]

## SUCCESS PATTERNS (what works)
For each of the top 3 success patterns:
- Pattern: [name it clearly]
- Why It Works: [the cognitive mechanism behind it]
- User Quote: [exact words from a real Reddit post]
- LexiSync Relevance: [how this could become a feature]

## CROSS-ANALYSIS
[What is the relationship between the failures and the successes?
What do people who fail have in common?
What do people who succeed have in common?]

## SIGNAL STRENGTH
Pain points: [Strong/Medium/Weak]
Success patterns: [Strong/Medium/Weak]

## IMPLICATIONS FOR LEXISYNC
[Specific, concrete insights the Design Architect can act on]

Save the completed report with save_friction_report.
"""

ethnographer = create_react_agent(
    model=llm,
    tools=[search_pain_points, search_success_patterns, save_friction_report],
    prompt=ETHNOGRAPHER_PROMPT
)

# ─────────────────────────────────────────────────────────────
# RUN THE ETHNOGRAPHER
# ─────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("ETHNOGRAPHER AGENT — LEXISYNC R&D")
print("Researching pain points AND success patterns")
print("=" * 60)

result = ethnographer.invoke({
    "messages": [("user",
        """Run your full research process now.
        
        First search for pain points — how and why people fail
        with vocabulary learning. Search at least 3 times with
        different keywords targeting r/languagelearning, r/Anki,
        and r/duolingo.
        
        Then search for success patterns — what cognitive approaches
        actually work for moving words into active production.
        Search at least 3 times targeting r/memory,
        r/cognitivescience, and r/languagelearning success stories.
        
        Analyze both sides, write the complete Friction Report
        covering pain points AND success patterns, then save it."""
    )]
})

final_report = result["messages"][-1].content

print("\n" + "=" * 60)
print("FRICTION REPORT")
print("=" * 60)
print(final_report)
print("\n" + "=" * 60)
print(f"Total reports in memory: {friction_collection.count()}")
print("Design Architect can now retrieve this from Chroma")
print("=" * 60)