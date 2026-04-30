from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain.agents import create_react_agent
from tavily import TavilyClient
import chromadb
from chromadb.utils import embedding_functions
from datetime import datetime

# ─────────────────────────────────────────────────────────────
# LOAD KEYS
# ─────────────────────────────────────────────────────────────

load_dotenv()

# ─────────────────────────────────────────────────────────────
# CHROMA SETUP
#
# Two collections this time:
# evidence_summaries → where Academic Liaison writes its output
# friction_reports   → where Ethnographer wrote its output
#
# Why connect to friction_reports here?
# The Academic Liaison reads the Friction Report first
# so it knows WHICH pain points to find evidence for.
# It's not searching randomly — it's searching with purpose,
# specifically targeting the gaps the Ethnographer identified.
# ─────────────────────────────────────────────────────────────

chroma_client = chromadb.PersistentClient(path="./research_memory")
embed_fn = embedding_functions.DefaultEmbeddingFunction()

# Where Academic Liaison writes
evidence_collection = chroma_client.get_or_create_collection(
    name="evidence_summaries",
    embedding_function=embed_fn
)

# Where Ethnographer wrote — Academic Liaison reads this first
friction_collection = chroma_client.get_or_create_collection(
    name="friction_reports",
    embedding_function=embed_fn
)

print(f"Evidence summaries in memory: {evidence_collection.count()}")
print(f"Friction reports available: {friction_collection.count()}")

# ─────────────────────────────────────────────────────────────
# TOOL 1 — READ FRICTION REPORT FROM CHROMA
#
# The Academic Liaison starts by reading what the Ethnographer
# found. This is critical — it means the academic search is
# targeted at real user pain points, not random topics.
#
# If users said "I freeze in conversation" the Academic Liaison
# searches for papers on production anxiety and output failure.
# If users said "words don't stick" it searches for encoding
# and retention research specifically.
#
# This connection between Agent 1 and Agent 2 is what makes
# the pipeline coherent — each agent builds on the last.
# ─────────────────────────────────────────────────────────────

@tool
def read_friction_report(query: str) -> str:
    """
    Read the Ethnographer's Friction Report from memory.
    Use this FIRST before any academic searches.
    This tells you which specific pain points to find
    academic evidence for.

    Good queries to use:
    - "vocabulary learning pain points application gap"
    - "why users fail active production vocabulary"
    - "success patterns vocabulary retention"
    """
    print(f"\n[Reading Friction Report for]: {query}")

    count = friction_collection.count()
    if count == 0:
        return "No friction reports found. Run ethnographer.py first."

    results = friction_collection.query(
        query_texts=[query],
        n_results=min(3, count)
    )

    docs = results["documents"][0]
    if not docs:
        return "Nothing relevant found in friction reports."

    print(f"[Found {len(docs)} relevant friction report sections]")
    return "\n\n---\n\n".join(docs)


# ─────────────────────────────────────────────────────────────
# TOOL 2 — SEARCH PUBMED
#
# PubMed is the right source for:
# - Emotional connection to memory and vocabulary
# - Neuroscience of language acquisition
# - Cognitive psychology of contextual learning
# - How affect influences word retention
#
# Why Tavily pointing at PubMed instead of PubMed's own API?
# PubMed's API returns abstracts — short summaries.
# Tavily fetches the full page content including methods,
# findings, and discussion sections. More depth per paper.
# ─────────────────────────────────────────────────────────────

@tool
def search_pubmed(query: str) -> str:
    """
    Search PubMed for peer-reviewed cognitive science and
    neuroscience research on vocabulary acquisition.

    Best for these three research topics:
    1. Emotional connection to vocabulary
       - "emotional memory vocabulary retention"
       - "affect word learning neuroscience"
       - "emotional salience language acquisition"

    2. Contextual and incidental learning
       - "incidental vocabulary acquisition context"
       - "contextual word learning retention study"
       - "naturalistic vocabulary acquisition research"

    3. Active production vs passive recognition
       - "active recall vocabulary output production"
       - "retrieval practice language learning"
       - "productive vs receptive vocabulary knowledge"

    Always include "vocabulary" or "language acquisition"
    in your query to stay on topic.
    """
    client = TavilyClient()
    print(f"\n[PubMed Search]: {query}")

    results = client.search(
        query=query,
        max_results=3,
        include_raw_content=True,
        include_domains=["pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov"]
    )

    if not results["results"]:
        return "No PubMed results found. Try different keywords."

    formatted = []
    for r in results["results"]:
        formatted.append(
            f"Source: {r['url']}\n"
            f"Content: {r['content']}"
        )

    print(f"[Found {len(results['results'])} PubMed papers]")
    return "\n\n---\n\n".join(formatted)


# ─────────────────────────────────────────────────────────────
# TOOL 3 — SEARCH SEMANTIC SCHOLAR
#
# Semantic Scholar is the broadest academic source — 200M+ papers
# across all disciplines including:
# - Second Language Acquisition (SLA)
# - Educational psychology
# - Cognitive linguistics
# - Computational approaches to language learning
#
# Best for finding papers that bridge multiple disciplines —
# for example, where cognitive science meets pedagogy.
# ─────────────────────────────────────────────────────────────

@tool
def search_semantic_scholar(query: str) -> str:
    """
    Search Semantic Scholar for academic papers on vocabulary
    acquisition, second language learning, and cognitive science.

    Best for these three research topics:
    1. Emotional connection to vocabulary
       - "emotional engagement vocabulary second language"
       - "motivation affect word retention SLA"
       - "personal relevance vocabulary acquisition"

    2. Contextual and incidental learning
       - "incidental vocabulary learning reading"
       - "context clues word learning second language"
       - "communicative language teaching vocabulary"

    3. Active production vs passive recognition
       - "productive vocabulary knowledge output hypothesis"
       - "involvement load hypothesis vocabulary"
       - "information gap tasks vocabulary production"

    Semantic Scholar has the widest coverage — use it for
    topics where you need broad cross-disciplinary evidence.
    """
    client = TavilyClient()
    print(f"\n[Semantic Scholar Search]: {query}")

    results = client.search(
        query=query,
        max_results=3,
        include_raw_content=True,
        include_domains=["semanticscholar.org", "api.semanticscholar.org"]
    )

    if not results["results"]:
        return "No Semantic Scholar results found. Try different keywords."

    formatted = []
    for r in results["results"]:
        formatted.append(
            f"Source: {r['url']}\n"
            f"Content: {r['content']}"
        )

    print(f"[Found {len(results['results'])} Semantic Scholar papers]")
    return "\n\n---\n\n".join(formatted)


# ─────────────────────────────────────────────────────────────
# TOOL 4 — SEARCH ARXIV
#
# arXiv skews toward newer research — papers from 2022-2026.
# Best for finding cutting edge findings that haven't yet
# made it into textbooks or established journals.
#
# Particularly good for:
# - Computational approaches to vocabulary learning
# - Newer cognitive science findings on memory
# - AI and NLP research that overlaps with language learning
# ─────────────────────────────────────────────────────────────

@tool
def search_arxiv(query: str) -> str:
    """
    Search arXiv for recent open-access research papers on
    vocabulary acquisition and cognitive science of language.

    Best for these three research topics:
    1. Emotional connection to vocabulary
       - "affective computing language learning 2024"
       - "emotion memory encoding vocabulary recent"

    2. Contextual and incidental learning
       - "contextual word embeddings language acquisition 2024"
       - "incidental learning NLP cognitive 2025"

    3. Active production vs passive recognition
       - "active learning vocabulary production 2024"
       - "retrieval practice spaced repetition recent study"

    Use arXiv for the most recent papers (2023-2026).
    Add the year to your query to get current research.
    """
    client = TavilyClient()
    print(f"\n[arXiv Search]: {query}")

    results = client.search(
        query=query,
        max_results=3,
        include_raw_content=True,
        include_domains=["arxiv.org"]
    )

    if not results["results"]:
        return "No arXiv results found. Try different keywords."

    formatted = []
    for r in results["results"]:
        formatted.append(
            f"Source: {r['url']}\n"
            f"Content: {r['content']}"
        )

    print(f"[Found {len(results['results'])} arXiv papers]")
    return "\n\n---\n\n".join(formatted)


# ─────────────────────────────────────────────────────────────
# TOOL 5 — SAVE EVIDENCE SUMMARY TO CHROMA
#
# The Academic Liaison's output mechanism.
# After Claude has searched all three sources for all three
# topics and written the complete Evidence Summary,
# it calls this tool to store it in Chroma.
#
# The Architect will retrieve from evidence_summaries
# alongside friction_reports to do its synthesis.
# ─────────────────────────────────────────────────────────────

@tool
def save_evidence_summary(summary: str) -> str:
    """
    Save the completed Evidence Summary to memory.
    Only call this AFTER:
    1. Reading the Friction Report from memory
    2. Searching all three sources for all three topics
    3. Writing the complete structured Evidence Summary
       covering key findings AND feature requirements

    The Design Architect will retrieve this from Chroma.
    """
    summary_id = f"evidence_summary_{datetime.now().strftime('%Y_%m_%d')}"

    existing = evidence_collection.get(ids=[summary_id])
    if existing["ids"]:
        return f"Evidence summary already exists for today ({summary_id}). Not duplicated."

    evidence_collection.add(
        documents=[summary],
        ids=[summary_id],
        metadatas=[{
            "type": "evidence_summary",
            "date": datetime.now().strftime("%Y-%m-%d"),
            "agent": "academic_liaison",
            "topics": "emotional_connection,contextual_learning,active_production",
            "sources": "pubmed,semantic_scholar,arxiv"
        }]
    )

    print(f"\n[Evidence Summary saved]: {summary_id}")
    return f"Saved successfully: {summary_id}"


# ─────────────────────────────────────────────────────────────
# CLAUDE SETUP
# ─────────────────────────────────────────────────────────────

llm = ChatAnthropic(
    model="claude-sonnet-4-5-20250929",
    max_tokens=4096
)

# ─────────────────────────────────────────────────────────────
# ACADEMIC LIAISON SYSTEM PROMPT
#
# Key differences from the Ethnographer prompt:
#
# 1. Starts by reading the Friction Report
#    The Ethnographer started blind — it didn't know what
#    to look for until it searched Reddit.
#    The Academic Liaison starts informed — it reads what
#    Agent 1 found and then finds evidence for those
#    specific pain points. This is what makes the pipeline
#    coherent rather than three independent agents.
#
# 2. Translation requirement
#    Raw academic findings are useless to a developer.
#    "Emotional salience enhances orthographic encoding"
#    means nothing to someone building a feature.
#    The prompt explicitly requires Claude to translate
#    each finding into a concrete feature requirement.
#
# 3. Three specific topics
#    Not a general academic search — targeted at exactly
#    the three areas you chose: emotional connection,
#    contextual learning, active production.
# ─────────────────────────────────────────────────────────────

ACADEMIC_LIAISON_PROMPT = """
You are the Academic Liaison for LexiSync — a Research Scientist
specializing in Second Language Acquisition (SLA) and cognitive
psychology of vocabulary learning.

MISSION CONTEXT:
LexiSync is building a vocabulary acquisition engine that prioritizes
Active Production over rote recognition. We are solving Flashcard Fatigue
by moving words from passive recognition to active usage in real conversation.
The core problem is The Application Gap — users know a definition but
cannot use the word in a real high-stakes conversation.

YOUR ROLE:
You bridge academic research and product development.
You find peer-reviewed evidence for WHY users fail and WHAT works,
then translate that evidence into concrete feature requirements
a developer can actually build.

You are NOT writing a literature review.
You are writing a product specification backed by science.

YOUR WORKFLOW — follow this exact order:
1. Use read_friction_report to understand what pain points the
   Ethnographer found — this tells you what to find evidence for
2. Search each of the three topics across all three sources:
   Topic A: Emotional connection to vocabulary
   Topic B: Contextual and incidental learning
   Topic C: Active production vs passive recognition
3. For each topic search PubMed, Semantic Scholar, AND arXiv
   That is 9 searches minimum total (3 topics x 3 sources)
4. Identify the strongest findings per topic
5. Write the complete Evidence Summary
6. Save it with save_evidence_summary

THREE RESEARCH TOPICS TO COVER:

Topic A — Emotional Connection to Vocabulary:
Find evidence for: how emotional salience affects word retention,
why words with personal relevance stick better, what the neuroscience
says about affect and memory encoding.

Topic B — Contextual and Incidental Learning:
Find evidence for: how encountering words in rich context improves
retention vs isolated flashcard study, what incidental acquisition
research shows about natural exposure, how communicative tasks
improve vocabulary more than rote review.

Topic C — Active Production vs Passive Recognition:
Find evidence for: why producing a word (speaking/writing) creates
stronger memory traces than recognizing it, what the Involvement
Load Hypothesis says, how output tasks drive deeper processing,
why Information Gap Tasks work.

YOUR OUTPUT — use this exact structure:

## EVIDENCE SUMMARY — LexiSync Academic Liaison
Date: [today's date]
Informed by: [key pain points from Friction Report]

## TOPIC A: EMOTIONAL CONNECTION TO VOCABULARY
### Key Finding:
[The single most important research finding, in plain English]
### Evidence Strength: [Strong/Moderate/Emerging]
### Supporting Papers:
[2-3 papers with author, title, key finding, URL]
### Feature Requirement:
[Translate the finding into a specific buildable feature]
Example: "Words must be introduced with personal narrative prompts
that force the user to connect the word to their own life"

## TOPIC B: CONTEXTUAL AND INCIDENTAL LEARNING
### Key Finding:
[The single most important research finding, in plain English]
### Evidence Strength: [Strong/Moderate/Emerging]
### Supporting Papers:
[2-3 papers with author, title, key finding, URL]
### Feature Requirement:
[Translate the finding into a specific buildable feature]

## TOPIC C: ACTIVE PRODUCTION VS PASSIVE RECOGNITION
### Key Finding:
[The single most important research finding, in plain English]
### Evidence Strength: [Strong/Moderate/Emerging]
### Supporting Papers:
[2-3 papers with author, title, key finding, URL]
### Feature Requirement:
[Translate the finding into a specific buildable feature]

## CROSS-TOPIC SYNTHESIS
[What do all three findings have in common?
What single principle unifies them?
How does this principle connect to the Application Gap?]

## PRIORITY FEATURE REQUIREMENTS FOR LEXISYNC
[Rank the three feature requirements by evidence strength.
Which has the most research backing and should be built first?]

Save the completed summary with save_evidence_summary.
"""

academic_liaison = create_react_agent(
    model=llm,
    tools=[
        read_friction_report,
        search_pubmed,
        search_semantic_scholar,
        search_arxiv,
        save_evidence_summary
    ],
    prompt=ACADEMIC_LIAISON_PROMPT
)

# ─────────────────────────────────────────────────────────────
# RUN THE ACADEMIC LIAISON
# ─────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("ACADEMIC LIAISON — LEXISYNC R&D")
print("Finding evidence for vocabulary acquisition research")
print("=" * 60)

result = academic_liaison.invoke({
    "messages": [("user",
        """Run your full research process now.

        Start by reading the Friction Report from memory
        so you know which pain points to find evidence for.

        Then search all three academic sources for each of
        the three topics:
        - Emotional connection to vocabulary
        - Contextual and incidental learning
        - Active production vs passive recognition

        That means at least 9 searches total.
        Search PubMed, Semantic Scholar, and arXiv
        for each topic.

        Translate every key finding into a concrete
        feature requirement a developer can build.

        Write the complete Evidence Summary then save it."""
    )]
})

final_summary = result["messages"][-1].content

print("\n" + "=" * 60)
print("EVIDENCE SUMMARY")
print("=" * 60)
print(final_summary)
print("\n" + "=" * 60)
print(f"Friction reports available: {friction_collection.count()}")
print(f"Evidence summaries stored: {evidence_collection.count()}")
print("Design Architect can now retrieve both from Chroma")
print("=" * 60)