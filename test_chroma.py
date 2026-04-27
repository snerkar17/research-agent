import chromadb
from chromadb.utils import embedding_functions

print("Testing Chroma vector database...")
print("=" * 50)

# Create a Chroma client that runs entirely in memory
# Nothing is sent anywhere - this is all local on your machine
client = chromadb.Client()

# Create a collection - think of this like a table in a regular database
# This is where your paper embeddings will live
collection = client.create_collection(
    name="research_papers",
    # Chroma uses this function to convert text into vectors automatically
    embedding_function=embedding_functions.DefaultEmbeddingFunction()
)

print("Collection created successfully")
print("-" * 50)

# Add some sample research content
# In your real agent, this will be full paragraphs from actual papers
sample_texts = [
    "Spaced repetition improves long term vocabulary retention by spacing reviews over time",
    "Active recall forces the brain to retrieve information which strengthens memory pathways",
    "Contextual learning embeds vocabulary in meaningful situations improving retention",
    "Sleep plays a critical role in consolidating newly learned vocabulary into long term memory",
    "Emotional connection to words significantly improves recall and retention rates"
]

# Add them to the collection with unique IDs
collection.add(
    documents=sample_texts,
    ids=["doc1", "doc2", "doc3", "doc4", "doc5"]
)

print(f"Added {len(sample_texts)} documents to Chroma")
print("-" * 50)

# Now query the collection with a question
# Chroma converts the question to a vector and finds the closest stored vectors
query = "how does timing affect memory retention"

print(f"\nQuerying with: '{query}'")
print("Chroma will find the most semantically similar documents...")
print("-" * 50)

results = collection.query(
    query_texts=[query],
    n_results=2  # return the 2 closest matches
)

print("\nMost relevant results found:")
for i, doc in enumerate(results["documents"][0]):
    print(f"\nMatch {i + 1}: {doc}")

print("\nChroma is working correctly!")
print("Your vectors are being stored and retrieved by meaning, not keywords")