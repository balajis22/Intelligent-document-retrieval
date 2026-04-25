from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# ── Documents ─────────────────────────────
documents = [
    """Diabetes is a disease that causes high blood sugar levels.
    It occurs due to lack of insulin. Symptoms include thirst and fatigue.""",

    """Heart disease affects the heart and blood vessels.
    It can cause heart attacks and chest pain. Risk factors include smoking.""",

    """Asthma is a respiratory condition causing breathing difficulty.
    It is triggered by allergens and pollution. It can be managed with inhalers.""",

    """Hypertension is high blood pressure.
    It increases risk of heart disease and stroke. It is called a silent killer."""
]

# ── Simple Extractive Summarizer ──────────
def summarize(text):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    # Return first 2 sentences as summary
    return ' '.join(sentences[:2])


# ── TF-IDF Setup ──────────────────────────
vectorizer = TfidfVectorizer(stop_words='english')
doc_vectors = vectorizer.fit_transform(documents)

# ── Main Loop ─────────────────────────────
print("=== Document Retrieval & Summarization ===")
print("Type 'quit' to exit\n")

while True:
    query = input("Enter your query: ").strip()

    if query.lower() == "quit":
        print("Goodbye!")
        break

    if not query:
        continue

    # Convert query
    query_vector = vectorizer.transform([query])

    # Similarity calculation
    scores = cosine_similarity(query_vector, doc_vectors)[0]

    # Ranking
    ranked = scores.argsort()[::-1]

    best = ranked[0]

    # If no match
    if scores[best] == 0:
        print("No relevant document found.\n")
        continue

    # Output
    print("\n--- Result ---")
    print(f"Query: {query}")
    print(f"Best Match Score: {scores[best]*100:.2f}%")

    print("\nBest Document:")
    print(documents[best].strip())

    print("\nTop 3 Matches:")
    for i, idx in enumerate(ranked[:3], 1):
        print(f"{i}. ({scores[idx]:.3f}) {documents[idx].split('.')[0]}")

    print("\nSummary:")
    print(summarize(documents[best]))

    print("-" * 40 + "\n")