import pandas as pd
from rapidfuzz import fuzz, process

# Load dataset
df = pd.read_excel("nuclear_safety_case_detailed_dummy_data.xlsx")

def search_reference(query_ref):
    """Find document by reference and all others that reference it."""
    # Normalize query
    query_ref = query_ref.strip().upper()
    
    # Find the document itself
    doc_match = df[df["Reference Number"].str.upper() == query_ref]
    
    # Find all documents that mention this reference in their content
    referring_docs = df[df["Content"].str.contains(query_ref, case=False, na=False)]
    
    if doc_match.empty:
        print(f"\n❌ No document found with reference {query_ref}")
    else:
        print(f"\n✅ Found main document: {query_ref}")
        print("-" * 80)
        print(doc_match.iloc[0]["Content"][:1000])  # Print snippet (first 1000 chars)
        print("\n" + "=" * 80)
    
    if not referring_docs.empty:
        print(f"\n📎 Other documents referencing {query_ref}:")
        for _, row in referring_docs.iterrows():
            print(f" - {row['Reference Number']}")
    else:
        print(f"\nℹ️ No other documents reference {query_ref}.")

def fuzzy_search(query_text, threshold=60):
    """Perform fuzzy text search over the content."""
    query_text = query_text.strip().lower()
    matches = []
    
    for _, row in df.iterrows():
        score = fuzz.partial_ratio(query_text, row["Content"].lower())
        if score >= threshold:
            matches.append((row["Reference Number"], score))
    
    if not matches:
        print("\n❌ No relevant matches found.")
    else:
        print(f"\n🔍 Found {len(matches)} potential matches (threshold ≥ {threshold}):")
        for ref, score in sorted(matches, key=lambda x: x[1], reverse=True)[:10]:
            print(f" - {ref} (match score: {score})")

def main():
    print("=== Nuclear Safety Case Search Tool ===")
    print("Type a reference number (e.g., SC-2025-0042) or general search text.")
    print("Type 'exit' to quit.")
    
    while True:
        query = input("\nEnter your query: ").strip()
        if query.lower() == "exit":
            print("Goodbye!")
            break
        
        if query.upper().startswith("SC-"):
            search_reference(query)
        else:
            fuzzy_search(query)

if __name__ == "__main__":
    main()
