import pandas as pd
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer, util
import torch

# Load dataset
df = pd.read_excel("nuclear_safety_case_detailed_dummy_data.xlsx")

# Load embedding model (offline, fast)
model = SentenceTransformer('all-MiniLM-L6-v2')

# Precompute embeddings for all content (this is done once)
print("Computing document embeddings...")
corpus_embeddings = model.encode(df['Content'].tolist(), convert_to_tensor=True)

# --- Reference Search ---
def search_reference(query_ref):
    query_ref = query_ref.strip().upper()
    
    doc_match = df[df["Reference Number"].str.upper() == query_ref]
    referring_docs = df[df["Content"].str.contains(query_ref, case=False, na=False)]
    
    if doc_match.empty:
        print(f"\n❌ No document found with reference {query_ref}")
    else:
        print(f"\n✅ Main document: {query_ref}")
        print("-"*80)
        print(doc_match.iloc[0]["Content"][:1000], "...\n")  # snippet
        print("="*80)
    
    if not referring_docs.empty:
        print(f"\n📎 Documents referencing {query_ref}:")
        for _, row in referring_docs.iterrows():
            if row["Reference Number"] != query_ref:
                print(f" - {row['Reference Number']}")
    else:
        print(f"\nℹ️ No other documents reference {query_ref}.")

# --- Semantic Search ---
def semantic_search(query_text, top_k=5):
    query_embedding = model.encode(query_text, convert_to_tensor=True)
    
    cos_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]
    top_results = torch.topk(cos_scores, k=top_k)
    
    print(f"\n🔍 Top {top_k} matches for your query:")
    for score, idx in zip(top_results.values, top_results.indices):
        idx = int(idx)  # <-- convert tensor to int
        ref = df.iloc[idx]["Reference Number"]
        content_snippet = df.iloc[idx]["Content"][:300].replace("\n", " ")
        print(f"\n- {ref} (score: {score:.2f})")
        print(f"  Snippet: {content_snippet} ...")


# --- Main Console ---
def main():
    print("=== Nuclear Safety Case Hybrid Search Tool ===")
    print("Type a reference number (SC-2025-XXXX) or general search text.")
    print("Type 'exit' to quit.")
    
    while True:
        query = input("\nEnter your query: ").strip()
        if query.lower() == 'exit':
            print("Goodbye!")
            break
        if query.upper().startswith("SC-"):
            search_reference(query)
        else:
            semantic_search(query)

if __name__ == "__main__":
    main()
