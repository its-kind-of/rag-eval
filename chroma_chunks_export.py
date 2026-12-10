import json
from src.retriever import load_store   # reuse the retriever's store loader

# open the already-built store (no re-embedding)
store = load_store()

# pull every stored chunk. include=["documents","metadatas"] is required —
# by default Chroma returns ids + metadata but NOT the chunk text.
data = store._collection.get(include=["documents", "metadatas"])

# zip the parallel lists into one record per chunk
dump = [
    {"id": i, "text": d, "meta": m}
    for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])
]

# sort by session then by id so related chunks sit together (easier to scan)
dump.sort(key=lambda c: (str(c["meta"].get("session", "")), c["id"]))

with open("chunks_dump.json", "w") as f:
    json.dump(dump, f, indent=2, ensure_ascii=False)

print(f"Dumped {len(dump)} chunks to chunks_dump.json")

# quick per-session count so you can see the spread
from collections import Counter
counts = Counter(str(c["meta"].get("session", "?")) for c in dump)
for session in sorted(counts):
    print(f"  session {session}: {counts[session]} chunks")