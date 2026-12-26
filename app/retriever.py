from pathlib import Path

import chromadb


class PolicyRetriever:
    def __init__(self, policy_path: str = "data/policies.md", persist_dir: str = "./chroma_db", top_k: int = 4):
        self.top_k = top_k
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(name="company_policies")
    

        # Index policies only once if collection is empty
        if self.collection.count() == 0:
            self._index_policies(policy_path)

    def _index_policies(self, policy_path: str) -> None:
        raw_text = Path(policy_path).read_text(encoding="utf-8")
        # Split by markdown section headers so each policy is a clean chunk
        chunks = [c.strip() for c in raw_text.split("# Policy ") if c.strip()]
        chunks = [f"# Policy {c}" for c in chunks]

        self.collection.add(
            documents=chunks,
            ids=[f"policy_{i+1}" for i in range(len(chunks))],
        )

    def search(self, query: str, top_k: int | None = None) -> list[str]:
        k = top_k if top_k is not None else self.top_k
        results = self.collection.query(query_texts=[query], n_results=k)
        return results["documents"][0] if results["documents"] else []