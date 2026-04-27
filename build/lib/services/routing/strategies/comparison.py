import asyncio
import logging
from typing import Any
from langchain_core.messages import SystemMessage, HumanMessage
from services.chunking.base import ScoredChunk

logger = logging.getLogger(__name__)

class ComparisonStrategy:
    """Extract entities, run parallel search + rerank, and merge contexts side-by-side."""

    def __init__(self, reranker: Any) -> None:
        self._reranker = reranker

    async def execute(
        self, 
        query: str, 
        embedder: Any,
        searcher: Any, 
        qdrant: Any, 
        collection_name: str, 
        filters: dict, 
        llm: Any,
        top_k: int = 6,
        intent: str | None = None
    ) -> list[dict]:
        
        filters = filters.copy() if filters else {}
        # B6: Do NOT exclude TOC from comparison; it's often the best source for high-level plan differences
        
        # 1. Extract Entities
        entities = await self._extract_entities(query, llm)
        if len(entities) < 2:
            # Fallback to standard lookup if extraction fails
            logger.warning(f"Comparison extraction failed for '{query}'. Falling back to standard search.")
            entities = [query, query] 
            
        entity_a, entity_b = entities[0], entities[1]
        self.extracted_entities = [entity_a, entity_b]
        logger.info(f"Comparison extracted entities: [{entity_a}] vs [{entity_b}]")

        # 2. Parallel Vector Search for both entities
        # We increase top_k to ensure we get good coverage for both
        async def _search_entity(entity_text: str) -> list[dict]:
            dense, sparse = await embedder.embed_query(entity_text)
            candidates = await searcher.search(
                query_dense=dense,
                query_sparse=sparse,
                collection=collection_name,
                top_k=20,  # Increased for better signal diversity
                filters=filters,
            )
            # convert list[ScoredChunk] to list[dict] for reranker
            docs = []
            for c in candidates:
                d = c.metadata.copy()
                d["text"] = c.text
                d["chunk_index"] = c.index
                docs.append(d)
            return docs

        docs_a, docs_b = await asyncio.gather(
            _search_entity(entity_a),
            _search_entity(entity_b)
        )

        # 3. Parallel Reranking with Disambiguation
        # B6: Penalize 'Tier' chunks from Pharmacy sections if query is about Costs/Premiums
        async def _rerank_with_logic(entity: str, docs: list[dict]):
            if not docs:
                return []
            
            # Initial rerank
            reranked = await self._reranker.rerank(entity, docs, top_k=5)
            
            # Application-level disambiguation
            e_lower = entity.lower()
            is_cost_query = ("cost" in e_lower or "premium" in e_lower or "medcost" in e_lower)
            has_tier_term = ("tier" in e_lower)

            if is_cost_query and has_tier_term:
                for doc in reranked:
                    heading = (doc.get("section_heading") or "").lower()
                    text = doc.get("text", "").lower()
                    
                    # Strong penalty for pharmacy/drug sections
                    if any(x in heading for x in ["pharmacy", "prescription", "drug"]):
                        doc["cross_encoder_score"] -= 0.6
                    
                    # Medium penalty for text containing drug terms if it's a cost query
                    if any(x in text for x in ["formulary", "retail", "mail order"]):
                        doc["cross_encoder_score"] -= 0.3
                        
                    # Boost for Enrollment/Premium/Tier sections
                    if any(x in heading for x in ["enrollment", "premium", "cost", "contribution"]):
                        doc["cross_encoder_score"] += 0.2
                
                # Re-sort after logic
                reranked.sort(key=lambda x: x.get("cross_encoder_score", 0.0), reverse=True)

            return reranked[:3]

        reranked_a, reranked_b = await asyncio.gather(
            _rerank_with_logic(entity_a, docs_a),
            _rerank_with_logic(entity_b, docs_b)
        )

        # 4. Merge and Tag Contexts
        merged_blocks = []
        for doc in (reranked_a or []):
            merged_blocks.append(
                {
                    "text": f"[CONTEXT FOR {entity_a.upper()}]:\n{doc.get('text', '')}",
                    "chunk_index": doc.get("chunk_index", 0),
                    "metadata": doc,
                    "score": doc.get("cross_encoder_score", 1.0)
                }
            )
            
        for doc in (reranked_b or []):
            merged_blocks.append(
                {
                    "text": f"[CONTEXT FOR {entity_b.upper()}]:\n{doc.get('text', '')}",
                    "chunk_index": doc.get("chunk_index", 0),
                    "metadata": doc,
                    "score": doc.get("cross_encoder_score", 1.0)
                }
            )

        return merged_blocks

    async def _extract_entities(self, query: str, llm: Any) -> list[str]:
        """Uses a fast LLM call to formulate two independent, contextualized search queries."""
        sys_prompt = (
            "You are a query transformer for a parallel RAG search. The user wants to compare two entities. "
            "You must generate TWO distinct, fully-contextualized search queries. "
            "Do NOT just output the entity names. You MUST attach the core subject/context of the user's question to BOTH entities. "
            "Return them strictly separated by a pipe character (|) with no other text.\n\n"
            "Example 1:\n"
            "Query: 'Compare the deductibles for Employee Only vs Employee + Family under MedCost.'\n"
            "Output: MedCost deductible for Employee Only | MedCost deductible for Employee + Family\n\n"
            "Example 2:\n"
            "Query: 'What is the difference between Delta Dental and the MedCost plan?'\n"
            "Output: Delta Dental plan overview and benefits | MedCost plan overview and benefits"
        )
        try:
            messages = [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=f"Query: {query}")
            ]
            response = await llm._model.ainvoke(messages)
            content = response.content.strip()
            parts = [p.strip() for p in content.split("|")]
            if len(parts) >= 2:
                return parts[:2]
            return [query]
        except Exception as e:
            logger.error(f"Entity extraction failed: {e}")
            return [query]
