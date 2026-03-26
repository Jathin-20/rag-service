import logging
from typing import Any
from langchain_core.messages import SystemMessage, HumanMessage

logger = logging.getLogger(__name__)

class VisionFallbackService:
    def __init__(self, llm_client: Any):
        self.llm = llm_client

    async def execute(self, query: str, base64_image: str) -> tuple[str, str]:
        sys_prompt = (
            "You are a vision-based document assistant. The user is asking a question about a document page. "
            "Read the provided image carefully.\n"
            "- If the image CONTAINS the answer (even in charts or infographics), provide a concise answer and end with [CONFIDENCE: HIGH].\n"
            "- If the image ONLY contains a Table of Contents entry, an Index entry, or a direct reference pointing to another page for this specific topic "
            "(e.g., 'Legal Notices .... 6'), you must reply exactly 'REDIRECTION: PAGE X' (where X is the target page number) "
            "and end with [CONFIDENCE: REDIR].\n"
            "- Otherwise, if the image does not contain the answer or a clear redirection, reply exactly 'The provided document does not contain enough information.' "
            "and end with [CONFIDENCE: LOW]."
        )
        try:
            messages = [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=[
                    {"type": "text", "text": f"Question: {query}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                ])
            ]
            response = await self.llm._model.ainvoke(messages)
            raw_text = response.content
            
            if "[CONFIDENCE: HIGH]" in raw_text:
                return raw_text.replace("[CONFIDENCE: HIGH]", "").strip(), "HIGH"
            if "[CONFIDENCE: REDIR]" in raw_text:
                return raw_text.replace("[CONFIDENCE: REDIR]", "").strip(), "REDIR"
            
            return raw_text.replace("[CONFIDENCE: LOW]", "").strip(), "LOW"
        except Exception as e:
            logger.error(f"Vision fallback failed: {e}")
            return "Failed to process image.", "LOW"
