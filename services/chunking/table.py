from bs4 import BeautifulSoup
from services.chunking.base import BaseChunker, Chunk

class TableChunker:
    """Chunk HTML tables row-by-row, mapping cell values to their column headers, 
    and injecting the preceding prose as semantic context to prevent orphaned rows.
    """

    def chunk(self, content: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        idx = 0
        soup = BeautifulSoup(content, "html.parser")
        tables = soup.find_all("table")

        if not tables:
            return self._chunk_prose(content, idx)

        remaining = content
        for table in tables:
            table_html = str(table)
            before, _, remaining = remaining.partition(table_html)
            table_context = ""

            # Prose before this table
            if before.strip():
                prose_chunks = self._chunk_prose(before, idx)
                chunks.extend(prose_chunks)
                idx += len(prose_chunks)
                
                # Anchor: Grab the preceding paragraph (usually a heading/description)
                if prose_chunks:
                    ctx_text = prose_chunks[-1].text.strip().replace("\n", " ")
                    table_context = ctx_text if len(ctx_text) < 150 else ctx_text[-150:]

            headers = self._extract_headers(table)
            rows = table.find_all("tr")
            previous_values = []
            
            for row in rows:
                cells = row.find_all(["td", "th"])
                if not cells: continue
                    
                values = [c.get_text(strip=True) for c in cells]
                
                # Forward-fill empty cells from the row above (fixes nested categories)
                if previous_values and len(values) == len(previous_values):
                    for i in range(len(values)):
                        if not values[i] and previous_values[i]:
                            values[i] = previous_values[i]
                previous_values = values

                if headers and len(values) == len(headers):
                    line = " | ".join(f"{h}: {v}" for h, v in zip(headers, values))
                else:
                    line = " | ".join(values)
                
                # INJECT CONTEXT: This prevents orphaned rows
                if table_context:
                    line = f"[{table_context}] {line}"
                    
                chunks.append(Chunk(text=line, index=idx))
                idx += 1

        if remaining.strip():
            chunks.extend(self._chunk_prose(remaining, idx))
        return chunks

    def contextualize(self, chunk: Chunk) -> str:
        return chunk.text

    @staticmethod
    def _extract_headers(table) -> list[str]:
        ths = table.find_all("th")
        if ths: return [th.get_text(strip=True) for th in ths]
        first_row = table.find("tr")
        if first_row: return [c.get_text(strip=True) for c in first_row.find_all("td")]
        return []

    @staticmethod
    def _chunk_prose(text: str, start_index: int) -> list[Chunk]:
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        return [Chunk(text=p, index=start_index + i) for i, p in enumerate(paragraphs)]
