import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv
from services.extraction.adi import ADIExtractor

load_dotenv()

async def main():
    endpoint = os.getenv("AZURE_DOC_INTELLIGENCE_ENDPOINT")
    key = os.getenv("AZURE_DOC_INTELLIGENCE_KEY")
    if not endpoint or not key:
        print("Missing ADI credentials")
        return
        
    extractor = ADIExtractor(endpoint=endpoint, key=key)
    file_path = Path(r"C:\Users\kambala.jathin\Downloads\Deployment Writeup.pdf")
    
    if not file_path.exists():
        print(f"File not found: {file_path}")
        return
        
    print(f"Extracting {file_path}...")
    result = await extractor.extract(file_path)
    
    print("\n--- Saving first 3000 chars to output.md ---")
    with open("output.md", "w", encoding="utf-8") as f:
        f.write(result.content[:3000])
    print("--- Done ---")

if __name__ == "__main__":
    asyncio.run(main())
