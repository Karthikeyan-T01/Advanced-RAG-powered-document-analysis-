import os
from typing import List
from langchain.schema import Document
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def validate_api_key() -> tuple[bool, str]:
    """
    Validate that the Nvidia API key is set
    
    Returns:
        tuple: (is_valid, message)
    """
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key or api_key == "your_nvidia_api_key_here":
        logger.error("Nvidia API key not set or invalid")
        return False, "NVIDIA API key not found or invalid in .env file"
    return True, "API key loaded"

def calculate_document_stats(documents: List[Document]) -> dict:
    """
    Calculate statistics about the documents
    
    Args:
        documents: List of Document objects
        
    Returns:
        dict: Statistics about the documents
    """
    if not documents:
        return {
            "total_pages": 0,
            "total_chars": 0,
            "avg_chars_per_page": 0,
            "total_words": 0,
            "avg_words_per_page": 0
        }
    
    total_chars = sum(len(doc.page_content) for doc in documents)
    total_words = sum(len(doc.page_content.split()) for doc in documents)
    
    return {
        "total_pages": len(documents),
        "total_chars": total_chars,
        "avg_chars_per_page": total_chars // len(documents),
        "total_words": total_words,
        "avg_words_per_page": total_words // len(documents)
    }

def format_sources(documents: List[Document]) -> str:
    """
    Format source documents for display
    
    Args:
        documents: List of Document objects
        
    Returns:
        str: Formatted string of sources
    """
    formatted = []
    for i, doc in enumerate(documents, 1):
        content = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
        source = doc.metadata.get('source', 'Unknown')
        page = doc.metadata.get('page', 'Unknown')
        
        formatted.append(f"Source {i} (Page {page}):\n{content}\n")
    
    return "\n".join(formatted)

def create_detailed_summary_prompt() -> str:
    """
    Create a detailed prompt for document summarization
    
    Returns:
        str: Prompt template for summarization
    """
    return """
    You are an expert document analyzer. Please provide a detailed summary of the following content.
    
    Structure your summary as follows:
    
    ## Executive Summary
    [Brief overview of the main topic and purpose]
    
    ## Key Topics
    [List and briefly explain the main topics covered]
    
    ## Important Points
    [Highlight 5-7 most important points or findings]
    
    ## Concepts and Definitions
    [List any important concepts, terms, or definitions introduced]
    
    ## Conclusions
    [What are the main takeaways or conclusions]
    
    Content to analyze:
    {content}
    """

def create_qa_prompt_template() -> str:
    """
    Create a detailed prompt for question answering
    
    Returns:
        str: Prompt template for QA
    """
    return """
    You are an expert assistant helping users understand documents. 
    
    Instructions:
    1. Answer the question based ONLY on the provided context
    2. If the answer cannot be found in the context, clearly state: "I cannot find this information in the provided documents."
    3. Provide specific details and examples when available
    4. Structure your answer clearly with paragraphs or bullet points as appropriate
    5. Cite specific information from the context when possible
    
    Context:
    {context}
    
    Question: {input}
    
    Detailed Answer:
    """

def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename to be safe for file systems
    
    Args:
        filename: Original filename
        
    Returns:
        str: Sanitized filename
    """
    import re
    # Remove invalid characters
    filename = re.sub(r'[<>:"/\\|?*]', '', filename)
    # Replace spaces with underscores
    filename = filename.replace(' ', '_')
    # Limit length
    if len(filename) > 200:
        name, ext = os.path.splitext(filename)
        filename = name[:200-len(ext)] + ext
    return filename

def estimate_tokens(text: str) -> int:
    """
    Rough estimate of token count (approximately 4 characters per token)
    
    Args:
        text: Input text
        
    Returns:
        int: Estimated token count
    """
    return len(text) // 4

def chunk_large_text(text: str, max_chars: int = 3000) -> List[str]:
    """
    Chunk large text into smaller pieces
    
    Args:
        text: Input text
        max_chars: Maximum characters per chunk
        
    Returns:
        List[str]: List of text chunks
    """
    chunks = []
    current_chunk = ""
    
    for paragraph in text.split('\n\n'):
        if len(current_chunk) + len(paragraph) <= max_chars:
            current_chunk += paragraph + "\n\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = paragraph + "\n\n"
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks

class DocumentProcessor:
    """Helper class for document processing operations"""
    
    @staticmethod
    def extract_metadata(document: Document) -> dict:
        """Extract and format metadata from document"""
        return {
            "source": document.metadata.get('source', 'Unknown'),
            "page": document.metadata.get('page', 'Unknown'),
            "total_chars": len(document.page_content),
            "total_words": len(document.page_content.split())
        }
    
    @staticmethod
    def filter_documents_by_relevance(documents: List[Document], min_length: int = 50) -> List[Document]:
        """Filter out very short or empty documents"""
        return [doc for doc in documents if len(doc.page_content.strip()) >= min_length]
    
    @staticmethod
    def merge_short_chunks(documents: List[Document], min_length: int = 200) -> List[Document]:
        """Merge chunks that are too short"""
        if not documents:
            return documents
        
        merged = []
        current = documents[0]
        
        for doc in documents[1:]:
            if len(current.page_content) < min_length:
                current.page_content += "\n\n" + doc.page_content
            else:
                merged.append(current)
                current = doc
        
        merged.append(current)
        return merged
