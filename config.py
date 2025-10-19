
import os
from dataclasses import dataclass
from typing import Optional

# Available NVIDIA models
AVAILABLE_MODELS = [
    "meta/llama-3.1-8b-instruct",
    "meta/llama-3.1-70b-instruct",
    "meta/llama-3.1-405b-instruct",
    "mistralai/mistral-7b-instruct-v0.3",
    "microsoft/phi-3-mini-128k-instruct",
]

@dataclass
class EmbeddingConfig:
    """Configuration for embeddings"""
    chunk_size: int = 700
    chunk_overlap: int = 50
    
@dataclass
class RetrievalConfig:
    """Configuration for retrieval"""
    top_k: int = 5 
    
@dataclass
class LLMConfig:
    """Configuration for LLM"""
    model_name: str = "meta/llama-3.1-8b-instruct"
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    
@dataclass
class SummaryConfig:
    """Configuration for summarization"""
    max_pages_to_summarize: int = 5
    max_chars: int = 10000
    summary_style: str = "comprehensive" 
    
@dataclass
class AppConfig:
    """Main application configuration"""
    app_title: str = "Advanced Nvidia NIM RAG Bot"
    page_icon: str = "📚"
    layout: str = "wide"
    max_upload_size_mb: int = 200
    allowed_extensions: list = None
    
    def __post_init__(self):
        if self.allowed_extensions is None:
            self.allowed_extensions = ['pdf']

# Create default configurations
embedding_config = EmbeddingConfig()
retrieval_config = RetrievalConfig()
llm_config = LLMConfig()
summary_config = SummaryConfig()
app_config = AppConfig()

# Prompt templates
SUMMARY_PROMPT_BRIEF = """
Provide a brief summary (2-3 paragraphs) of the following content:

{content}

Summary:
"""

SUMMARY_PROMPT_COMPREHENSIVE = """
You are an expert at summarizing documents. Please provide a comprehensive summary of the following content.

Include:
1. Main topics covered
2. Key points and insights
3. Important concepts or findings

Content:
{content}

Summary:
"""

SUMMARY_PROMPT_DETAILED = """
You are an expert document analyzer. Provide a detailed, structured summary of the following content.

Structure your summary as follows:

**Executive Summary**
[Brief overview]

**Main Topics**
[List and explain main topics]

**Key Findings**
[Important points and discoveries]

**Concepts and Definitions**
[Important terms and definitions]

**Conclusions**
[Main takeaways]

Content:
{content}

Detailed Summary:
"""

QA_PROMPT = """
Answer the questions based on the provided context only.
Please provide the most accurate and detailed response based on the question.
If the answer is not in the context, say "I cannot find this information in the provided documents."

<context>
{context}
</context>

Question: {input}

Answer:
"""

# Validation functions
def validate_config():
    """Validate configuration settings"""
    errors = []
    
    if embedding_config.chunk_size <= 0:
        errors.append("chunk_size must be positive")
    
    if embedding_config.chunk_overlap < 0:
        errors.append("chunk_overlap must be non-negative")
    
    if embedding_config.chunk_overlap >= embedding_config.chunk_size:
        errors.append("chunk_overlap must be less than chunk_size")
    
    if retrieval_config.top_k <= 0:
        errors.append("top_k must be positive")
    
    if not os.getenv("NVIDIA_API_KEY"):
        errors.append("NVIDIA_API_KEY not found in environment variables")
    
    return errors

def get_summary_prompt(style: str = "comprehensive") -> str:
    """Get summary prompt based on style"""
    prompts = {
        "brief": SUMMARY_PROMPT_BRIEF,
        "comprehensive": SUMMARY_PROMPT_COMPREHENSIVE,
        "detailed": SUMMARY_PROMPT_DETAILED
    }
    return prompts.get(style, SUMMARY_PROMPT_COMPREHENSIVE)
