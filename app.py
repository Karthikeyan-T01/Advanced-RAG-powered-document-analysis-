import streamlit as st
import os
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain.schema import Document
import time
import tempfile
from dotenv import load_dotenv
from config import AVAILABLE_MODELS, summary_config
from utils import validate_api_key, calculate_document_stats
import plotly.graph_objects as go
import plotly.express as px

load_dotenv()

# Custom CSS for Black & Yellow Theme
def load_custom_css():
    st.markdown("""
        <style>
        /* Main container styling */
        .main {
            background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
        }
        
        /* App background */
        .stApp {
            background: linear-gradient(135deg, #0a0a0a 0%, #1a1a1a 100%);
        }
        
        /* Custom card container */
        .custom-card {
            background: linear-gradient(145deg, #1a1a1a 0%, #2d2d2d 100%);
            padding: 25px;
            border-radius: 15px;
            box-shadow: 0 8px 32px rgba(255, 193, 7, 0.15), 0 0 20px rgba(255, 193, 7, 0.1);
            margin: 15px 0;
            border-left: 5px solid #FFC107;
            border: 2px solid rgba(255, 193, 7, 0.2);
            color: #ffffff;
        }
        
        .custom-card h3 {
            color: #FFC107;
        }
        
        /* Header styling */
        .main-header {
            background: linear-gradient(135deg, #000000 0%, #1a1a1a 100%);
            padding: 40px;
            border-radius: 20px;
            color: #FFC107;
            text-align: center;
            margin-bottom: 30px;
            box-shadow: 0 10px 40px rgba(255, 193, 7, 0.3), 0 0 30px rgba(255, 193, 7, 0.2);
            border: 3px solid #FFC107;
        }
        
        .main-header h1 {
            color: #FFC107 !important;
            font-size: 3.2em;
            margin: 0;
            font-weight: 800;
            text-shadow: 0 0 20px rgba(255, 193, 7, 0.5);
        }
        
        .main-header p {
            color: #FFD54F;
            font-size: 1.3em;
            margin: 15px 0 0 0;
            text-shadow: 0 0 10px rgba(255, 193, 7, 0.3);
        }
        
        /* Metric cards */
        .metric-card {
            background: linear-gradient(135deg, #1a1a1a 0%, #000000 100%);
            padding: 25px;
            border-radius: 15px;
            color: #FFC107;
            text-align: center;
            box-shadow: 0 8px 25px rgba(255, 193, 7, 0.25), 0 0 15px rgba(255, 193, 7, 0.15);
            transition: all 0.3s ease;
            border: 2px solid rgba(255, 193, 7, 0.3);
        }
        
        .metric-card:hover {
            transform: translateY(-8px);
            box-shadow: 0 12px 35px rgba(255, 193, 7, 0.35), 0 0 25px rgba(255, 193, 7, 0.25);
            border-color: #FFC107;
        }
        
        .metric-value {
            font-size: 2.8em;
            font-weight: bold;
            margin: 10px 0;
            color: #FFC107;
            text-shadow: 0 0 15px rgba(255, 193, 7, 0.5);
        }
        
        .metric-label {
            font-size: 1.1em;
            color: #FFD54F;
        }
        
        /* Button styling */
        .stButton>button {
            background: linear-gradient(135deg, #FFC107 0%, #FFD54F 100%);
            color: #000000 !important;
            border: none;
            border-radius: 12px;
            padding: 14px 28px;
            font-weight: 700;
            transition: all 0.3s ease;
            box-shadow: 0 6px 20px rgba(255, 193, 7, 0.4), 0 0 15px rgba(255, 193, 7, 0.2);
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        .stButton>button * {
            color: #000000 !important;
        }
        
        .stButton>button:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 30px rgba(255, 193, 7, 0.6), 0 0 25px rgba(255, 193, 7, 0.4);
            background: linear-gradient(135deg, #FFD54F 0%, #FFC107 100%);
        }
        
        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #000000 0%, #1a1a1a 100%);
            border-right: 3px solid rgba(255, 193, 7, 0.3);
        }
        
        [data-testid="stSidebar"] * {
            color: #FFD54F !important;
        }
        
        [data-testid="stSidebar"] h3 {
            color: #FFC107 !important;
            text-shadow: 0 0 10px rgba(255, 193, 7, 0.3);
        }
        
        /* Tab styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 10px;
            background-color: transparent;
        }
        
        .stTabs [data-baseweb="tab"] {
            background: linear-gradient(145deg, #1a1a1a 0%, #2d2d2d 100%);
            border-radius: 12px 12px 0 0;
            padding: 14px 28px;
            font-weight: 700;
            border: 2px solid rgba(255, 193, 7, 0.2);
            color: #FFD54F !important;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        }
        
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #FFC107 0%, #FFD54F 100%);
            color: #000000 !important;
            border-color: #FFC107;
            box-shadow: 0 6px 20px rgba(255, 193, 7, 0.4), 0 0 15px rgba(255, 193, 7, 0.3);
        }
        
        /* Info box styling */
        .stAlert {
            border-radius: 12px;
            border-left: 5px solid #FFC107;
            background: linear-gradient(145deg, #1a1a1a 0%, #2d2d2d 100%);
            box-shadow: 0 4px 15px rgba(255, 193, 7, 0.2);
        }
        
        /* Expander styling */
        .streamlit-expanderHeader {
            background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
            border-radius: 12px;
            font-weight: 700;
            border: 2px solid rgba(255, 193, 7, 0.2);
            color: #FFC107 !important;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        }
        
        /* File uploader styling */
        [data-testid="stFileUploader"] {
            background: linear-gradient(145deg, #1a1a1a 0%, #2d2d2d 100%);
            border-radius: 15px;
            padding: 25px;
            border: 3px dashed #FFC107;
            box-shadow: 0 8px 25px rgba(255, 193, 7, 0.2);
        }
        
        /* Success message */
        .success-message {
            background: linear-gradient(135deg, #FFC107 0%, #FFD54F 100%);
            color: #000000 !important;
            padding: 18px;
            border-radius: 12px;
            text-align: center;
            font-weight: 700;
            margin: 15px 0;
            box-shadow: 0 6px 20px rgba(255, 193, 7, 0.4), 0 0 15px rgba(255, 193, 7, 0.2);
        }
        
        .success-message * {
            color: #000000 !important;
        }
        
        /* Question input box */
        .stTextInput>div>div>input {
            border-radius: 12px;
            border: 2px solid #FFC107;
            padding: 15px;
            font-size: 1.1em;
            background: linear-gradient(145deg, #1a1a1a 0%, #2d2d2d 100%);
            color: #FFD54F;
            box-shadow: 0 4px 15px rgba(255, 193, 7, 0.2);
        }
        
        .stTextInput>div>div>input:focus {
            border-color: #FFD54F;
            box-shadow: 0 6px 20px rgba(255, 193, 7, 0.4), 0 0 15px rgba(255, 193, 7, 0.3);
        }
        
        /* Answer box */
        .answer-box {
            background: linear-gradient(145deg, #1a1a1a 0%, #2d2d2d 100%);
            padding: 30px;
            border-radius: 15px;
            border-left: 5px solid #FFC107;
            box-shadow: 0 8px 30px rgba(255, 193, 7, 0.25), 0 0 20px rgba(255, 193, 7, 0.15);
            margin: 25px 0;
            border: 2px solid rgba(255, 193, 7, 0.3);
        }
        
        .answer-box h4 {
            color: #FFC107;
            text-shadow: 0 0 10px rgba(255, 193, 7, 0.3);
        }
        
        .answer-box p {
            color: #FFD54F;
            line-height: 1.8em;
        }
        
        /* Footer styling */
        .footer {
            text-align: center;
            padding: 25px;
            background: linear-gradient(135deg, #000000 0%, #1a1a1a 100%);
            color: #FFC107;
            border-radius: 15px;
            margin-top: 50px;
            box-shadow: 0 8px 30px rgba(255, 193, 7, 0.25), 0 0 20px rgba(255, 193, 7, 0.15);
            border: 2px solid rgba(255, 193, 7, 0.3);
        }
        
        .footer h4 {
            color: #FFC107;
            text-shadow: 0 0 15px rgba(255, 193, 7, 0.4);
        }
        
        /* Scrollbar styling */
        ::-webkit-scrollbar {
            width: 12px;
        }
        
        ::-webkit-scrollbar-track {
            background: #1a1a1a;
            border-radius: 10px;
        }
        
        ::-webkit-scrollbar-thumb {
            background: linear-gradient(135deg, #FFC107 0%, #FFD54F 100%);
            border-radius: 10px;
            box-shadow: 0 0 10px rgba(255, 193, 7, 0.5);
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: linear-gradient(135deg, #FFD54F 0%, #FFC107 100%);
        }
        
        /* Select box styling */
        .stSelectbox>div>div {
            background: linear-gradient(145deg, #1a1a1a 0%, #2d2d2d 100%);
            border: 2px solid rgba(255, 193, 7, 0.3);
            border-radius: 12px;
            color: #FFD54F;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        }
        
        /* Metrics */
        [data-testid="stMetricValue"] {
            color: #FFC107 !important;
            text-shadow: 0 0 10px rgba(255, 193, 7, 0.3);
        }
        
        /* General text color */
        .element-container, p, span, div {
            color: #FFD54F;
        }
        
        h1, h2, h3, h4, h5, h6 {
            color: #FFC107 !important;
            text-shadow: 0 0 10px rgba(255, 193, 7, 0.2);
        }
        </style>
    """, unsafe_allow_html=True)

def process_uploaded_files(uploaded_files):
    """Process uploaded PDF files and return documents"""
    all_docs = []
    
    try:
        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            try:
                loader = PyPDFLoader(tmp_path)
                docs = loader.load()
                all_docs.extend(docs)
            finally:
                os.unlink(tmp_path)
        
        return all_docs, None
    except Exception as e:
        return None, f"Error processing files: {str(e)}"

def create_vector_store(documents):
    """Create vector embeddings from documents"""
    try:
        embeddings = NVIDIAEmbeddings()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=50
        )
        final_documents = text_splitter.split_documents(documents)
        vectors = FAISS.from_documents(final_documents, embeddings)
        return vectors, None
    except Exception as e:
        return None, f"Error creating embeddings: {str(e)}"

def summarize_documents(documents, llm):
    """Generate a summary of uploaded documents"""
    try:
        num_pages = min(len(documents), summary_config.max_pages_to_summarize)
        combined_text = "\n\n".join([doc.page_content for doc in documents[:num_pages]])
        
        if len(combined_text) > summary_config.max_chars:
            combined_text = combined_text[:summary_config.max_chars] + "\n\n[Content truncated for length...]"
        
        summary_prompt = ChatPromptTemplate.from_template(
            """
            You are an expert at summarizing documents. Please provide a comprehensive summary of the following content.
            Include:
            1. Main topics covered
            2. Key points and insights
            3. Important concepts or findings
            
            Content:
            {content}
            
            Summary:
            """
        )
        
        chain = summary_prompt | llm
        response = chain.invoke({"content": combined_text})
        return response.content, None
    except Exception as e:
        return None, f"Error generating summary: {str(e)}"

def create_stats_visualization(stats):
    """Create interactive visualizations for document stats"""
    
    # Create a gauge chart for average words per page
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = stats['avg_words_per_page'],
        title = {'text': "Avg Words per Page", 'font': {'color': "#FF3D07", 'size': 20}},
        number = {'font': {'color': "#FF0707", 'size': 40}},
        gauge = {
            'axis': {'range': [None, 1000], 'tickcolor': "#FF0707"},
            'bar': {'color': "#FF0707"},
            'steps': [
                {'range': [0, 300], 'color': "#1a1a1a"},
                {'range': [300, 600], 'color': "#2d2d2d"},
                {'range': [600, 1000], 'color': "#3d3d3d"}
            ],
            'threshold': {
                'line': {'color': "#FF4F4F", 'width': 4},
                'thickness': 0.75,
                'value': stats['avg_words_per_page']
            }
        }
    ))
    
    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor='#1a1a1a',
        font={'color': "#FF0707", 'family': "Arial"}
    )
    
    return fig

# Streamlit Configuration
st.set_page_config(
    page_title="🤖 AI Document Intelligence Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
load_custom_css()

# Main Header
st.markdown("""
    <div class="main-header">
        <h1>🤖 AI DOCUMENT INTELLIGENCE PLATFORM</h1>
        <p>⚡ Powered by NVIDIA NIM | Advanced RAG Technology</p>
    </div>
""", unsafe_allow_html=True)

# Check API key
is_valid, message = validate_api_key()
if not is_valid:
    st.error(f"🔒 {message}")
    st.markdown("""
        <div class="custom-card">
            <h3>🔑 Setup Required</h3>
            <ol>
                <li>Visit <a href="https://build.nvidia.com/" target="_blank">NVIDIA AI Platform</a></li>
                <li>Generate your API key</li>
                <li>Update your .env file: <code>NVIDIA_API_KEY="your_key_here"</code></li>
                <li>Restart the application</li>
            </ol>
        </div>
    """, unsafe_allow_html=True)
    st.stop()

# Initialize session state
if "vectors" not in st.session_state:
    st.session_state.vectors = None
if "documents" not in st.session_state:
    st.session_state.documents = None
if "summary" not in st.session_state:
    st.session_state.summary = None
if "selected_model" not in st.session_state:
    st.session_state.selected_model = AVAILABLE_MODELS[0]
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    
    # Model selection
    selected_model = st.selectbox(
        "🧠 AI Model",
        AVAILABLE_MODELS,
        index=AVAILABLE_MODELS.index(st.session_state.selected_model),
        help="Select the language model for processing"
    )
    st.session_state.selected_model = selected_model
    
    st.markdown("---")
    
    # File upload section
    st.markdown("### 📁 Document Upload")
    uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type=['pdf'],
        accept_multiple_files=True,
        help="Supported format: PDF | Max 200MB",
        label_visibility="collapsed"
    )
    
    if uploaded_files:
        st.markdown(f"""
            <div class="success-message">
                ✅ {len(uploaded_files)} file(s) ready for processing
            </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🚀 Process", use_container_width=True, key="process_btn"):
                with st.spinner("🔄 Processing..."):
                    docs, error = process_uploaded_files(uploaded_files)
                    if error:
                        st.error(error)
                    else:
                        st.session_state.documents = docs
                        vectors, error = create_vector_store(st.session_state.documents)
                        if error:
                            st.error(error)
                        else:
                            st.session_state.vectors = vectors
                            st.balloons()
                            st.success("✨ Ready!")
        
        with col2:
            if st.button("📝 Summarize", use_container_width=True, key="summary_btn"):
                if st.session_state.documents:
                    with st.spinner("🤔 Analyzing..."):
                        try:
                            llm = ChatNVIDIA(model=st.session_state.selected_model)
                            summary, error = summarize_documents(st.session_state.documents, llm)
                            if error:
                                st.error(error)
                            else:
                                st.session_state.summary = summary
                                st.success("✨ Done!")
                        except Exception as e:
                            st.error(f"Model error: {str(e)}")
                else:
                    st.warning("⚠️ Process documents first")
    
    # Document statistics
    if st.session_state.documents:
        st.markdown("---")
        st.markdown("### 📊 Document Statistics")
        stats = calculate_document_stats(st.session_state.documents)
        
        # Display metrics in a nice format
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{stats['total_pages']}</div>
                <div class="metric-label">Total Pages</div>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
            <div class="metric-card" style="margin-top: 10px;">
                <div class="metric-value">{stats['total_words']:,}</div>
                <div class="metric-label">Total Words</div>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
            <div class="metric-card" style="margin-top: 10px;">
                <div class="metric-value">{stats['avg_words_per_page']}</div>
                <div class="metric-label">Avg Words/Page</div>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        if st.button("🗑️ Clear All", use_container_width=True, type="secondary"):
            st.session_state.vectors = None
            st.session_state.documents = None
            st.session_state.summary = None
            st.session_state.chat_history = []
            st.rerun()
    
    # Footer info
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; padding: 10px; font-size: 0.8em;'>
            <p>🚀 Built with Streamlit</p>
            <p>💡 Powered by NVIDIA NIM</p>
            <p>🔗 LangChain Framework</p>
        </div>
    """, unsafe_allow_html=True)

# Initialize LLM
try:
    llm = ChatNVIDIA(model=st.session_state.selected_model)
except Exception as e:
    st.error(f"❌ Model initialization failed: {str(e)}")
    st.info("💡 Try selecting a different model from the sidebar")
    st.stop()

# Main content tabs - REMOVED Content Preview
tab1, tab2, tab3 = st.tabs([
    "💬 Interactive Q&A",
    "📊 Document Summary",
    "📈 Analytics"
])

# Tab 1: Q&A Interface
with tab1:
    if st.session_state.vectors:
        st.markdown("### 🤔 Ask Anything About Your Documents")
        
        # Question input
        prompt_input = st.text_input(
            "Your Question",
            placeholder="e.g., What are the main findings in the document?",
            label_visibility="collapsed",
            key="question_main"
        )
        
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            ask_button = st.button("🔍 Get Answer", use_container_width=True, type="primary")
        with col2:
            if st.button("💾 Save Chat", use_container_width=True):
                if st.session_state.chat_history:
                    chat_text = "\n\n".join([f"Q: {q}\nA: {a}" for q, a in st.session_state.chat_history])
                    st.download_button(
                        "Download Chat History",
                        chat_text,
                        "chat_history.txt",
                        use_container_width=True
                    )
        with col3:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()
        
        if ask_button and prompt_input:
            with st.spinner("🧠 Thinking..."):
                try:
                    qa_prompt = ChatPromptTemplate.from_template(
                        """
                        Answer the questions based on the provided context only.
                        Please provide the most accurate and detailed response based on the question.
                        If the answer is not in the context, say "I cannot find this information in the provided documents."
                        
                        <context>
                        {context}
                        </context>
                        
                        Question: {input}
                        
                        Answer:
                        """
                    )
                    
                    document_chain = create_stuff_documents_chain(llm, qa_prompt)
                    retriever = st.session_state.vectors.as_retriever(search_kwargs={"k": 5})
                    retrieval_chain = create_retrieval_chain(retriever, document_chain)
                    
                    start = time.process_time()
                    response = retrieval_chain.invoke({'input': prompt_input})
                    response_time = time.process_time() - start
                    
                    # Store in chat history
                    st.session_state.chat_history.append((prompt_input, response['answer']))
                    
                    # Display answer
                    st.markdown(f"""
                        <div class="answer-box">
                            <h4>💡 Answer</h4>
                            <p>{response['answer']}</p>
                            <p style='text-align: right; color: #FFD54F; font-size: 0.9em;'>⏱️ {response_time:.2f}s</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Show sources
                    with st.expander("📚 Source Documents", expanded=False):
                        for i, doc in enumerate(response["context"], 1):
                            st.markdown(f"**📄 Source {i}** - Page {doc.metadata.get('page', 'Unknown')}")
                            st.text(doc.page_content[:400] + "..." if len(doc.page_content) > 400 else doc.page_content)
                            st.markdown("---")
                
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        
        # Display chat history
        if st.session_state.chat_history:
            st.markdown("---")
            st.markdown("### 📜 Conversation History")
            for i, (question, answer) in enumerate(reversed(st.session_state.chat_history[-5:]), 1):
                with st.expander(f"💬 Question {len(st.session_state.chat_history) - i + 1}: {question[:50]}...", expanded=(i==1)):
                    st.markdown(f"**Q:** {question}")
                    st.markdown(f"**A:** {answer}")
    else:
        st.markdown("""
            <div class="custom-card">
                <h3>👋 Welcome to AI Document Intelligence</h3>
                <p>Get started in 3 simple steps:</p>
                <ol style='font-size: 1.1em; line-height: 2em;'>
                    <li>📁 Upload your PDF documents using the sidebar</li>
                    <li>🚀 Click "Process" to analyze your documents</li>
                    <li>💬 Ask questions and get instant AI-powered answers</li>
                </ol>
                <p style='margin-top: 20px;'><strong>Features:</strong></p>
                <ul style='font-size: 1.1em; line-height: 2em;'>
                    <li>🔍 Semantic search across documents</li>
                    <li>🤖 AI-powered summarization</li>
                    <li>💡 Context-aware question answering</li>
                    <li>📊 Document analytics and insights</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)

# Tab 2: Summary
with tab2:
    if st.session_state.summary:
        st.markdown("### 📋 AI-Generated Summary")
        st.markdown(f"""
            <div class="custom-card">
                {st.session_state.summary}
            </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "⬇️ Download Summary (TXT)",
                st.session_state.summary,
                "document_summary.txt",
                mime="text/plain",
                use_container_width=True
            )
        with col2:
            st.download_button(
                "⬇️ Download Summary (MD)",
                st.session_state.summary,
                "document_summary.md",
                mime="text/markdown",
                use_container_width=True
            )
    else:
        st.markdown("""
            <div class="custom-card">
                <h3>📝 Document Summary</h3>
                <p>Generate an AI-powered summary of your documents:</p>
                <ol style='font-size: 1.1em; line-height: 2em;'>
                    <li>Upload and process your documents</li>
                    <li>Click the "Summarize" button in the sidebar</li>
                    <li>Get a comprehensive summary in seconds</li>
                </ol>
                <p style='margin-top: 20px;'><strong>Summary includes:</strong></p>
                <ul style='font-size: 1.1em; line-height: 1.8em;'>
                    <li>Main topics and themes</li>
                    <li>Key findings and insights</li>
                    <li>Important concepts</li>
                    <li>Actionable conclusions</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)

# Tab 3: Analytics
with tab3:
    if st.session_state.documents:
        st.markdown("### 📈 Document Analytics")
        
        stats = calculate_document_stats(st.session_state.documents)
        
        # Create visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📊 Document Metrics")
            fig = create_stats_visualization(stats)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("#### 📈 Statistics Overview")
            metrics_data = {
                'Metric': ['Total Pages', 'Total Words', 'Total Characters', 'Avg Words/Page', 'Avg Chars/Page'],
                'Value': [
                    stats['total_pages'],
                    stats['total_words'],
                    stats['total_chars'],
                    stats['avg_words_per_page'],
                    stats['avg_chars_per_page']
                ]
            }
            
            for metric, value in zip(metrics_data['Metric'], metrics_data['Value']):
                st.metric(metric, f"{value:,}" if isinstance(value, int) else value)
        
        # Page distribution
        st.markdown("#### 📊 Content Distribution")
        page_lengths = [len(doc.page_content) for doc in st.session_state.documents]
        
        fig_dist = px.bar(
            x=list(range(1, len(page_lengths) + 1)),
            y=page_lengths,
            labels={'x': 'Page Number', 'y': 'Character Count'},
            title='Content Length by Page',
            color=page_lengths,
            color_continuous_scale=['#000000', '#1a1a1a', '#2d2d2d', '#FFC107', '#FFD54F']
        )
        fig_dist.update_layout(
            showlegend=False,
            height=400,
            paper_bgcolor='#1a1a1a',
            plot_bgcolor='#0a0a0a',
            font={'color': '#FFC107'},
            title={'font': {'color': '#FFC107', 'size': 20}}
        )
        st.plotly_chart(fig_dist, use_container_width=True)
        
    else:
        st.markdown("""
            <div class="custom-card">
                <h3>📈 Analytics Dashboard</h3>
                <p>Get detailed insights about your documents:</p>
                <ul style='font-size: 1.1em; line-height: 1.8em;'>
                    <li>📊 Content distribution analysis</li>
                    <li>📈 Statistical metrics</li>
                    <li>📉 Visual representations</li>
                    <li>🎯 Performance indicators</li>
                </ul>
                <p style='margin-top: 20px;'>Upload documents to view analytics!</p>
            </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("""
    <div class="footer">
        <h4>🚀 AI DOCUMENT INTELLIGENCE PLATFORM</h4>
        <p>⚡ Powered by NVIDIA NIM | Built with LangChain & Streamlit</p>
        <p style='font-size: 0.9em; margin-top: 10px;'>
            Current Model: <strong>{}</strong> | Version 2.0
        </p>
    </div>
""".format(st.session_state.selected_model), unsafe_allow_html=True)