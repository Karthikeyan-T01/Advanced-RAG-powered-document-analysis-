🤖 AI Document Intelligence Platform

🌟 Features
🔍 Smart Search - Ask questions in natural language, get precise answers
💬 Interactive Chat - Converse with your documents like never before
📊 AI Summaries - Generate comprehensive summaries instantly
📈 Visual Analytics - Beautiful charts showing document insights
🎨 Modern UI - Sleek black & yellow design with smooth animations
🚀 Multiple AI Models - Choose from LLaMA 3.1, Mistral, Phi-3 and more

🚀 Quick Start
1. Install Dependencies
bashpip install -r requirements.txt
2. Set Up API Key
Create a .env file:
envNVIDIA_API_KEY="your_nvidia_api_key_here"
Get your free API key at build.nvidia.com
3. Run the App
bashstreamlit run app.py
4. Start Exploring! 🎉

Upload your PDF documents
Click "Process" to analyze them
Ask questions and get instant AI-powered answers


📸 Demo
Upload & Process → Ask Questions → Get Smart Answers → View Analytics
Perfect for:

📚 Research papers & academic documents
📄 Legal contracts & business reports
📖 Technical manuals & documentation
📑 Study materials & textbooks


🛠 Tech Stack
ComponentTechnologyAI ModelsNVIDIA NIM (LLaMA, Mistral, Phi-3)FrameworkLangChain + StreamlitVector StoreFAISSEmbeddingsNVIDIA AI EndpointsChartsPlotly

💡 How It Works
PDF Upload → Text Extraction → AI Embeddings → Vector Store → 
Smart Retrieval → AI Response → Beautiful UI
The app uses Retrieval-Augmented Generation (RAG) to provide accurate, context-aware answers from your documents.

📁 Project Structure
├── app.py           # Main Streamlit application
├── config.py        # Configuration & model settings
├── utils.py         # Helper functions
├── .env             # API keys (create this)
└── requirements.txt # Dependencies

🎯 Key Capabilities
✅ Multi-document analysis
✅ Source citations for every answer
✅ Conversation history export
✅ Real-time document statistics
✅ Interactive visualizations
✅ Multiple summary styles

🐛 Troubleshooting
API Key Error?
→ Check your .env file has valid NVIDIA_API_KEY
Model Loading Failed?
→ Try a different model from the sidebar
PDF Won't Process?
→ Ensure PDF isn't password-protected

🚀 Coming Soon

 Word & Excel document support
 Multi-language documents
 Advanced search filters
 Cloud deployment guide


📄 License
MIT License - feel free to use and modify!

<div align="center">
⭐ Star this repo if you find it useful!
Made with ❤️ using NVIDIA NIM • LangChain • Streamlit
Report Bug • Request Feature
</div>
