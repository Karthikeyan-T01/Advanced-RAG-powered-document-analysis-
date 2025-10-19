# 🤖 AI Document Intelligence Platform

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![NVIDIA](https://img.shields.io/badge/NVIDIA-NIM-76B900.svg)

**Transform your PDFs into intelligent conversations powered by NVIDIA AI**

[Features](#-features) • [Quick Start](#-quick-start) • [Demo](#-demo) • [Tech Stack](#-tech-stack)

</div>

---

## 🌟 Features

🔍 **Smart Search** - Ask questions in natural language, get precise answers  
💬 **Interactive Chat** - Converse with your documents like never before  
📊 **AI Summaries** - Generate comprehensive summaries instantly  
📈 **Visual Analytics** - Beautiful charts showing document insights  
🎨 **Modern UI** - Sleek black & yellow design with smooth animations  
🚀 **Multiple AI Models** - Choose from LLaMA 3.1, Mistral, Phi-3 and more  

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Up API Key
Create a `.env` file:
```env
NVIDIA_API_KEY="your_nvidia_api_key_here"
```
Get your free API key at [build.nvidia.com](https://build.nvidia.com/)

### 3. Run the App
```bash
streamlit run app.py
```

### 4. Start Exploring! 🎉
1. Upload your PDF documents
2. Click "Process" to analyze them
3. Ask questions and get instant AI-powered answers

---

## 📸 Demo

**Upload & Process** → **Ask Questions** → **Get Smart Answers** → **View Analytics**

Perfect for:
- 📚 Research papers & academic documents
- 📄 Legal contracts & business reports  
- 📖 Technical manuals & documentation
- 📑 Study materials & textbooks

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| AI Models | NVIDIA NIM (LLaMA, Mistral, Phi-3) |
| Framework | LangChain + Streamlit |
| Vector Store | FAISS |
| Embeddings | NVIDIA AI Endpoints |
| Charts | Plotly |

---

## 💡 How It Works

```
PDF Upload → Text Extraction → AI Embeddings → Vector Store → 
Smart Retrieval → AI Response → Beautiful UI
```

The app uses **Retrieval-Augmented Generation (RAG)** to provide accurate, context-aware answers from your documents.

---

## 📁 Project Structure

```
├── app.py           # Main Streamlit application
├── config.py        # Configuration & model settings
├── utils.py         # Helper functions
├── .env             # API keys (create this)
└── requirements.txt # Dependencies
```

---

## 🎯 Key Capabilities

✅ Multi-document analysis  
✅ Source citations for every answer  
✅ Conversation history export  
✅ Real-time document statistics  
✅ Interactive visualizations  
✅ Multiple summary styles  

---

## 🐛 Troubleshooting

**API Key Error?**  
→ Check your `.env` file has valid `NVIDIA_API_KEY`

**Model Loading Failed?**  
→ Try a different model from the sidebar

**PDF Won't Process?**  
→ Ensure PDF isn't password-protected

---

## 🚀 Coming Soon

- [ ] Word & Excel document support
- [ ] Multi-language documents
- [ ] Advanced search filters
- [ ] Cloud deployment guide

---

## 📄 License

MIT License - feel free to use and modify!

---

<div align="center">

**⭐ Star this repo if you find it useful!**

Made with ❤️ using NVIDIA NIM • LangChain • Streamlit
</div>
