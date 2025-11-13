# Recollab-AI-powered-meeting-video-summarize
A smart LLM-based system that converts long meeting videos into clean, structured, and actionable summary reports. Built using Gemini models, Flask API, and a modern UI, Recollab automates transcription, summarization, and PDF report generation to boost productivity in remote collaboration.

# Recollab – AI-Powered Meeting Video Summarizer  
### Transforming long meeting videos into clear, structured summary reports

Recollab is an AI-driven video summarization system designed to automate the creation of concise documentation from long meeting videos. Using **Google Gemini LLMs**, Recollab extracts important insights, identifies key points, and generates a well-formatted summary report—saving hours of manual note-taking.

This project is built as part of a final-year engineering project at **VPKBIET, Baramati**, under the Department of AI & Data Science.

---

##  Features

- **Upload meeting videos (MP4 and more)**
- **Automatic transcript + summary generation** using Gemini Flash models  
- **Custom prompt support** to control structure of summaries  
- **Structured meeting report generation**  
  - Key points  
  - Discussion topics  
  - Action items  
  - Conclusions  
- **Downloadable PDF report** with watermark  
- **Modern, responsive UI** (HTML, CSS, JS)  
- **Flask backend API for LLM processing**  
- **Supports long video uploads** (up to 500 MB)

---

##  Tech Stack

### **Frontend**
- HTML5 / CSS3  
- JavaScript  
- Responsive UI  
- PDF generation (jsPDF)

### **Backend**
- Python 3.11  
- Flask REST API  
- Google Generative AI (Gemini 1.5 Flash, 2.0 Flash, 2.5 Flash Preview)

### **AI Models**
- Gemini Flash series for:  
  - Video understanding  
  - Transcript generation  
  - Abstractive summarization  

### **Other Tools**
- StarUML (UML Diagrams)  
- Draw.io  
- LaTeX (Documentation)

---

##  System Architecture

The system follows a modular flow:

1. **Video & Audio Processing**  
2. **Prompt Crafting**  
3. **Model Selection (Gemini)**  
4. **Summarization**  
5. **Report Generation (PDF)**

---

