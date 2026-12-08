# USD 405 Lyons Parent-Student Handbook AI

Live site: **https://masonr-09876.github.io/LYONS-HAND-BOOK/**

An AI-powered Q&A web app and handbook browser for the **Lyons USD 405 Parent-Student Handbook** (67 pages, 159 sections, 238 indexed chunks).

## How this solves the "file too big" problem

Large school handbook PDFs often fail to upload to GitHub or exceed AI prompt/context limits because of PDF overhead and repeating boilerplate. This project solves that with a two-part **Retrieval-Augmented Generation (RAG)** pipeline:

1. **Compact Extraction (`scripts/extract_handbook.py`)**:
   - Extracts all 67 pages of the USD 405 handbook PDF into pure structured text (`data/handbook.txt` ~233 KB, `data/handbook.json` ~583 KB, `handbook-data.js` ~532 KB).
   - Segments the handbook into **238 section-aware chunks** with printed handbook page numbers (`1–60`), PDF page numbers (`1–67`), and repaired Table of Contents links.
2. **Smart Chunked Search (`app.js`)**:
   - Uses BM25 ranking + school-handbook synonym expansion (`cell phone` → `personal electronic devices`, `snow day` → `inclement weather`, `hoodie` → `dress code`, etc.).
   - **Built-in Smart Q&A (default)**: Works 100% locally in your browser with no API key required, showing synthesized answers, exact handbook quotes, and clickable page citations.
   - **Optional AI API Mode (Gemini / OpenAI)**: Sends **only the top 5 matching chunks (~1,500 words)** instead of the entire 67-page PDF, preventing context-window or upload-size errors.
   - **In-Browser PDF Shrinker**: Drag and drop any new PDF right into the web app (`Load / Shrink PDF`) to extract text and export a small `.txt` or `.json` file.
