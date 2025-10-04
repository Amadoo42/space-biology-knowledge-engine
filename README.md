# 🚀 NASA Bioscience Engine

A powerful semantic search engine for NASA space biology research papers, featuring AI-powered paper comparison, stance detection, and knowledge graph visualization.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/flask-2.0+-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## ✨ Features

### Core Functionality
- **🔍 Advanced Semantic Search**: Hybrid search combining BM25 and semantic embeddings for highly relevant results
- **📊 Smart Ranking**: Multi-factor scoring system considering:
  - Semantic similarity (35% weight)
  - BM25 text matching (20%)
  - Title relevance (20%)
  - Keyword overlap (8%)
  - Publication recency (3%)
  - Citation metrics (10%)
- **📈 Publication Trends**: Visual charts showing research output over the last 7 years
- **🔗 Paper Similarity**: Find related papers using citation networks, keywords, and semantic analysis

### Advanced Features
- **⚖️ Stance Detection**: Compare two papers and determine if they agree, disagree, or are neutral
- **🕸️ Knowledge Graph**: Build a network of related papers based on similarity thresholds
- **🎯 Rich Metadata**: Extracts key findings, impacts, limitations, knowledge gaps, and research questions
- **🔬 REST API**: Full API access for programmatic queries and integration

## 📋 Table of Contents
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Usage Guide](#usage-guide)
- [API Documentation](#api-documentation)
- [Data Pipeline](#data-pipeline)
- [Configuration](#configuration)
- [Contributing](#contributing)
- [License](#license)

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- 4GB+ RAM (for embedding models)

### Setup

1. **Clone the repository**
```bash
git clone <repository-url>
cd <project-directory>
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**
```bash
cp .env.example .env
# Edit .env and add your Cohere API key for stance detection
```

5. **Initialize the database**
```bash
cd Site
python inject_data.py
```

## 🚀 Quick Start

### Starting the Application

```bash
cd Site
python backend.py
```

The application will be available at `http://localhost:5000`

### Basic Search
1. Navigate to the home page
2. Enter your search query (e.g., "microgravity effects on bone density")
3. View ranked results with relevance scores
4. Click on any paper to see detailed information

### Comparing Papers
1. Open any paper detail page
2. Click the "Compare Papers" button
3. Search for a second paper to compare
4. View the stance analysis showing agreement/disagreement

## 📁 Project Structure

```
.
├── Site/                          # Main application directory
│   ├── backend.py                 # Flask application & search engine
│   ├── inject_data.py            # Database initialization script
│   ├── papers.db                 # SQLite database (generated)
│   ├── templates/                # HTML templates
│   │   ├── index.html           # Search homepage
│   │   ├── results.html         # Search results page
│   │   ├── paper.html           # Paper detail page
│   │   ├── compare_selection.html
│   │   └── compare_results.html
│   └── static/                   # CSS and JavaScript assets
│       ├── st.css               # Main stylesheet
│       └── js/
│           ├── main.js          # UI interactions
│           └── bar.js           # Chart visualizations
├── scripts/                      # Data processing scripts
│   ├── parsing.py               # Web scraper for papers
│   ├── add_more_useless_features.py  # LLM-based extraction
│   └── related_stuff.py         # Embedding & neighbor computation
├── llm/                         # LLM integration modules
│   ├── StanceDet.py            # Stance detection logic
│   ├── summarize_smoke.py      # Summarization utilities
│   └── ingest.py               # Data ingestion helpers
├── data/                        # Raw data processing
│   └── parsing.py              # HTML parsing utilities
├── database/                    # JSON paper database (input)
├── requirements.txt            # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

## 📖 Usage Guide

### Web Interface

#### 1. Search Papers
- Enter keywords, topics, or author names
- Results are ranked by relevance score (0-100%)
- View publication year and author information
- See abstract previews for quick scanning

#### 2. View Paper Details
Each paper page includes:
- Full abstract and sections
- Author list and keywords
- Year of publication
- Key findings and impacts
- Research questions and knowledge gaps
- Similar papers (automatically computed)
- Link to original source

#### 3. Compare Papers
- Select a base paper
- Search for a comparison paper
- View stance analysis:
  - **Agree**: Papers support similar conclusions
  - **Disagree**: Papers contradict each other
  - **Neutral**: No clear agreement/disagreement
- Get AI-generated explanations

### Command Line Tools

#### Process New Papers
```bash
python scripts/parsing.py \
  --input data/papers.csv \
  --out outputs/papers.jsonl \
  --dir outputs/papers_json \
  --limit 100
```

#### Compute Paper Embeddings
```bash
python scripts/related_stuff.py \
  --dir outputs/papers_json \
  --k 10 \
  --mmr \
  --candidate 50
```

#### Extract Metadata with LLM
```bash
python scripts/add_more_useless_features.py
```

## 🔌 API Documentation

### Search Papers
```http
GET /api/search?q=microgravity
```

**Response:**
```json
{
  "query": "microgravity",
  "results": [
    {
      "paper_id": "001",
      "title": "Effects of Microgravity...",
      "year": 2017,
      "score": 0.892,
      "abstract": "...",
      "authors": ["..."],
      "keywords": ["..."],
      "factors": {
        "semantic": 0.85,
        "bm25": 0.72,
        "title_match": 1.0
      }
    }
  ],
  "count": 15
}
```

### Get Similar Papers
```http
GET /api/similar/001?top_n=5&min_similarity=0.3
```

**Response:**
```json
{
  "paper_id": "001",
  "similar_papers": [
    {
      "paper_id": "042",
      "title": "Related Paper Title",
      "year": 2018,
      "similarity": 0.762,
      "similarity_breakdown": {
        "semantic": 0.81,
        "citation": 0.45,
        "keyword": 0.67
      }
    }
  ]
}
```

### Paper Similarity
```http
GET /api/similarity/001/042
```

### Knowledge Graph
```http
GET /api/knowledge_graph?threshold=0.3
```

## 🔄 Data Pipeline

### 1. Paper Collection
```bash
# Create CSV with Title,Link columns
# papers.csv format:
# Title,Link
# "Paper Title 1","https://..."
# "Paper Title 2","https://..."
```

### 2. Parse & Extract
```bash
python scripts/parsing.py --input data/papers.csv --out outputs/papers.jsonl --dir database --limit 607
```

### 3. LLM Enhancement (Optional)
```bash
# Requires COHERE_API_KEY in .env
python scripts/add_more_useless_features.py
```

### 4. Load Database
```bash
cd Site
python inject_data.py
```

### 5. Launch Application
```bash
python backend.py
```

## ⚙️ Configuration

### Environment Variables (.env)
```env
# Cohere API for stance detection and summarization
COHERE_API_KEY=your_cohere_api_key_here
CO_API_KEY=your_cohere_api_key_here
```

### Search Parameters (backend.py)
```python
# Adjust scoring weights
weights = [
    0.35,  # semantic similarity
    0.20,  # BM25 text matching
    0.20,  # title match
    0.08,  # keyword overlap
    0.03,  # abstract match
    0.02,  # author overlap
    0.02,  # recency
    0.10   # citation score
]

# Similarity thresholds
min_similarity = 0.3  # Minimum for "related papers"
```

## 🎨 Customization

### Changing the Theme
Edit `Site/static/st.css` to customize colors and styling:
```css
body {
    background: #0a0a23;  /* Deep space background */
    color: #e0eaff;       /* Light text */
}
```

### Adding New Sections
Modify `Site/templates/paper.html` to display additional metadata fields.

## 🧪 Testing

### Run Search Tests
```bash
# Test search functionality
curl "http://localhost:5000/api/search?q=microgravity"

# Test similarity
curl "http://localhost:5000/api/similarity/001/002"
```

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Development Guidelines
- Follow PEP 8 style guide for Python code
- Add docstrings to all functions
- Test your changes thoroughly
- Update documentation as needed

## 📊 Database Schema

### Papers Table
```sql
CREATE TABLE papers (
    paper_id TEXT PRIMARY KEY,
    title TEXT,
    sections TEXT,           -- JSON: {section_name: text}
    keywords TEXT,           -- JSON: [keyword1, keyword2, ...]
    authors TEXT,            -- JSON: [author1, author2, ...]
    year INTEGER,
    URL TEXT,
    refers TEXT,            -- JSON: [reference1, reference2, ...]
    short_summary TEXT,
    key_findings TEXT,      -- JSON: [finding1, finding2, ...]
    impacts TEXT,           -- JSON: [impact1, impact2, ...]
    limitations_or_unknowns TEXT,
    knowledge_gaps TEXT,
    research_questions TEXT,
    suggested_experiments_or_methods TEXT,
    data_needed TEXT,
    priority_score REAL
)
```

### Embeddings Table
```sql
CREATE TABLE embeddings (
    paper_id TEXT PRIMARY KEY,
    embedding BLOB,         -- numpy float32 array
    FOREIGN KEY(paper_id) REFERENCES papers(paper_id)
)
```

## 🐛 Troubleshooting

### Database Not Found
```bash
# Ensure you're in the Site directory
cd Site
python inject_data.py
```

### Model Loading Issues
```bash
# Clear cache and reinstall
pip uninstall sentence-transformers
pip install sentence-transformers
```

### Port Already in Use
```bash
# Change port in backend.py
app.run(debug=True, host="0.0.0.0", port=5001)
```

## 📚 Technologies Used

- **Backend**: Flask, SQLite
- **Search**: BM25 (rank-bm25), Sentence Transformers
- **LLM**: Cohere API
- **Frontend**: HTML, CSS, Vanilla JavaScript
- **Data Processing**: BeautifulSoup, pandas, NumPy
- **Embeddings**: all-MiniLM-L6-v2 model

## 📈 Performance

- **Search Speed**: ~50-100ms for typical queries
- **Database Size**: ~100MB for 600 papers
- **Memory Usage**: ~2-3GB (with embeddings loaded)
- **Concurrent Users**: Supports 10-20 simultaneous searches

## 🔮 Future Enhancements

- [ ] Advanced filtering (by year, author, institution)
- [ ] Citation network visualization (D3.js/Cytoscape.js)
- [ ] PDF upload and parsing
- [ ] Collaborative annotations
- [ ] Export search results to CSV/JSON
- [ ] User accounts and saved searches
- [ ] Email alerts for new relevant papers

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors

- **Ahmad Amin**
- **Muhammed Esmail**
- **Seif Lashin**
- **Ahmed Osama**
- **Bimen Nagy**
- **Ahmed Emara**

## 🙏 Acknowledgments

- NASA for open access to space biology research
- Sentence Transformers for semantic search capabilities
- Cohere for LLM-powered features
- The open-source community

## 📧 Contact

For questions or support, please open an issue on GitHub.

---

**Made with ❤️ for space biology research**

