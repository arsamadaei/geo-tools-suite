# GEO Tools Suite

A collection of geospatial tools powered by Large Language Models (LLMs). This suite is designed to be modular, sharing core logic for location data and LLM session management across various specialized utilities.

## Tools in this Suite

### 1. Ranking Benchmark (`tools/ranking_benchmark`)
A tool to benchmark how different LLMs rank entities (like companies or services) across various geographic locations.
- **Features**: Multi-model support, automated prompting, geospatial visualization (interactive maps).
- **Output**: Generates HTML maps showing average rankings and model reasoning by location.

## Project Structure

```text
geo-tools-suite/
├── core/               # Shared logic
│   ├── locations.py    # Centralized coordinate data
│   └── session.py      # Base LLM session management
├── tools/              # Specialized tools
│   └── ranking_benchmark/
│       ├── main.py     # Entry point for the benchmarker
│       └── prompts.toml # Tool-specific configuration
└── requirements.txt    # Shared dependencies
```

## Setup

1. **Clone the repository.**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure Environment**:
   Create a `.env` file in the root directory with your API keys:
   ```env
   OPENAI_API_KEY=your_key
   GOOGLE_API_KEY=your_key
   ANTHROPIC_API_KEY=your_key
   TRIALS=3
   ```

## Usage

To run the Ranking Benchmark:
```bash
python tools/ranking_benchmark/main.py
```

## License
MIT
