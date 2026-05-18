# 🎭 Debate Agent - Multi-Agent AI Debate Platform

<div align="center">

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2.0%2B-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![Groq](https://img.shields.io/badge/Groq-API-green.svg)](https://console.groq.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40.0%2B-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-quality, LangGraph-powered debate platform where two AI agents argue opposite sides of a topic, an evaluator scores each round, and a judge delivers the final verdict. ⚖️

[Features](#-features) • [Installation](#-installation) • [Usage](#-quick-start) • [Architecture](#-architecture) • [License](#-license)

</div>

---

## 🎯 Overview

**Debate Agent** is an intelligent, multi-agent debate system that leverages cutting-edge AI technology to simulate realistic debates. Powered by **Groq** for blazingly fast inference and presented through an intuitive **Streamlit** interface, this platform enables users to explore topics from multiple perspectives with structured argumentation and expert evaluation.

### Key Highlights ✨

- 🤖 **Dual AI Agents**: Autonomous agents arguing FOR and AGAINST any topic
- 📊 **Real-time Evaluation**: Independent evaluator scores arguments on logic, clarity, and persuasiveness
- 👨‍⚖️ **Expert Judge**: AI judge provides final verdict with detailed reasoning
- ⚡ **Lightning-Fast**: Powered by Groq's ultra-efficient LLMs
- 🎨 **Beautiful UI**: Streamlit-based interface for seamless interaction
- 📝 **Structured Output**: Exportable debate transcripts in Markdown format

---

## 📸 Screenshots

<div align="center">

### Debate Interface
![Debate Interface](./assets/1.png)

### Evaluation Metrics
![Evaluation Metrics](./assets/2.png)

### Judge Verdict
![Judge Verdict](./assets/3.png)

</div>

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎭 **Dual Argumentation** | Two AI agents present compelling arguments from opposing viewpoints |
| 🏆 **Multi-Round Debates** | Configurable rounds with escalating argument complexity |
| 📊 **Smart Evaluation** | Automatic scoring based on logic, clarity, and persuasiveness metrics |
| 🎯 **Final Judgment** | Expert AI judge provides reasoned verdict and analysis |
| 💾 **Export Debates** | Save complete debate transcripts as Markdown files |
| 🔧 **Customizable Prompts** | External prompt files for easy behavior tuning |
| 🌊 **State Management** | Robust TypedDict-based state flow through entire debate cycle |
| 🚀 **Production-Ready** | Error handling, fallback strategies, and structured JSON parsing |

---

## 🛠️ Tech Stack

<table>
<tr>
<td>

**Core Framework**
- LangGraph (orchestration)
- LangChain (AI integration)
- Groq API (LLM provider)

</td>
<td>

**Frontend & UI**
- Streamlit (web interface)
- Python 3.9+

</td>
<td>

**Utilities**
- Pydantic (data validation)
- python-dotenv (config)
- Rich (terminal formatting)

</td>
</tr>
</table>

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- Groq API key ([Get one free](https://console.groq.com))
- pip or your preferred Python package manager

### 📥 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/debate-agent.git
   cd debate-agent
   ```

2. **Create virtual environment** 🐍
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies** 📦
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables** ⚙️
   ```bash
   cp .env.example .env
   # Edit .env and add your Groq API key
   ```

5. **Run the application** 🎬
   ```bash
   streamlit run app.py
   ```

   The app will open at `http://localhost:8501` 🌐

---

## 📖 Usage

### Basic Debate

1. **Enter a debate topic** (e.g., "AI will revolutionize healthcare")
2. **Set the number of rounds** (1-5)
3. **Click "Start Debate"** to begin the process
4. **Watch the magic happen:**
   - FOR agent presents opening argument
   - AGAINST agent presents counter-argument
   - Evaluator scores both sides
   - Loop repeats for each round
   - Judge delivers final verdict
5. **Export transcript** for future reference

### Configuration

Edit prompt files in the `prompts/` directory to customize agent behavior without touching code:
- `for_prompt.txt` — Instruction set for the supporting agent
- `against_prompt.txt` — Instruction set for the opposing agent
- `evaluator_prompt.txt` — Evaluation criteria and scoring logic
- `judge_prompt.txt` — Final judgment guidelines

---

## 🏗️ Architecture

### System Workflow

```
┌─────────────────────┐
│ Initialize Debate   │
└──────────┬──────────┘
           ↓
    ┌──────────────┐
    │  FOR Agent   │
    └──────┬───────┘
           ↓
    ┌──────────────────┐
    │ AGAINST Agent    │
    └──────┬───────────┘
           ↓
    ┌──────────────────┐
    │  Evaluator Agent │
    └──────┬───────────┘
           ↓
    ┌──────────────────────┐
    │  Loop Controller     │
    └──┬──────────────┬────┘
       │              │
   Continue       Judge
       │              │
       └──────┬───────┘
              ↓
       ┌─────────────┐
       │   Judge     │
       │   (Final)   │
       └─────────────┘
```

### Key Design Patterns

🔹 **TypedDict State Management** — Single shared state object flows through all nodes, maintaining consistency

🔹 **State Ownership** — Each node writes only to its own fields, preventing cross-contamination

🔹 **Conditional Looping** — `loop_controller` with conditional edges enables genuine cyclic workflows

🔹 **External Prompts** — Non-developers can tune agent behavior via `.txt` files

🔹 **Robust Parsing** — Three-strategy JSON parser with intelligent fallback defaults

---

## 📁 Project Structure

```
debate-agent/
├── 📄 app.py                      # Streamlit application entry point
├── 🔧 config.py                   # Configuration and constants
├── 📊 graph.py                    # LangGraph workflow definition
├── 🎯 state.py                    # TypedDict state definitions
├── 📋 requirements.txt             # Python dependencies
├── 📖 README.md                    # This file
├── .env                           # Environment variables (not in repo)
│
├── 🤖 agents/                      # AI Agent implementations
│   ├── for_agent.py               # Supporting argument agent
│   ├── against_agent.py           # Counter-argument agent
│   ├── evaluator_agent.py         # Scoring evaluator agent
│   └── judge_agent.py             # Final verdict judge agent
│
├── 💬 prompts/                     # Agent instruction prompts
│   ├── for_prompt.txt
│   ├── against_prompt.txt
│   ├── evaluator_prompt.txt
│   └── judge_prompt.txt
│
├── 📚 utils/                       # Utility modules
│   ├── formatter.py               # Output formatting utilities
│   ├── scoring.py                 # Debate scoring logic
│   └── transcript.py              # Debate transcript export
│
└── 📤 outputs/                     # Generated debate outputs
    └── debates/                   # Saved debate transcripts
```

---

## 🔒 Environment Variables

Create a `.env` file in the project root:

```env
# Groq API Configuration
GROQ_API_KEY=your_groq_api_key_here

# LLM Model Selection (default: llama-3.3-70b-versatile)
GROQ_MODEL=llama-3.3-70b-versatile

# Debug Mode (optional)
DEBUG=false
```

---

## 📊 How Scoring Works

The evaluator agent assesses each argument using:

- ✅ **Logic & Reasoning**: How well-founded are the claims?
- ✅ **Clarity & Persuasiveness**: Is the argument easy to understand and compelling?
- ✅ **Relevance**: Does it address the core debate question?
- ✅ **Evidence Quality**: Are there supporting examples or data?

Scores range from 0-10 with detailed breakdowns for transparency.

---

## 🐛 Troubleshooting

**Error: "GROQ_API_KEY not found"**
- Ensure `.env` file exists in project root
- Verify API key is correctly set
- Check: `cat .env | grep GROQ_API_KEY`

**Slow Response Times**
- Verify internet connection
- Check Groq API status page
- Consider using a faster model variant

**JSON Parsing Errors**
- Review agent output in logs
- Check prompt files for formatting issues
- Enable DEBUG mode in `.env`

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Areas for Contribution

- 🎨 Enhanced UI/UX in Streamlit
- 📈 Additional scoring metrics
- 🌍 Multi-language support
- 🧪 Comprehensive test suite
- 📚 Documentation improvements

---

## 📝 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2026 Debate Agent Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
```

---

## 👨‍💻 Author

**Your Name**
- 🔗 GitHub: [@atharvay774](https://github.com/yourusername)

- 📧 Email: atharvay774@gmail.com


---

## ⭐ Show Your Support

If you find this project useful, please consider:
- ⭐ Starring this repository
- 🔗 Sharing it with others
- 🐛 Reporting issues and suggesting improvements
- 👥 Contributing to the project

---




<div align="center">

**Made with ❤️ by the Debate Agent Team**

[Back to Top](#-debate-agent---multi-agent-ai-debate-platform)

</div>

```
debate-agent/
├── app.py                    # Streamlit UI entry point
├── graph.py                  # LangGraph workflow definition
├── state.py                  # DebateState TypedDict schema
├── config.py                 # Centralized environment config
│
├── agents/
│   ├── __init__.py
│   ├── for_agent.py          # FOR debate agent
│   ├── against_agent.py      # AGAINST debate agent
│   ├── evaluator_agent.py    # Round scoring agent
│   └── judge_agent.py        # Final verdict agent
│
├── prompts/
│   ├── for_prompt.txt        # FOR agent system prompt
│   ├── against_prompt.txt    # AGAINST agent system prompt
│   ├── evaluator_prompt.txt  # Evaluator scoring prompt
│   └── judge_prompt.txt      # Judge verdict prompt
│
├── utils/
│   ├── __init__.py
│   ├── formatter.py          # Display & prompt formatting helpers
│   ├── scoring.py            # Score parsing & aggregation
│   └── transcript.py         # Markdown transcript generation
│
├── outputs/
│   └── debates/              # Generated debate transcripts
│
├── requirements.txt
├── README.md
├── .env.example
└── .gitignore
```

---

## Setup

### 1. Clone the repository

```bash
git clone <repo-url>
cd debate-agent
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# or
.venv\Scripts\activate      # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and add your Groq API key:

```
GROQ_API_KEY=gsk_your_actual_key_here
MODEL_NAME=llama-3.3-70b-versatile
MAX_ROUNDS=3
TEMPERATURE=0.7
```

> Get a free API key at [console.groq.com](https://console.groq.com).

---

## Usage

### Run the Streamlit app

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

### Using the UI

1. Enter a debate topic (e.g., "Universal Basic Income should be implemented globally")
2. Select a debate style (formal, academic, casual, lincoln-douglas)
3. Choose the number of rounds (1–3)
4. Click **Start Debate**

The system will:
- Run the full LangGraph workflow
- Display arguments round by round
- Show evaluator scores with detailed breakdowns
- Present the judge's final verdict
- Save and offer a downloadable Markdown transcript

---

## LangGraph Flow (Detailed)

| Node | Input State | Output State | Description |
|------|-----------|-------------|-------------|
| `initialize_debate` | topic, config | current_turn | Sets up the debate context |
| `for_agent` | topic, history | arguments_for, debate_history | Generates FOR argument |
| `against_agent` | topic, history (incl. FOR) | arguments_against, debate_history | Generates AGAINST argument |
| `evaluator_agent` | current round args | evaluator_scores | Scores both sides on 5 criteria |
| `loop_controller` | current_round, max_rounds | current_round (incremented) | Decides continue or terminate |
| `judge_agent` | full history, all scores | final_verdict, winner | Delivers the final decision |

### Conditional Edge Logic

```python
def should_continue(state):
    if state["current_round"] <= state["max_rounds"]:
        return "continue"   # → back to for_agent
    return "judge"          # → to judge_agent → END
```

---

## Scoring Criteria

The evaluator agent scores each side on five dimensions (1–10 each):

1. **Logic** — soundness of reasoning, absence of fallacies
2. **Evidence** — use of specific examples, data, or concrete support
3. **Rebuttal Strength** — effectiveness of counterarguments
4. **Clarity** — clarity of expression, organization of ideas
5. **Persuasiveness** — overall convincing power

Maximum score per round per side: **50 points**.

---

## Deployment

### Railway

```toml
# Procfile
web: streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

Set the `GROQ_API_KEY` environment variable in the Railway dashboard.

### Render

Create a new **Web Service** pointing to this repository. Set environment variables in the Render environment panel.

---



## Future Improvements

- Streaming responses for real-time argument display
- Multi-user support with session management
- Web search integration for evidence retrieval
- RAG-enhanced agents with domain knowledge bases
- Voice input/output capabilities
- Customizable scoring rubrics via the UI
- Debate replay and analysis tools
- A/B testing different prompt strategies
- Internationalization (multi-language debates)

---

## License

MIT
