# LLM Orchestration & RAG Reference Architecture

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-1C3C3C?style=flat-square)
![Architecture](https://img.shields.io/badge/Architecture-Modular%20%7C%20RAG%20%7C%20Agents-0F172A?style=flat-square)

Modular LLM orchestration, RAG retrieval pipelines, and tool-augmented agent runtimes built with LangChain. Designed around composable LCEL execution primitives and schema-validated inference workflows.

---

## System Architecture

LCEL (`|`) acts as the core execution backbone, composing stateless primitives across inference, retrieval, and agentic tool loops:

    ┌────────────┐     ┌────────────────────┐     ┌───────────────┐     ┌────────────────────────┐
    │ User Query │ ──► │ ChatPromptTemplate │ ──► │   ChatModel   │ ──► │ Structured Output /    │
    └────────────┘     └────────────────────┘     └───────┬───────┘     │ Pydantic Schema Parser │
                                                          │             └────────────────────────┘
                                        ┌─────────────────┴─────────────────┐
                                        ▼                                   ▼
                         ┌─────────────────────────────┐     ┌─────────────────────────────┐
                         │      RAG Retrieval Path     │     │     Agentic Tool Runtime    │
                         │                             │     │                             │
                         │ Loaders ─► Splitters        │     │ ReAct Loop ◄──► Memory      │
                         │    │                        │     │    │                        │
                         │    ▼                        │     │    ▼                        │
                         │ Embeddings ─► Vector Store  │     │ Schema-Bound @tool Calls    │
                         └─────────────────────────────┘     └─────────────────────────────┘

---

## Module Breakdown

| Directory | Subsystem | Core Patterns & Primitives |
| :--- | :--- | :--- |
| **`Model_component/`** | Provider Layer | Unified `LLM`, `ChatModel`, and `Embeddings` interfaces decoupled from vendor SDKs. |
| **`Prompt_component/`** | Prompt Layer | Parameterized `PromptTemplate`, `ChatPromptTemplate`, and `MessagesPlaceholder`. |
| **`output_parser/`** | Contract Enforcement | Deterministic parsing via `StrOutputParser`, `JsonOutputParser`, and `PydanticOutputParser`. |
| **`Langchain_Chain/`** | Chain Orchestration | Sequential, parallel, and conditional execution chains. |
| **`Runnables/`** | Execution Primitives | Composable LCEL (`\|`), `RunnableParallel`, `RunnableBranch`, and `RunnableLambda`. |
| **`Langchain_Document_Loader/`** | Data Ingestion | Multi-format document loaders (`PyPDFLoader`, `TextLoader`, `WebBaseLoader`, `CSVLoader`). |
| **`Text_Splitters/`** | Chunking Layer | Recursive character, token-aware, and semantic text splitting strategies. |
| **`Vector_Stores_Retrievers/`** | Semantic Retrieval | Dense vector indexing (FAISS/Chroma), similarity search, and MMR retrievers. |
| **`Tools_Agents/`** | Agentic Runtime | `@tool` definitions, schema-validated tool calling, and ReAct reasoning loops. |

---

## Reference Pattern

Inference workflows enforce strict output schemas at the model boundary using LCEL piping:

```python
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

class AnalysisResult(BaseModel):
    summary: str = Field(description="Concise technical summary of the input")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score between 0 and 1")

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0)
parser = PydanticOutputParser(pydantic_object=AnalysisResult)

template = PromptTemplate(
    template="Analyze the following technical input.\n{format_instructions}\nInput: {query}",
    input_variables=["query"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = template | model | parser
result = chain.invoke({"query": "Evaluate vector index latency in dense retrieval."})

print(result)
```

---

## Key Implementation Patterns

* **Schema Enforcement at Inference Boundaries:** Unstructured LLM text is constrained via `PydanticOutputParser` and `with_structured_output()` before passing data to downstream logic, preventing runtime parsing failures.
* **Composable Execution Graphs:** Workflows are assembled from stateless `Runnable` units (`RunnableParallel`, `RunnableBranch`, `RunnableLambda`), gaining native `.stream()`, `.batch()`, and `.ainvoke()` support out of the box.
* **Chunk Overlap & Metadata Preservation:** Document ingestion pipelines preserve source metadata across recursive splits so retrieved context remains traceable during RAG synthesis.
* **Provider-Agnostic Abstractions:** Model invocations target base chat/embedding interfaces, allowing hosted APIs (OpenAI, Gemini) and open-weights models (HuggingFace) to be swapped cleanly.

---

## Quickstart

### 1. Environment Setup

```bash
git clone [https://github.com/divyansBaserra/Gen_ai.git](https://github.com/divyansBaserra/Gen_ai.git)
cd Gen_ai

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configuration

Create a `.env` file in the root directory based on `.env.example`:

```env
OPENAI_API_KEY="your-key-here"
GOOGLE_API_KEY="your-key-here"
HUGGINGFACEHUB_API_TOKEN="your-token-here"
```

### 3. Execution

Run any module independently as a standalone script:

```bash
python Runnables/runnable_parallel.py
```

---

## Tech Stack

* **Orchestration:** LangChain Core, LangChain Community, LCEL
* **Validation & Typing:** Pydantic v2
* **Vector Stores:** FAISS, ChromaDB
* **Runtime:** Python 3.11+
