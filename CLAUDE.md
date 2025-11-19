# CLAUDE.md - Alethia Codebase Guide for AI Assistants

## Project Overview

**Alethia** is a Python package for entity matching, standardization, and visualization using embeddings from large language models. It helps clean and standardize messy entity data (location names, product names, medical records, etc.) by leveraging semantic similarity and embedding visualizations.

- **Version**: 0.1.0
- **License**: MIT
- **Python Support**: 3.8 - 3.13
- **Author**: Saket Choudhary (saketkc@gmail.com)
- **Repository**: https://github.com/saketkc/alethia
- **Development Status**: Beta

### Core Capabilities

1. **Entity Matching**: Align messy entity names with standardized reference lists using semantic similarity
2. **Multiple Backends**: Support for SentenceTransformers, FastEmbed, OpenAI, Google Gemini, RapidFuzz
3. **Embedding Analysis**: Generate and analyze embeddings using state-of-the-art models
4. **Visualization**: PCA and UMAP dimensionality reduction with customizable plots
5. **Fuzzy Matching**: String similarity algorithms for fallback matching

---

## Repository Structure

```
/home/user/alethia/
├── alethia/                    # Main source package (4,436+ lines)
│   ├── __init__.py            # Package exports (40+ public functions)
│   ├── alethia.py             # Core matching engine (2,078 lines)
│   ├── cli.py                 # Command-line interface (20 lines)
│   ├── embeddings.py          # Embedding generation (453 lines)
│   ├── fuzzy_match.py         # Fuzzy matching algorithms (497 lines)
│   ├── models.py              # Model recommendations & MTEB (689 lines)
│   ├── similarity.py          # FAISS similarity matching (26 lines)
│   ├── stats.py               # Visualization & dimensionality (280 lines)
│   ├── utils.py               # Utility functions (319 lines)
│   └── data/                  # Package data files
│       ├── mteb_dashboard.csv # MTEB model benchmarks
│       ├── India_all_state_districts.csv
│       └── India_district_mappings.csv
├── tests/                      # Test suite
│   └── test_alethia.py        # Comprehensive tests (25,261 lines)
├── docs/                       # Sphinx documentation
├── notebooks/                  # Jupyter demo notebooks
│   ├── demo.ipynb            # Main demonstration
│   └── compare_models.ipynb   # Model comparison
├── pyproject.toml            # Modern Python packaging config
├── requirements_dev.txt      # Development dependencies
├── Makefile                  # Build automation
├── README.rst               # Project documentation
├── CONTRIBUTING.rst         # Contribution guidelines
└── .editorconfig           # Editor configuration
```

---

## Development Environment Setup

### Prerequisites

```bash
# Create conda environment
conda create -n alethia python=3.11 pip
conda activate alethia

# Clone repository
git clone https://github.com/saketkc/alethia.git
cd alethia

# Install package in development mode
pip install -e .
```

### Installation Options

**Minimal (core dependencies only):**
```bash
pip install -e .
# Includes: numpy, pandas, tqdm, psutil
```

**Recommended (best balance):**
```bash
pip install -e ".[recommended]"
# Includes: fastembed, rapidfuzz, numba, openai, google-generativeai
```

**Full (all features):**
```bash
pip install -e ".[full]"
# Includes all optional dependencies
```

**Development:**
```bash
pip install -e ".[dev]"
# Includes: pytest, black, ruff, mypy, pre-commit, twine, build
```

### Optional Dependency Groups

- `cpu`: FastEmbed, RapidFuzz, FAISS-CPU, scikit-learn, UMAP
- `gpu`: SentenceTransformers, PyTorch, FastEmbed
- `fuzzy`: RapidFuzz + Numba
- `cloud`: OpenAI + Google Generative AI
- `performance`: FAISS, FastEmbed, Numba
- `plot`: Matplotlib, Seaborn, Plotly, scikit-learn, UMAP
- `test`: Full test suite requirements
- `profiling`: Performance profiling tools
- `experimental`: ChromaDB

---

## Code Architecture & Design Patterns

### Key Design Principles

1. **Backend Abstraction**: Multiple embedding backends with automatic fallback
2. **Lazy Loading**: Optional dependencies loaded on-demand to minimize footprint
3. **Model Caching**: LRU cache for loaded models to improve performance
4. **API Integration**: Seamless support for cloud LLM APIs (OpenAI, Gemini)
5. **Modular Architecture**: Clear separation of concerns across modules
6. **Type Safety**: Comprehensive type hints with MyPy strict mode
7. **Resource Monitoring**: Built-in system and GPU usage tracking

### Dependency Availability Flags

The package uses availability flags to gracefully handle optional dependencies:

```python
# From alethia/__init__.py
SENTENCE_TRANSFORMERS_AVAILABLE  # SentenceTransformers + PyTorch
FASTEMBED_AVAILABLE              # FastEmbed
RAPIDFUZZ_AVAILABLE              # RapidFuzz
FAISS_AVAILABLE                  # FAISS-CPU
NUMBA_AVAILABLE                  # Numba
OPENAI_AVAILABLE                 # OpenAI API
GEMINI_AVAILABLE                 # Google Gemini API
```

These flags are checked at runtime, allowing the package to work with minimal dependencies.

---

## Key Modules & Components

### alethia/alethia.py (2,078 lines)
**The core matching engine - largest and most critical module.**

#### Primary Functions

**`alethia()`** - Main entry point
- Takes dirty entries and reference entries
- Returns DataFrame with predictions and confidence scores
- Configurable backend selection (auto, sentence-transformers, fastembed, openai, gemini, rapidfuzz)

**Matching Strategies:**
- `standard_matching()` - Embedding-based semantic matching (582+ lines)
- `optimized_batch_matching()` - Batch processing for efficiency (517+ lines)
- `run_openai_matching()` - OpenAI API integration (365+ lines)
- `run_gemini_matching()` - Google Gemini integration (440+ lines)
- `run_rapidfuzz_matching()` - Fuzzy string matching (654+ lines)

**Model Loading:**
- `load_sentence_transformer_model()` - Load SentenceTransformers with device selection (277+ lines)
- `load_fastembed_model()` - Load FastEmbed models (238+ lines)
- `get_best_available_backend()` - Auto-select best backend based on installed deps

**Utilities:**
- `check_optional_dependencies()` - Check and report dependency status
- `set_verbose()` - Configure logging verbosity

### alethia/embeddings.py (453 lines)
**Universal embedding generation supporting multiple backends.**

#### Key Functions

**`get_embeddings()`** - Universal embedding function
- Supports: SentenceTransformers, FastEmbed, OpenAI, Google Generative AI
- Parameters:
  - `texts`: List of strings to embed
  - `model`: Model name or loaded model object
  - `backend`: Auto-detected or specified
  - `show_progress`: Display progress bar
  - `batch_size`: Batch processing size
  - `normalize`: L2 normalization flag

**Internal Functions:**
- `_load_sentence_transformer_model()` - Model loading with caching
- `_load_fastembed_model()` - FastEmbed initialization
- `clear_model_cache()` / `list_cached_models()` - Cache management

### alethia/models.py (689 lines)
**MTEB dashboard integration and model recommendations.**

#### Key Functions

- `load_mteb_dashboard_data()` - Load MTEB benchmark data from package
- `classify_embedding_models()` - Categorize models by size/quality
- `create_recommendation_matrix()` - Build recommendation lookup table
- `get_model_recommendation()` - Suggest models by use case
- `filter_huggingface_only()` - Filter for HuggingFace-hosted models
- `print_model_classification_guide()` - Display model classifications

### alethia/fuzzy_match.py (497 lines)
**String similarity and fuzzy matching algorithms.**

#### Key Components

**`FuzzyLibraryManager`** - Manages available fuzzy libraries
- Supports: RapidFuzz (preferred), FuzzyWuzzy, Jellyfish
- Auto-detection of installed libraries
- Graceful fallback

**`robust_fuzzy_match()`** - Multi-algorithm fuzzy matcher
- Token-based matching
- Partial ratio matching
- Multiple similarity algorithms

**`alethia_fuzzy_baseline()`** - Baseline fuzzy matcher for benchmarking

### alethia/stats.py (280 lines)
**Dimensionality reduction and visualization.**

#### Key Functions

- `do_pca()` - Principal Component Analysis with explained variance
- `do_umap()` - UMAP dimensionality reduction
- `plot_embedding()` - 2D scatter plot with label repulsion
- `plot_embedding_df()` - Plot from DataFrame input

### alethia/utils.py (319 lines)
**System utilities and helper functions.**

#### Key Functions

- `get_system_usage()` - CPU, memory, disk usage
- `get_gpu_usage()` - GPU statistics (NVIDIA/AMD)
- `print_resource_usage()` - Display resource information
- `setup_matplotlib()` - Configure matplotlib defaults
- `get_client()` - Initialize API clients (OpenAI/Gemini)
- `prompt_fuzzy_match()` - LLM-based fuzzy matching

### alethia/similarity.py (26 lines)
**FAISS-based fast similarity search.**

**`FastSimilarityMatcher`** - FAISS wrapper class
- GPU/CPU support
- L2 normalization
- Efficient k-nearest neighbor search

---

## Development Workflows

### Common Makefile Targets

```bash
# Code Quality
make lint          # Run Ruff + MyPy type checking
make format        # Run Black + isort formatting

# Testing
make test          # Run pytest
make test-all      # Run tox (multiple Python versions)
make coverage      # Generate coverage report

# Build & Release
make clean         # Remove build artifacts
make dist          # Build source and wheel distributions
make install       # Install package locally
make release       # Package and upload to PyPI

# Documentation
make docs          # Build Sphinx documentation
make servedocs     # Watch and rebuild docs
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=alethia --cov-report=html

# Run specific test markers
pytest -m "not slow"              # Skip slow tests
pytest -m "not api"               # Skip API tests (require keys)
pytest -m "not gpu"               # Skip GPU tests
pytest -m "integration"           # Only integration tests

# Run specific test file
pytest tests/test_alethia.py

# Verbose output
pytest -v -s
```

### Test Markers (pyproject.toml:278-283)

- `slow`: Tests that take significant time
- `api`: Tests requiring API keys (OpenAI/Gemini)
- `gpu`: Tests requiring GPU hardware
- `integration`: End-to-end integration tests

---

## Code Style & Conventions

### Linting & Formatting (Strict Configuration)

**Ruff Configuration (pyproject.toml:184-209):**
- Target: Python 3.8+
- Line length: 88 characters
- Rules: pycodestyle, pyflakes, isort, flake8-bugbear, comprehensions, pyupgrade, naming
- Ignores:
  - E501 (line too long - handled by Black)
  - B008 (function calls in defaults)
  - C901 (complexity)
  - N803/N806 (API compatibility)

**Black Configuration (pyproject.toml:211-228):**
- Line length: 88 characters
- Target: Python 3.8+
- Excludes: .eggs, .git, .mypy_cache, .tox, .venv, build, dist

**MyPy Configuration (pyproject.toml:230-264) - STRICT MODE:**
- `disallow_untyped_defs = true` - All functions must have type hints
- `disallow_incomplete_defs = true`
- `check_untyped_defs = true`
- `disallow_untyped_decorators = true`
- `no_implicit_optional = true`
- `strict_equality = true`
- Exceptions: Tests allow untyped defs, third-party packages ignored

### Code Conventions

1. **Type Hints**: Required for all function signatures (enforced by MyPy)
2. **Docstrings**: Use Google-style docstrings with Args, Returns, Raises sections
3. **Logging**: Use module-level logger, respect `_VERBOSE_MODE` global
4. **Error Handling**: Graceful degradation for missing optional dependencies
5. **Progress Bars**: Use tqdm for long-running operations (respect `show_progress` parameter)
6. **Resource Cleanup**: Clear caches and close connections properly
7. **Imports**: Absolute imports preferred, organized by standard/third-party/local

### Naming Conventions

- **Functions**: `snake_case` (e.g., `get_embeddings()`)
- **Classes**: `PascalCase` (e.g., `FastSimilarityMatcher`)
- **Constants**: `UPPER_CASE` (e.g., `FASTEMBED_AVAILABLE`)
- **Private**: Leading underscore (e.g., `_load_sentence_transformer_model()`)
- **Modules**: `snake_case` (e.g., `fuzzy_match.py`)

---

## Testing Strategy

### Test Structure

**Main Test File**: `tests/test_alethia.py` (25,261 lines)

### Test Organization

1. **Fixtures**: Sample data, mock models, configuration
2. **Dependency Tests**: Check optional dependencies
3. **Backend Tests**: Test each matching backend
4. **Integration Tests**: End-to-end workflows
5. **Mock Tests**: API calls mocked with pytest-mock
6. **Edge Cases**: Empty inputs, missing data, errors

### Running Tests with Different Configurations

```bash
# Quick test (no slow/API/GPU)
pytest -m "not slow and not api and not gpu"

# Full test suite
pytest

# With coverage
pytest --cov=alethia --cov-report=html --cov-report=term

# Specific backend
pytest -k "test_fastembed"
```

### Coverage Configuration (pyproject.toml:285-303)

- Source: `alethia` package
- Omit: `*/tests/*`, `*/test_*`
- Exclude: Abstract methods, debug code, `if __name__ == "__main__"`, ImportError handling

---

## Important Notes for AI Assistants

### When Making Changes

1. **Always Run Tests**: After any code change, run relevant tests
   ```bash
   make lint && make test
   ```

2. **Type Hints Required**: All new functions must have complete type annotations
   - MyPy runs in strict mode - will fail CI without proper types
   - Use `typing` module: `List`, `Dict`, `Optional`, `Union`, etc.

3. **Backward Compatibility**: This is a library - breaking changes require version bumps
   - Check if changes affect public API (anything in `__all__`)
   - Consider deprecation warnings for removed features

4. **Optional Dependencies**: Always check availability before using
   ```python
   if FASTEMBED_AVAILABLE:
       from fastembed import TextEmbedding
   else:
       # Provide fallback or raise informative error
   ```

5. **Resource Management**:
   - Large models are cached - be mindful of memory
   - Use context managers for file operations
   - Clear GPU memory when appropriate

6. **Documentation**: Update docstrings and README.rst when adding features
   - Include type hints in docstrings
   - Provide code examples in docstrings
   - Update README.rst with new functionality

### Critical Files - Handle with Care

1. **alethia/alethia.py**: Core matching logic - test thoroughly after changes
2. **alethia/__init__.py**: Public API - changes here affect all users
3. **pyproject.toml**: Package metadata and dependencies - verify after edits
4. **tests/test_alethia.py**: Comprehensive test suite - keep coverage high

### Common Pitfalls to Avoid

1. **Don't assume dependencies exist**: Always check availability flags
2. **Don't break type safety**: MyPy strict mode will fail builds
3. **Don't skip tests**: Especially for core matching functions
4. **Don't ignore warnings**: They often indicate real issues
5. **Don't commit without formatting**: Run `make format` before committing
6. **Don't forget MANIFEST.in**: When adding new data files to `alethia/data/`

### Performance Considerations

1. **Model Caching**: Models are cached in memory - reuse when possible
2. **Batch Processing**: Use batch operations for large datasets
3. **GPU Acceleration**: Automatically used when available (SentenceTransformers)
4. **FAISS**: Preferred for large-scale similarity search
5. **Numba**: JIT compilation for performance-critical fuzzy matching

### API Design Philosophy

1. **Sensible Defaults**: Functions should work out-of-the-box
2. **Automatic Fallback**: If a backend isn't available, try alternatives
3. **Clear Error Messages**: Tell users exactly what's missing and how to install
4. **Progress Visibility**: Show progress for long operations (with `show_progress` flag)
5. **Flexibility**: Support multiple backends, models, and configurations

---

## Dependencies & Version Management

### Core Dependencies (Minimal Install)

Always required:
- `numpy >= 1.21.0`
- `pandas >= 1.3.0`
- `tqdm >= 4.60.0`
- `psutil >= 5.8.0`

### Major Optional Dependencies

**Embedding Backends:**
- `sentence-transformers >= 3.0.0` (GPU/CPU, largest models)
- `fastembed >= 0.6.1` (CPU-optimized, faster startup)
- `openai >= 1.0.0` (OpenAI API)
- `google-generativeai >= 0.3.0` (Gemini API)

**Matching & Performance:**
- `rapidfuzz >= 3.0.0` (Fuzzy string matching)
- `faiss-cpu >= 1.7.0` (Fast similarity search)
- `numba >= 0.56.0` (JIT compilation)

**Visualization:**
- `matplotlib >= 3.5.0`
- `seaborn >= 0.11.0`
- `scikit-learn >= 1.0.0` (PCA)
- `umap-learn >= 0.5.0` (UMAP)
- `plotly >= 5.0.0` (Interactive plots)

**Development:**
- `pytest >= 7.0.0` (Testing framework)
- `black >= 22.0.0` (Code formatter)
- `ruff >= 0.1.0` (Linter)
- `mypy >= 1.0.0` (Type checker)
- `pre-commit >= 3.0.0` (Git hooks)

### Adding New Dependencies

1. Add to appropriate section in `pyproject.toml` under `[project.optional-dependencies]`
2. Update availability checks in `alethia/alethia.py:check_optional_dependencies()`
3. Add import guards throughout codebase
4. Update MyPy overrides if needed (pyproject.toml:252-263)
5. Update documentation (README.rst)
6. Add tests with appropriate markers

---

## Git Workflow

### Branch Strategy

- **Main Branch**: `main` (or `master`) - production-ready code
- **Feature Branches**: `feature/description` or `claude/session-id`
- **Bug Fixes**: `bugfix/description`

### Commit Message Style (from recent history)

Looking at recent commits, the project uses conventional commits:
- "Update X" for updates
- "Add functionality for X" for new features
- "Fix X" for bug fixes
- "Merge pull request #N from branch" for merges
- "Bump X from Y to Z" for dependency updates

### Pull Request Guidelines (from CONTRIBUTING.rst)

1. Include tests for new functionality
2. Update documentation (docstrings + README.rst)
3. Ensure tests pass for Python 3.8-3.13
4. Run linting and formatting:
   ```bash
   make lint
   make format
   ```
5. Add entry to HISTORY.rst

### Release Process (from CONTRIBUTING.rst)

```bash
# Update version
bump2version patch  # or minor, or major

# Push changes and tags
git push
git push --tags

# Build and upload to PyPI
make dist
make release
```

---

## Entry Points & CLI

### Command-Line Interface

```bash
# Main CLI entry point (currently minimal)
alethia [options]
```

Defined in `pyproject.toml:162-163`:
```toml
[project.scripts]
alethia = "alethia.cli:main"
```

Implementation: `alethia/cli.py` (20 lines - basic stub)

### Python API Entry Points

**Primary Function:**
```python
from alethia import alethia

# Basic usage
results = alethia(
    dirty_entries=["New Yrok", "Los Angelos"],
    reference_entries=["New York", "Los Angeles"],
    backend="auto",  # or: fastembed, sentence-transformers, openai, gemini, rapidfuzz
    model="default",
    show_progress=True
)
```

**Embedding Generation:**
```python
from alethia import get_embeddings, load_sentence_transformer_model

model = load_sentence_transformer_model("Salesforce/SFR-Embedding-Mistral")
embeddings = get_embeddings(texts=["entity1", "entity2"], model=model)
```

**Visualization:**
```python
from alethia import do_pca, do_umap, plot_embedding

pca, exp_var = do_pca(embeddings, return_expl_var=True)
plot_embedding(pca, labels=entities, dims=[1, 2], explained_var=exp_var)
```

---

## Quick Reference Commands

```bash
# Setup
conda create -n alethia python=3.11 pip
conda activate alethia
pip install -e ".[dev,test]"

# Development
make format                    # Format code
make lint                      # Check linting
make test                      # Run tests
make coverage                  # Generate coverage report

# Documentation
make docs                      # Build docs
make servedocs                 # Live docs server

# Build
make clean                     # Clean artifacts
make dist                      # Build distributions

# Type Checking
mypy alethia                   # Run type checker

# Specific Tests
pytest -m "not slow"           # Skip slow tests
pytest -k "test_fastembed"     # Run specific tests
pytest --cov=alethia           # With coverage
```

---

## Resources

- **Repository**: https://github.com/saketkc/alethia
- **Issues**: https://github.com/saketkc/alethia/issues
- **PyPI**: https://pypi.org/project/alethia/
- **Documentation**: https://github.com/saketkc/alethia#readme
- **Changelog**: https://github.com/saketkc/alethia/blob/master/CHANGELOG.md

---

## Recent Development Activity

Recent commits focus on:
- Formatting updates
- Dependency updates (pip 23.3 → 25.2)
- Prompt-based fuzzy matching features
- MTEB dashboard data updates
- PCA visualization fixes
- DataFrame-based plotting

**Last Updated**: 2025-11-19
**Documentation Version**: 1.0
