# Model Selection Guide

## Overview

Alethia's model selection feature helps you choose the best embedding model for your specific dataset through data-driven evaluation. Instead of relying solely on generic benchmarks, it evaluates models on your actual data and recommends the best one based on multiple metrics.

## Why Model Selection Matters

Different embedding models have different strengths:
- Some are optimized for speed (lightweight models)
- Some prioritize accuracy (larger, more complex models)
- Some excel at specific domains (multilingual, code, etc.)

The "best" model depends on:
1. **Your specific data** - Model performance varies by domain and language
2. **Your requirements** - Accuracy vs. speed vs. resource constraints
3. **Your evaluation criteria** - What metrics matter most to you

## Quick Start

### Basic Usage

```python
from alethia import select_best_model

# Your data
dirty_entries = ["NY", "LA", "Chiacgo"]
reference_entries = ["New York", "Los Angeles", "Chicago"]
truth_labels = ["New York", "Los Angeles", "Chicago"]

# Compare models
best_model, model_type, comparison_df = select_best_model(
    dirty_entries=dirty_entries,
    reference_entries=reference_entries,
    truth_labels=truth_labels,
    candidate_models=[
        "all-MiniLM-L6-v2",
        "all-mpnet-base-v2"
    ],
    metric="top1_accuracy"
)

print(f"Best model: {best_model}")
print(comparison_df)
```

### CLI Usage

```bash
# Create input files
echo -e "NY\nLA\nChiacgo" > dirty.txt
echo -e "New York\nLos Angeles\nChicago" > reference.txt
echo -e "New York\nLos Angeles\nChicago" > truth.txt

# Run model selection
alethia select-model \
    --dirty dirty.txt \
    --reference reference.txt \
    --truth truth.txt \
    --model all-MiniLM-L6-v2 \
    --model all-mpnet-base-v2 \
    --metric top1_accuracy \
    --output results.csv
```

## Core Concepts

### 1. Input Data

**Dirty Entries** (`dirty_entries`)
- The messy/incorrect entries you want to correct
- Example: `["NY", "LA", "Chiacgo"]`

**Reference Entries** (`reference_entries`)
- The clean/standardized reference entries
- Example: `["New York", "Los Angeles", "Chicago"]`

**Truth Labels** (`truth_labels`) - *Optional but recommended*
- Ground truth for each dirty entry
- Must match length of dirty_entries
- Each label should be one of the reference_entries
- Example: `["New York", "Los Angeles", "Chicago"]`

### 2. Evaluation Metrics

#### Accuracy Metrics (require truth labels)

**Top-1 Accuracy**
- Percentage where the best match is correct
- Most important metric for most use cases
- Range: 0.0 to 1.0 (higher is better)

**Mean Reciprocal Rank (MRR)**
- Quality of ranking (1/rank of correct answer)
- Useful when considering top-k results
- Range: 0.0 to 1.0 (higher is better)

**F1 Score**
- Harmonic mean of precision and recall
- Balanced metric for classification quality
- Range: 0.0 to 1.0 (higher is better)

#### Confidence Metrics (always available)

**Mean Confidence**
- Average similarity score across all predictions
- Indicates model's overall confidence
- Range: 0.0 to 1.0 (higher is better)

**Median Confidence**
- Median similarity score
- Less affected by outliers than mean

**Confidence Gap**
- Difference between correct and incorrect prediction scores
- Measures how well model distinguishes right from wrong
- Larger gap = better discrimination (higher is better)

#### Embedding Quality Metrics (require truth labels)

**Silhouette Score**
- How well embeddings cluster by entity
- Range: -1 to 1 (higher is better)
- Requires scikit-learn

**Davies-Bouldin Index**
- Ratio of within-cluster to between-cluster distances
- Lower values indicate better separation (lower is better)

**Calinski-Harabasz Score**
- Variance ratio criterion
- Higher values indicate better-defined clusters (higher is better)

**Intra-cluster Cohesion**
- Mean similarity within same entity clusters
- Higher values indicate tighter clusters (higher is better)

**Inter-cluster Separation**
- Mean dissimilarity between different entities
- Higher values indicate better separation (higher is better)

#### Performance Metrics

**Total Time**
- End-to-end processing time (seconds)
- Lower is better for speed-critical applications

**Embedding Time**
- Time spent generating embeddings (seconds)

**Matching Time**
- Time spent on similarity computation and matching (seconds)

**Memory Usage**
- Peak memory consumption (MB)
- Lower is better for resource-constrained environments

## Advanced Usage

### Using ModelEvaluator for More Control

```python
from alethia import ModelEvaluator

# Create evaluator
evaluator = ModelEvaluator(
    dirty_entries=dirty_entries,
    reference_entries=reference_entries,
    truth_labels=truth_labels,
    verbose=True
)

# Evaluate individual model
result = evaluator.evaluate_model(
    model_name="all-mpnet-base-v2",
    model_type="sentence_transformer"
)

print(f"Accuracy: {result.top1_accuracy}")
print(f"Confidence: {result.mean_confidence}")
print(f"Time: {result.total_time}s")

# Evaluate multiple models
results = evaluator.evaluate_models([
    "all-MiniLM-L6-v2",
    "all-mpnet-base-v2",
    ("text-embedding-3-small", "openai")
])

# Select best by different metrics
for metric in ["top1_accuracy", "total_time", "mean_confidence"]:
    best, comparison = evaluator.select_best_model(
        models=[...],
        metric=metric
    )
    print(f"Best by {metric}: {best.model_name}")
```

### Using Predefined Model Lists

Alethia provides curated model lists for different use cases:

```python
from alethia import get_recommended_models_for_evaluation

# Speed-critical applications
speed_models = get_recommended_models_for_evaluation("speed_critical")

# General purpose (balanced quality/speed)
general_models = get_recommended_models_for_evaluation("general_purpose")

# Maximum quality (accuracy over speed)
quality_models = get_recommended_models_for_evaluation("maximum_quality")

# Comprehensive evaluation
all_models = get_recommended_models_for_evaluation("all")

# Include API models (OpenAI, Gemini)
api_models = get_recommended_models_for_evaluation(
    "general_purpose",
    include_api_models=True
)

# Use in selection
best_model, _, _ = select_best_model(
    dirty_entries=dirty_entries,
    reference_entries=reference_entries,
    truth_labels=truth_labels,
    candidate_models=general_models,
    metric="top1_accuracy"
)
```

### Evaluation Without Truth Labels

When truth labels aren't available, you can still compare models using confidence and performance metrics:

```python
best_model, model_type, comparison_df = select_best_model(
    dirty_entries=dirty_entries,
    reference_entries=reference_entries,
    truth_labels=None,  # No truth labels
    candidate_models=["all-MiniLM-L6-v2", "all-mpnet-base-v2"],
    metric="mean_confidence",  # Use confidence instead of accuracy
    verbose=True
)
```

**Note:** Without truth labels, accuracy metrics won't be available. Consider creating a small labeled validation set for better model selection.

## Choosing the Right Metric

### For Most Use Cases: `top1_accuracy`
- Best overall measure of correctness
- Directly answers "which model gets the most predictions right?"
- Requires truth labels

### For Speed-Critical Applications: `total_time`
- Prioritizes fast processing
- Important for real-time or large-scale applications
- Lower is better

### For Confidence-Based Selection: `mean_confidence`
- Useful when truth labels unavailable
- Models with higher confidence may generalize better
- Can be misleading if model is overconfident

### For Balanced Evaluation: `f1_score`
- Considers both precision and recall
- Good for imbalanced datasets
- Requires truth labels

### For Resource-Constrained Environments: `memory_usage_mb`
- Minimizes memory footprint
- Important for edge devices or limited RAM
- Lower is better

## Best Practices

### 1. Always Provide Truth Labels When Possible
Truth labels enable accuracy metrics, which are the most reliable indicators of model performance.

### 2. Use Representative Data
Evaluate on data that represents your actual use case:
- Similar domain (cities, products, people, etc.)
- Similar noise patterns (typos, abbreviations, etc.)
- Sufficient size (at least 50-100 examples)

### 3. Consider Multiple Metrics
Don't optimize for a single metric. Look at:
- Primary metric (e.g., top1_accuracy)
- Secondary metrics (e.g., mean_confidence, total_time)
- Trade-offs (accuracy vs. speed)

### 4. Validate on Unseen Data
If possible, evaluate on a separate validation set to ensure generalization.

### 5. Monitor Confidence Gap
A large confidence gap (>0.1) indicates the model can distinguish correct from incorrect predictions, which is valuable for:
- Setting thresholds
- Flagging uncertain predictions
- Understanding model behavior

### 6. Start with Predefined Model Lists
Use `get_recommended_models_for_evaluation()` for sensible defaults instead of random model selection.

## Example Workflows

### Workflow 1: Finding the Best Model for City Name Standardization

```python
from alethia import select_best_model

# Your messy city names
dirty = ["NYC", "LA", "Chi-town", "San Fran", "Philly"]
reference = ["New York City", "Los Angeles", "Chicago", "San Francisco", "Philadelphia"]
truth = ["New York City", "Los Angeles", "Chicago", "San Francisco", "Philadelphia"]

# Compare models
best_model, _, comparison = select_best_model(
    dirty_entries=dirty,
    reference_entries=reference,
    truth_labels=truth,
    candidate_models=[
        "all-MiniLM-L6-v2",      # Fast
        "all-mpnet-base-v2",      # Balanced
        "multi-qa-mpnet-base-dot-v1"  # Quality
    ],
    metric="top1_accuracy",
    verbose=True
)

# Inspect results
print(comparison[["model_name", "top1_accuracy", "mean_confidence", "total_time"]])

# Use best model for production
from alethia import alethia

results = alethia(
    dirty_entries=your_production_data,
    reference_entries=reference,
    model=best_model,
    model_type="sentence_transformer"
)
```

### Workflow 2: Balancing Accuracy and Speed

```python
from alethia import ModelEvaluator, get_recommended_models_for_evaluation

evaluator = ModelEvaluator(dirty, reference, truth, verbose=True)

# Get balanced models
models = get_recommended_models_for_evaluation("general_purpose")

# Evaluate all
results = evaluator.evaluate_models(models)

# Find models that meet requirements
comparison = pd.DataFrame([r.to_dict() for r in results])

# Filter: accuracy > 90% and time < 2 seconds
candidates = comparison[
    (comparison["top1_accuracy"] > 0.90) &
    (comparison["total_time"] < 2.0)
].sort_values("top1_accuracy", ascending=False)

if not candidates.empty:
    best = candidates.iloc[0]
    print(f"Best model meeting requirements: {best['model_name']}")
    print(f"  Accuracy: {best['top1_accuracy']:.2%}")
    print(f"  Time: {best['total_time']:.2f}s")
else:
    print("No model meets requirements. Consider relaxing constraints.")
```

### Workflow 3: Evaluating API Models vs. Local Models

```python
from alethia import select_best_model

# Include both local and API models
models = [
    # Local models
    "all-MiniLM-L6-v2",
    "all-mpnet-base-v2",
    # API models
    ("text-embedding-3-small", "openai"),
    ("text-embedding-ada-002", "openai"),
]

# Note: Ensure OPENAI_API_KEY is set
import os
os.environ["OPENAI_API_KEY"] = "your-key-here"

best_model, model_type, comparison = select_best_model(
    dirty_entries=dirty,
    reference_entries=reference,
    truth_labels=truth,
    candidate_models=models,
    metric="top1_accuracy"
)

# Compare costs
print("\nLocal vs. API Trade-offs:")
print(comparison[["model_name", "model_type", "top1_accuracy", "total_time"]])
```

## Interpreting Results

### Example Output

```
Evaluating 3 models...
============================================================

Evaluating model: all-MiniLM-L6-v2 (sentence_transformer)
  Model: all-MiniLM-L6-v2
  ✓ Top-1 Accuracy: 92.00%
  ✓ MRR: 0.9200
  ✓ F1 Score: 0.9180
  ✓ Mean Confidence: 0.8532
  ✓ Confidence Gap: 0.1245
  ✓ Total Time: 0.45s
  ✓ Memory: 245.3 MB

Evaluating model: all-mpnet-base-v2 (sentence_transformer)
  Model: all-mpnet-base-v2
  ✓ Top-1 Accuracy: 96.00%
  ✓ MRR: 0.9600
  ✓ F1 Score: 0.9584
  ✓ Mean Confidence: 0.8912
  ✓ Confidence Gap: 0.1534
  ✓ Total Time: 0.68s
  ✓ Memory: 418.7 MB

============================================================
BEST MODEL
============================================================
  Model: all-mpnet-base-v2
  ✓ Top-1 Accuracy: 96.00%
  ✓ MRR: 0.9600
  ✓ F1 Score: 0.9584
  ✓ Mean Confidence: 0.8912
  ✓ Confidence Gap: 0.1534
  ✓ Total Time: 0.68s
  ✓ Memory: 418.7 MB
```

### What This Tells You

1. **all-mpnet-base-v2 is more accurate** (96% vs 92%)
2. **all-mpnet-base-v2 is more confident** (0.89 vs 0.85)
3. **all-mpnet-base-v2 has better discrimination** (0.15 gap vs 0.12)
4. **Trade-off:** all-mpnet-base-v2 is slower (0.68s vs 0.45s) and uses more memory (419MB vs 245MB)

### Decision

- Choose **all-mpnet-base-v2** if accuracy is priority
- Choose **all-MiniLM-L6-v2** if speed/resources are critical and 92% accuracy is acceptable

## Troubleshooting

### Issue: All models fail to evaluate

**Possible causes:**
- Missing dependencies (sentence-transformers, torch)
- Invalid model names
- Network issues (for API models)

**Solution:**
```python
from alethia.alethia import check_optional_dependencies
deps = check_optional_dependencies(verbose=True)
print(deps)
```

### Issue: Low accuracy across all models

**Possible causes:**
- Data mismatch (dirty/truth labels don't align)
- Insufficient reference entries
- Domain-specific terminology not in model vocabulary

**Solutions:**
- Verify truth labels match reference entries
- Add more reference entries to cover variations
- Try domain-specific models
- Consider fine-tuning

### Issue: High variance in results

**Possible causes:**
- Small evaluation set
- Highly variable data

**Solutions:**
- Use larger evaluation set (100+ examples)
- Run multiple evaluations and average
- Check for outliers in your data

### Issue: Out of memory errors

**Possible causes:**
- Large models on limited RAM
- Large batch sizes

**Solutions:**
```python
# Force CPU usage (reduces memory)
result = evaluator.evaluate_model(
    model_name="large-model",
    force_cpu=True
)

# Reduce batch size (if supported in future versions)
```

## API Reference

See the [API documentation](api.md) for detailed function signatures and parameters.

## FAQ

**Q: How many models should I evaluate?**
A: Start with 2-3 models from different categories (fast, balanced, quality). Expand if needed.

**Q: How much data do I need for reliable evaluation?**
A: Minimum 50 examples, ideally 100-200 for robust results.

**Q: Can I use this for languages other than English?**
A: Yes, use multilingual models like `paraphrase-multilingual-mpnet-base-v2`.

**Q: Should I use API models or local models?**
A: Local models: No API costs, privacy, offline use. API models: No local resources, potentially better quality, requires internet.

**Q: How do I handle very large datasets?**
A: Evaluate on a representative sample (e.g., 1000 random examples) to keep evaluation fast.

**Q: Can I evaluate custom/fine-tuned models?**
A: Yes, as long as they're compatible with SentenceTransformers or supported APIs.

## Next Steps

1. Try the [example script](../examples/model_selection_example.py)
2. Read the [API documentation](api.md)
3. Check out [advanced examples](../notebooks/) for more use cases
4. Join the discussion on [GitHub](https://github.com/saketlab/alethia)

## Contributing

Found a bug or have a feature request? Please open an issue on [GitHub](https://github.com/saketlab/alethia/issues).
