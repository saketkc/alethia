#!/usr/bin/env python
"""
Example: Model Selection for Optimal Embedding Performance

This example demonstrates how to use Alethia's model selection feature
to find the best embedding model for your specific dataset.

The model selection process:
1. Evaluates multiple candidate models on your data
2. Computes metrics like accuracy, confidence, and performance
3. Recommends the best model based on your chosen metric
"""

import alethia
from alethia import select_best_model, ModelEvaluator, get_recommended_models_for_evaluation


def example_basic_model_selection():
    """Basic example: Compare two models and select the best"""
    print("=" * 70)
    print("EXAMPLE 1: Basic Model Selection")
    print("=" * 70)

    # Sample data: Messy city names that need to be standardized
    dirty_entries = [
        "NY", "LA", "Chiacgo", "Houston City", "San Fran",
        "New Yrok", "Los Angles", "Chitown", "H-Town", "SF"
    ]

    reference_entries = [
        "New York", "Los Angeles", "Chicago", "Houston", "San Francisco"
    ]

    # Truth labels: What each dirty entry should match to
    truth_labels = [
        "New York", "Los Angeles", "Chicago", "Houston", "San Francisco",
        "New York", "Los Angeles", "Chicago", "Houston", "San Francisco"
    ]

    # Define candidate models to evaluate
    candidate_models = [
        "all-MiniLM-L6-v2",  # Fast, lightweight
        "all-mpnet-base-v2",  # Balanced quality/speed
    ]

    print(f"\nEvaluating {len(candidate_models)} models on {len(dirty_entries)} entries...")
    print(f"Models: {', '.join(candidate_models)}\n")

    # Select the best model based on top-1 accuracy
    best_model, model_type, comparison_df = select_best_model(
        dirty_entries=dirty_entries,
        reference_entries=reference_entries,
        truth_labels=truth_labels,
        candidate_models=candidate_models,
        metric="top1_accuracy",
        threshold=0.0,
        verbose=True
    )

    print(f"\n{'=' * 70}")
    print(f"RECOMMENDATION: Use {best_model} ({model_type})")
    print(f"{'=' * 70}")

    return best_model, comparison_df


def example_advanced_model_selection():
    """Advanced example: Use ModelEvaluator for more control"""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Advanced Model Selection with ModelEvaluator")
    print("=" * 70)

    # Real-world example: Product name standardization
    dirty_entries = [
        "iPhone 15 Pro",
        "iPhone15Pro",
        "iphone 15 pro",
        "I-Phone 15 Pro",
        "Galaxy S24",
        "Samsung Galaxy S24",
        "Galaxy s24",
        "S24 Samsung"
    ]

    reference_entries = [
        "Apple iPhone 15 Pro",
        "Samsung Galaxy S24"
    ]

    truth_labels = [
        "Apple iPhone 15 Pro",
        "Apple iPhone 15 Pro",
        "Apple iPhone 15 Pro",
        "Apple iPhone 15 Pro",
        "Samsung Galaxy S24",
        "Samsung Galaxy S24",
        "Samsung Galaxy S24",
        "Samsung Galaxy S24"
    ]

    # Create evaluator
    evaluator = ModelEvaluator(
        dirty_entries=dirty_entries,
        reference_entries=reference_entries,
        truth_labels=truth_labels,
        verbose=True
    )

    # Get recommended models for general purpose use
    models = get_recommended_models_for_evaluation(use_case="general_purpose")
    print(f"\nUsing recommended models for general_purpose use case")
    print(f"Models: {[m[0] for m in models]}")

    # Evaluate all models
    results = evaluator.evaluate_models(models=models)

    print(f"\nEvaluated {len(results)} models")

    # Select best based on different metrics
    for metric in ["top1_accuracy", "mean_confidence", "total_time"]:
        best_result, comparison_df = evaluator.select_best_model(
            models=models,
            metric=metric
        )
        print(f"\nBest model by {metric}: {best_result.model_name}")
        print(f"  - Top-1 Accuracy: {best_result.top1_accuracy:.2%}" if best_result.top1_accuracy else "")
        print(f"  - Mean Confidence: {best_result.mean_confidence:.4f}" if best_result.mean_confidence else "")
        print(f"  - Total Time: {best_result.total_time:.2f}s" if best_result.total_time else "")


def example_use_case_presets():
    """Example: Using predefined model lists for different use cases"""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Predefined Model Lists for Different Use Cases")
    print("=" * 70)

    # Sample data
    dirty_entries = ["NY", "LA", "SF"]
    reference_entries = ["New York", "Los Angeles", "San Francisco"]
    truth_labels = ["New York", "Los Angeles", "San Francisco"]

    use_cases = ["speed_critical", "general_purpose", "maximum_quality"]

    for use_case in use_cases:
        print(f"\n{'-' * 70}")
        print(f"Use Case: {use_case}")
        print(f"{'-' * 70}")

        models = get_recommended_models_for_evaluation(use_case=use_case)
        print(f"Recommended models: {[m[0] for m in models]}")

        # For brevity, just show which models would be evaluated
        # In practice, you'd call select_best_model here
        print(f"Would evaluate {len(models)} models")


def example_without_truth_labels():
    """Example: Model evaluation without truth labels (confidence-based)"""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Model Selection Without Truth Labels")
    print("=" * 70)

    dirty_entries = ["NY", "LA", "Chiacgo", "Houston City", "San Fran"]
    reference_entries = ["New York", "Los Angeles", "Chicago", "Houston", "San Francisco"]

    # No truth labels provided
    candidate_models = ["all-MiniLM-L6-v2", "all-mpnet-base-v2"]

    print("\nWhen truth labels are unavailable, you can still select models")
    print("based on confidence metrics, processing time, or memory usage.\n")

    # Select based on mean confidence (higher is better)
    best_model, model_type, comparison_df = select_best_model(
        dirty_entries=dirty_entries,
        reference_entries=reference_entries,
        truth_labels=None,  # No truth labels
        candidate_models=candidate_models,
        metric="mean_confidence",  # Use confidence instead of accuracy
        verbose=True
    )

    print(f"\n{'=' * 70}")
    print(f"RECOMMENDATION (based on confidence): {best_model}")
    print(f"{'=' * 70}")

    print("\nNote: Without truth labels, you cannot compute accuracy metrics.")
    print("Consider using a small labeled validation set for better model selection.")


def example_custom_evaluation():
    """Example: Evaluate a single model and inspect detailed results"""
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Detailed Single Model Evaluation")
    print("=" * 70)

    dirty_entries = ["NY", "LA", "Chiacgo", "Houston City", "San Fran"]
    reference_entries = ["New York", "Los Angeles", "Chicago", "Houston", "San Francisco"]
    truth_labels = ["New York", "Los Angeles", "Chicago", "Houston", "San Francisco"]

    evaluator = ModelEvaluator(
        dirty_entries=dirty_entries,
        reference_entries=reference_entries,
        truth_labels=truth_labels,
        verbose=False
    )

    # Evaluate a single model
    result = evaluator.evaluate_model(
        model_name="all-mpnet-base-v2",
        model_type="sentence_transformer",
        threshold=0.0
    )

    # Inspect detailed results
    print("\nDetailed Evaluation Results:")
    print(f"  Model: {result.model_name}")
    print(f"  Success: {result.success}")

    if result.success:
        print(f"\nAccuracy Metrics:")
        print(f"  - Top-1 Accuracy: {result.top1_accuracy:.2%}" if result.top1_accuracy else "  - Top-1 Accuracy: N/A")
        print(f"  - MRR: {result.mean_reciprocal_rank:.4f}" if result.mean_reciprocal_rank else "  - MRR: N/A")
        print(f"  - F1 Score: {result.f1_score:.4f}" if result.f1_score else "  - F1 Score: N/A")

        print(f"\nConfidence Metrics:")
        print(f"  - Mean Confidence: {result.mean_confidence:.4f}" if result.mean_confidence else "  - Mean: N/A")
        print(f"  - Median Confidence: {result.median_confidence:.4f}" if result.median_confidence else "  - Median: N/A")
        print(f"  - Std Confidence: {result.std_confidence:.4f}" if result.std_confidence else "  - Std: N/A")
        print(f"  - Confidence Gap: {result.confidence_gap:.4f}" if result.confidence_gap else "  - Gap: N/A")

        print(f"\nPerformance Metrics:")
        print(f"  - Total Time: {result.total_time:.2f}s" if result.total_time else "  - Total Time: N/A")
        print(f"  - Embedding Time: {result.embedding_time:.2f}s" if result.embedding_time else "  - Embedding Time: N/A")
        print(f"  - Matching Time: {result.matching_time:.2f}s" if result.matching_time else "  - Matching Time: N/A")
        print(f"  - Memory Usage: {result.memory_usage_mb:.1f} MB" if result.memory_usage_mb else "  - Memory: N/A")

        # Show predictions
        if result.predictions is not None:
            print("\nPredictions:")
            print(result.predictions[["given_entity", "alethia_prediction", "alethia_score"]])


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("ALETHIA MODEL SELECTION EXAMPLES")
    print("=" * 70)
    print("\nThese examples demonstrate how to select the best embedding model")
    print("for your specific dataset using data-driven evaluation.\n")

    # Run examples
    try:
        # Example 1: Basic model selection
        best_model, comparison_df = example_basic_model_selection()

        # Example 2: Advanced with ModelEvaluator
        # example_advanced_model_selection()

        # Example 3: Use case presets
        example_use_case_presets()

        # Example 4: Without truth labels
        # example_without_truth_labels()

        # Example 5: Detailed single model evaluation
        example_custom_evaluation()

        print("\n" + "=" * 70)
        print("EXAMPLES COMPLETE")
        print("=" * 70)
        print("\nKey Takeaways:")
        print("1. Use select_best_model() for quick model comparison")
        print("2. Use ModelEvaluator for more control and advanced usage")
        print("3. Provide truth labels when possible for accuracy metrics")
        print("4. Use confidence metrics when truth labels unavailable")
        print("5. Consider different metrics based on your priorities:")
        print("   - top1_accuracy: Best overall correctness")
        print("   - mean_confidence: Most confident predictions")
        print("   - total_time: Fastest processing")
        print("   - memory_usage_mb: Lowest resource usage")

    except Exception as e:
        print(f"\nError running examples: {e}")
        import traceback
        traceback.print_exc()
