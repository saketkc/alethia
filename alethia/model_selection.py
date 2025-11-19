"""
Model Selection and Evaluation for Alethia

This module provides tools to evaluate and select the best embedding model
for a given dataset based on actual performance metrics rather than generic benchmarks.

The evaluation process:
1. Takes user's data (dirty entries, reference entries, truth labels)
2. Tests each candidate model
3. Computes multiple metrics (accuracy, embedding quality, performance)
4. Ranks models and provides recommendations
"""

import time
import warnings
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import pandas as pd
from dataclasses import dataclass, field


@dataclass
class ModelEvaluationResult:
    """Results from evaluating a single model."""

    model_name: str
    model_type: str

    # Accuracy metrics (require truth labels)
    top1_accuracy: Optional[float] = None
    top3_accuracy: Optional[float] = None
    top5_accuracy: Optional[float] = None
    mean_reciprocal_rank: Optional[float] = None
    f1_score: Optional[float] = None

    # Embedding quality metrics
    silhouette_score: Optional[float] = None
    davies_bouldin_index: Optional[float] = None
    calinski_harabasz_score: Optional[float] = None
    intra_cluster_cohesion: Optional[float] = None
    inter_cluster_separation: Optional[float] = None

    # Confidence metrics
    mean_confidence: Optional[float] = None
    median_confidence: Optional[float] = None
    std_confidence: Optional[float] = None
    confidence_gap: Optional[float] = None  # correct - incorrect scores

    # Performance metrics
    embedding_time: Optional[float] = None
    matching_time: Optional[float] = None
    total_time: Optional[float] = None
    memory_usage_mb: Optional[float] = None

    # Additional info
    predictions: Optional[pd.DataFrame] = None
    error_details: Optional[str] = None
    success: bool = True

    def to_dict(self, include_predictions: bool = False) -> Dict[str, Any]:
        """Convert to dictionary for easy display."""
        result = {
            'model_name': self.model_name,
            'model_type': self.model_type,
            'top1_accuracy': self.top1_accuracy,
            'top3_accuracy': self.top3_accuracy,
            'top5_accuracy': self.top5_accuracy,
            'mrr': self.mean_reciprocal_rank,
            'f1_score': self.f1_score,
            'silhouette_score': self.silhouette_score,
            'davies_bouldin_index': self.davies_bouldin_index,
            'calinski_harabasz_score': self.calinski_harabasz_score,
            'intra_cluster_cohesion': self.intra_cluster_cohesion,
            'inter_cluster_separation': self.inter_cluster_separation,
            'mean_confidence': self.mean_confidence,
            'median_confidence': self.median_confidence,
            'std_confidence': self.std_confidence,
            'confidence_gap': self.confidence_gap,
            'embedding_time': self.embedding_time,
            'matching_time': self.matching_time,
            'total_time': self.total_time,
            'memory_usage_mb': self.memory_usage_mb,
            'success': self.success,
        }

        if include_predictions and self.predictions is not None:
            result['predictions'] = self.predictions

        if self.error_details:
            result['error'] = self.error_details

        return result


class ModelEvaluator:
    """
    Evaluates embedding models on user-specific data to recommend the best choice.

    This class provides data-driven model selection rather than relying solely on
    generic benchmarks. It evaluates how well each model performs on the user's
    actual correction task.
    """

    def __init__(
        self,
        dirty_entries: List[str],
        reference_entries: List[str],
        truth_labels: Optional[List[str]] = None,
        verbose: bool = True
    ):
        """
        Initialize the model evaluator.

        Parameters
        ----------
        dirty_entries : List[str]
            The messy/incorrect entries to be corrected
        reference_entries : List[str]
            The clean/standardized reference entries
        truth_labels : Optional[List[str]]
            Ground truth labels for each dirty entry (must match dirty_entries length)
            Each label should be one of the reference_entries
        verbose : bool
            Whether to print progress information
        """
        self.dirty_entries = dirty_entries
        self.reference_entries = reference_entries
        self.truth_labels = truth_labels
        self.verbose = verbose

        # Validate inputs
        if truth_labels is not None:
            if len(truth_labels) != len(dirty_entries):
                raise ValueError(
                    f"Length of truth_labels ({len(truth_labels)}) must match "
                    f"dirty_entries ({len(dirty_entries)})"
                )

            # Check that all truth labels are in reference entries
            reference_set = set(reference_entries)
            invalid_labels = [
                label for label in truth_labels
                if label is not None and label not in reference_set
            ]
            if invalid_labels:
                warnings.warn(
                    f"Found {len(invalid_labels)} truth labels not in reference_entries. "
                    f"Examples: {invalid_labels[:5]}"
                )

    def evaluate_model(
        self,
        model_name: str,
        model_type: str = "sentence_transformer",
        threshold: float = 0.0,
        force_cpu: bool = False,
        **kwargs
    ) -> ModelEvaluationResult:
        """
        Evaluate a single embedding model.

        Parameters
        ----------
        model_name : str
            Name of the model to evaluate
        model_type : str
            Type of model ('sentence_transformer', 'fastembed', 'openai', 'gemini')
        threshold : float
            Similarity threshold for matching
        force_cpu : bool
            Force CPU usage (for sentence transformers)
        **kwargs
            Additional arguments to pass to alethia()

        Returns
        -------
        ModelEvaluationResult
            Comprehensive evaluation results
        """
        from .alethia import alethia
        import tracemalloc

        if self.verbose:
            print(f"\nEvaluating model: {model_name} ({model_type})")

        result = ModelEvaluationResult(
            model_name=model_name,
            model_type=model_type
        )

        try:
            # Start memory tracking
            tracemalloc.start()
            start_time = time.time()

            # Run alethia with the model
            predictions_df = alethia(
                given_entities=self.dirty_entries,
                reference_entities=self.reference_entries,
                model=model_name,
                model_type=model_type,
                threshold=threshold,
                force_cpu=force_cpu,
                return_dataframe=True,
                **kwargs
            )

            # Calculate timing
            total_time = time.time() - start_time
            result.total_time = total_time

            # Get memory usage
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            result.memory_usage_mb = peak / 1024 / 1024

            # Extract timing from dataframe attributes if available
            if hasattr(predictions_df, 'processing_time'):
                result.matching_time = predictions_df.processing_time
                result.embedding_time = total_time - predictions_df.processing_time

            # Store predictions
            result.predictions = predictions_df

            # Calculate metrics
            self._calculate_accuracy_metrics(result, predictions_df)
            self._calculate_confidence_metrics(result, predictions_df)
            self._calculate_embedding_quality_metrics(result, predictions_df)

            if self.verbose:
                self._print_summary(result)

        except Exception as e:
            if self.verbose:
                print(f"  ❌ Error: {str(e)}")
            result.success = False
            result.error_details = str(e)
            tracemalloc.stop()

        return result

    def _calculate_accuracy_metrics(
        self,
        result: ModelEvaluationResult,
        predictions_df: pd.DataFrame
    ):
        """Calculate accuracy-based metrics (requires truth labels)."""
        if self.truth_labels is None:
            return

        predictions = predictions_df['alethia_prediction'].tolist()
        scores = predictions_df['alethia_score'].tolist()

        # Calculate top-1 accuracy
        correct = sum(
            1 for pred, truth in zip(predictions, self.truth_labels)
            if pred == truth and truth is not None
        )
        total = sum(1 for truth in self.truth_labels if truth is not None)

        if total > 0:
            result.top1_accuracy = correct / total

            # Calculate precision and recall for F1
            # True positives: correct matches
            # False positives: incorrect matches
            # False negatives: should have matched but didn't (score < threshold)
            tp = correct
            fp = total - correct
            fn = 0  # In our case, we always make a prediction

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0

            if precision + recall > 0:
                result.f1_score = 2 * (precision * recall) / (precision + recall)

            # Calculate Mean Reciprocal Rank
            # For each query, find the rank of the correct answer
            # This would require top-k predictions, which we'll implement later
            # For now, use top-1 as approximation
            reciprocal_ranks = []
            for pred, truth in zip(predictions, self.truth_labels):
                if truth is not None:
                    # Rank 1 if correct, infinity if incorrect (contributes 0 to MRR)
                    rr = 1.0 if pred == truth else 0.0
                    reciprocal_ranks.append(rr)

            if reciprocal_ranks:
                result.mean_reciprocal_rank = np.mean(reciprocal_ranks)

    def _calculate_confidence_metrics(
        self,
        result: ModelEvaluationResult,
        predictions_df: pd.DataFrame
    ):
        """Calculate confidence/score-based metrics."""
        scores = predictions_df['alethia_score'].values

        # Remove NaN scores
        valid_scores = scores[~np.isnan(scores)]

        if len(valid_scores) > 0:
            result.mean_confidence = float(np.mean(valid_scores))
            result.median_confidence = float(np.median(valid_scores))
            result.std_confidence = float(np.std(valid_scores))

            # Calculate confidence gap (correct vs incorrect)
            if self.truth_labels is not None:
                predictions = predictions_df['alethia_prediction'].tolist()

                correct_scores = []
                incorrect_scores = []

                for pred, truth, score in zip(predictions, self.truth_labels, scores):
                    if truth is not None and not np.isnan(score):
                        if pred == truth:
                            correct_scores.append(score)
                        else:
                            incorrect_scores.append(score)

                if correct_scores and incorrect_scores:
                    result.confidence_gap = (
                        np.mean(correct_scores) - np.mean(incorrect_scores)
                    )

    def _calculate_embedding_quality_metrics(
        self,
        result: ModelEvaluationResult,
        predictions_df: pd.DataFrame
    ):
        """
        Calculate embedding quality metrics.

        These metrics measure how well the embeddings separate different entities
        and cluster similar ones, providing insight into embedding quality.
        """
        if self.truth_labels is None:
            return

        try:
            from .embeddings import get_embeddings
            from sklearn.metrics import (
                silhouette_score,
                davies_bouldin_score,
                calinski_harabasz_score,
            )

            # Generate embeddings for dirty entries
            dirty_embeddings = get_embeddings(
                texts=self.dirty_entries,
                model=result.model_name,
                model_type=result.model_type,
                show_progress=False,
                force_cpu=True,
            )

            # Convert to numpy array if needed
            if isinstance(dirty_embeddings, list):
                dirty_embeddings = np.array(dirty_embeddings)

            # Create labels mapping for clustering metrics
            # Each unique truth label becomes a cluster
            unique_labels = list(set([
                label for label in self.truth_labels
                if label is not None
            ]))

            if len(unique_labels) < 2:
                # Need at least 2 clusters for these metrics
                return

            # Create numeric labels for clustering
            label_to_id = {label: idx for idx, label in enumerate(unique_labels)}
            numeric_labels = []
            valid_embeddings = []

            for emb, truth in zip(dirty_embeddings, self.truth_labels):
                if truth is not None and truth in label_to_id:
                    numeric_labels.append(label_to_id[truth])
                    valid_embeddings.append(emb)

            if len(valid_embeddings) < 2 or len(set(numeric_labels)) < 2:
                return

            valid_embeddings = np.array(valid_embeddings)
            numeric_labels = np.array(numeric_labels)

            # Calculate clustering metrics
            result.silhouette_score = silhouette_score(
                valid_embeddings, numeric_labels
            )
            result.davies_bouldin_index = davies_bouldin_score(
                valid_embeddings, numeric_labels
            )
            result.calinski_harabasz_score = calinski_harabasz_score(
                valid_embeddings, numeric_labels
            )

            # Calculate intra-cluster cohesion (mean similarity within clusters)
            # and inter-cluster separation (mean dissimilarity between clusters)
            from sklearn.metrics.pairwise import cosine_similarity

            # Normalize embeddings for cosine similarity
            valid_embeddings_norm = valid_embeddings / np.linalg.norm(
                valid_embeddings, axis=1, keepdims=True
            )

            # Compute pairwise similarities
            similarities = cosine_similarity(valid_embeddings_norm)

            # Intra-cluster cohesion: mean similarity within same cluster
            intra_similarities = []
            for label in set(numeric_labels):
                mask = numeric_labels == label
                indices = np.where(mask)[0]
                if len(indices) > 1:
                    # Get similarities between points in same cluster
                    cluster_sims = similarities[np.ix_(indices, indices)]
                    # Exclude diagonal (self-similarity)
                    cluster_sims = cluster_sims[
                        ~np.eye(len(indices), dtype=bool)
                    ]
                    intra_similarities.extend(cluster_sims.flatten())

            if intra_similarities:
                result.intra_cluster_cohesion = float(np.mean(intra_similarities))

            # Inter-cluster separation: mean dissimilarity between different clusters
            inter_similarities = []
            unique_numeric_labels = list(set(numeric_labels))
            for i, label1 in enumerate(unique_numeric_labels):
                for label2 in unique_numeric_labels[i + 1:]:
                    mask1 = numeric_labels == label1
                    mask2 = numeric_labels == label2
                    indices1 = np.where(mask1)[0]
                    indices2 = np.where(mask2)[0]

                    # Get similarities between points in different clusters
                    cross_sims = similarities[np.ix_(indices1, indices2)]
                    inter_similarities.extend(cross_sims.flatten())

            if inter_similarities:
                # Lower similarity = better separation
                # We report as separation, so we use 1 - similarity
                result.inter_cluster_separation = float(
                    1.0 - np.mean(inter_similarities)
                )

        except ImportError as e:
            warnings.warn(
                f"Could not calculate embedding quality metrics: {e}. "
                "Install scikit-learn for these metrics."
            )
        except Exception as e:
            warnings.warn(
                f"Error calculating embedding quality metrics: {e}"
            )

    def _print_summary(self, result: ModelEvaluationResult):
        """Print a summary of the evaluation results."""
        print(f"  Model: {result.model_name}")

        if result.top1_accuracy is not None:
            print(f"  ✓ Top-1 Accuracy: {result.top1_accuracy:.2%}")
        if result.mean_reciprocal_rank is not None:
            print(f"  ✓ MRR: {result.mean_reciprocal_rank:.4f}")
        if result.f1_score is not None:
            print(f"  ✓ F1 Score: {result.f1_score:.4f}")

        if result.mean_confidence is not None:
            print(f"  ✓ Mean Confidence: {result.mean_confidence:.4f}")
        if result.confidence_gap is not None:
            print(f"  ✓ Confidence Gap: {result.confidence_gap:.4f}")

        if result.total_time is not None:
            print(f"  ✓ Total Time: {result.total_time:.2f}s")
        if result.memory_usage_mb is not None:
            print(f"  ✓ Memory: {result.memory_usage_mb:.1f} MB")

    def evaluate_models(
        self,
        models: List[Union[str, Tuple[str, str]]],
        threshold: float = 0.0,
        force_cpu: bool = False,
        **kwargs
    ) -> List[ModelEvaluationResult]:
        """
        Evaluate multiple models and compare them.

        Parameters
        ----------
        models : List[Union[str, Tuple[str, str]]]
            List of models to evaluate. Each can be:
            - str: model name (assumes 'sentence_transformer' type)
            - Tuple[str, str]: (model_name, model_type)
        threshold : float
            Similarity threshold for matching
        force_cpu : bool
            Force CPU usage
        **kwargs
            Additional arguments to pass to alethia()

        Returns
        -------
        List[ModelEvaluationResult]
            Results for each model, sorted by performance
        """
        results = []

        for model in models:
            if isinstance(model, tuple):
                model_name, model_type = model
            else:
                model_name = model
                model_type = "sentence_transformer"

            result = self.evaluate_model(
                model_name=model_name,
                model_type=model_type,
                threshold=threshold,
                force_cpu=force_cpu,
                **kwargs
            )
            results.append(result)

        return results

    def select_best_model(
        self,
        models: List[Union[str, Tuple[str, str]]],
        metric: str = "top1_accuracy",
        threshold: float = 0.0,
        force_cpu: bool = False,
        **kwargs
    ) -> Tuple[ModelEvaluationResult, pd.DataFrame]:
        """
        Evaluate models and select the best one based on a specific metric.

        Parameters
        ----------
        models : List[Union[str, Tuple[str, str]]]
            List of models to evaluate
        metric : str
            Metric to use for selection. Options:
            - 'top1_accuracy': Top-1 accuracy (requires truth labels)
            - 'mrr': Mean reciprocal rank (requires truth labels)
            - 'f1_score': F1 score (requires truth labels)
            - 'mean_confidence': Mean confidence score
            - 'confidence_gap': Gap between correct/incorrect scores
            - 'total_time': Total processing time (lower is better)
            - 'memory_usage_mb': Memory usage (lower is better)
        threshold : float
            Similarity threshold
        force_cpu : bool
            Force CPU usage
        **kwargs
            Additional arguments

        Returns
        -------
        Tuple[ModelEvaluationResult, pd.DataFrame]
            - Best model result
            - Comparison DataFrame with all results
        """
        if self.verbose:
            print(f"Evaluating {len(models)} models...")
            print(f"Selection criterion: {metric}")
            print("=" * 60)

        # Evaluate all models
        results = self.evaluate_models(
            models=models,
            threshold=threshold,
            force_cpu=force_cpu,
            **kwargs
        )

        # Filter successful results
        successful_results = [r for r in results if r.success]

        if not successful_results:
            raise RuntimeError("All models failed to evaluate")

        # Sort by metric
        reverse = True  # Higher is better by default
        if metric in ['total_time', 'memory_usage_mb', 'davies_bouldin_index']:
            reverse = False  # Lower is better for these metrics

        sorted_results = sorted(
            successful_results,
            key=lambda r: getattr(r, metric) or (float('-inf') if reverse else float('inf')),
            reverse=reverse
        )

        best_result = sorted_results[0]

        # Create comparison DataFrame
        comparison_df = pd.DataFrame([
            r.to_dict(include_predictions=False)
            for r in sorted_results
        ])

        if self.verbose:
            print("\n" + "=" * 60)
            print("BEST MODEL")
            print("=" * 60)
            self._print_summary(best_result)
            print("\n" + "=" * 60)
            print("ALL MODELS COMPARISON")
            print("=" * 60)
            print(self._format_comparison_table(comparison_df))

        return best_result, comparison_df

    def _format_comparison_table(self, df: pd.DataFrame) -> str:
        """Format comparison DataFrame for display."""
        # Select key columns
        key_cols = ['model_name', 'model_type']

        # Add available metric columns
        metric_cols = [
            'top1_accuracy', 'mrr', 'f1_score',
            'mean_confidence', 'confidence_gap',
            'total_time', 'memory_usage_mb'
        ]

        display_cols = key_cols + [
            col for col in metric_cols if col in df.columns and df[col].notna().any()
        ]

        display_df = df[display_cols].copy()

        # Format percentages
        for col in ['top1_accuracy']:
            if col in display_df.columns:
                display_df[col] = display_df[col].apply(
                    lambda x: f"{x:.2%}" if pd.notna(x) else "-"
                )

        # Format floats
        for col in ['mrr', 'f1_score', 'mean_confidence', 'confidence_gap']:
            if col in display_df.columns:
                display_df[col] = display_df[col].apply(
                    lambda x: f"{x:.4f}" if pd.notna(x) else "-"
                )

        # Format time and memory
        if 'total_time' in display_df.columns:
            display_df['total_time'] = display_df['total_time'].apply(
                lambda x: f"{x:.2f}s" if pd.notna(x) else "-"
            )

        if 'memory_usage_mb' in display_df.columns:
            display_df['memory_usage_mb'] = display_df['memory_usage_mb'].apply(
                lambda x: f"{x:.1f} MB" if pd.notna(x) else "-"
            )

        return display_df.to_string(index=False)


def select_best_model(
    dirty_entries: List[str],
    reference_entries: List[str],
    truth_labels: Optional[List[str]],
    candidate_models: List[Union[str, Tuple[str, str]]],
    metric: str = "top1_accuracy",
    threshold: float = 0.0,
    verbose: bool = True,
    **kwargs
) -> Tuple[str, str, pd.DataFrame]:
    """
    Convenience function to select the best embedding model for a dataset.

    This function evaluates multiple candidate models on the provided data
    and recommends the best one based on the specified metric.

    Parameters
    ----------
    dirty_entries : List[str]
        Messy/incorrect entries to be corrected
    reference_entries : List[str]
        Clean/standardized reference entries
    truth_labels : Optional[List[str]]
        Ground truth labels (which reference entry each dirty entry should match)
    candidate_models : List[Union[str, Tuple[str, str]]]
        Models to evaluate. Each can be a model name or (name, type) tuple
    metric : str
        Metric to optimize for (default: 'top1_accuracy')
    threshold : float
        Similarity threshold
    verbose : bool
        Print progress and results
    **kwargs
        Additional arguments for alethia()

    Returns
    -------
    Tuple[str, str, pd.DataFrame]
        - Best model name
        - Best model type
        - Comparison DataFrame with all results

    Examples
    --------
    >>> dirty = ["NY", "LA", "Chiacgo"]
    >>> reference = ["New York", "Los Angeles", "Chicago"]
    >>> truth = ["New York", "Los Angeles", "Chicago"]
    >>>
    >>> models = [
    ...     "all-MiniLM-L6-v2",
    ...     "all-mpnet-base-v2",
    ...     ("text-embedding-3-small", "openai")
    ... ]
    >>>
    >>> best_model, model_type, comparison = select_best_model(
    ...     dirty, reference, truth, models
    ... )
    >>> print(f"Best model: {best_model}")
    """
    evaluator = ModelEvaluator(
        dirty_entries=dirty_entries,
        reference_entries=reference_entries,
        truth_labels=truth_labels,
        verbose=verbose
    )

    best_result, comparison_df = evaluator.select_best_model(
        models=candidate_models,
        metric=metric,
        threshold=threshold,
        **kwargs
    )

    return best_result.model_name, best_result.model_type, comparison_df


def get_recommended_models_for_evaluation(
    use_case: str = "general_purpose",
    include_api_models: bool = False
) -> List[Tuple[str, str]]:
    """
    Get a recommended list of models to evaluate for a given use case.

    This provides sensible defaults for users who don't know which models to try.

    Parameters
    ----------
    use_case : str
        Use case category:
        - 'speed_critical': Fast, lightweight models
        - 'general_purpose': Balanced quality and speed
        - 'maximum_quality': Best quality, larger models
        - 'all': Comprehensive evaluation across all categories
    include_api_models : bool
        Whether to include API-based models (OpenAI, Gemini)

    Returns
    -------
    List[Tuple[str, str]]
        List of (model_name, model_type) tuples
    """
    recommendations = {
        'speed_critical': [
            ("all-MiniLM-L6-v2", "sentence_transformer"),
            ("all-MiniLM-L12-v2", "sentence_transformer"),
            ("paraphrase-MiniLM-L3-v2", "sentence_transformer"),
        ],
        'general_purpose': [
            ("all-mpnet-base-v2", "sentence_transformer"),
            ("all-MiniLM-L6-v2", "sentence_transformer"),
            ("paraphrase-mpnet-base-v2", "sentence_transformer"),
        ],
        'maximum_quality': [
            ("all-mpnet-base-v2", "sentence_transformer"),
            ("multi-qa-mpnet-base-dot-v1", "sentence_transformer"),
            ("paraphrase-mpnet-base-v2", "sentence_transformer"),
        ],
        'all': [
            # Fast
            ("all-MiniLM-L6-v2", "sentence_transformer"),
            # Balanced
            ("all-mpnet-base-v2", "sentence_transformer"),
            ("paraphrase-mpnet-base-v2", "sentence_transformer"),
            # Quality
            ("multi-qa-mpnet-base-dot-v1", "sentence_transformer"),
        ]
    }

    models = recommendations.get(use_case, recommendations['general_purpose'])

    if include_api_models:
        models.extend([
            ("text-embedding-3-small", "openai"),
            ("text-embedding-ada-002", "openai"),
        ])

    return models
