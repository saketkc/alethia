#!/usr/bin/env python

"""Tests for `model_selection` module."""

from unittest.mock import MagicMock, patch, Mock
import pytest
import numpy as np
import pandas as pd

from alethia.model_selection import (
    ModelEvaluator,
    ModelEvaluationResult,
    select_best_model,
    get_recommended_models_for_evaluation,
)


# Test data fixtures
@pytest.fixture
def sample_dirty_entries():
    """Sample dirty entries for testing"""
    return ["NY", "LA", "Chiacgo", "Houston City", "San Fran"]


@pytest.fixture
def sample_reference_entries():
    """Sample reference entries for testing"""
    return ["New York", "Los Angeles", "Chicago", "Houston", "San Francisco"]


@pytest.fixture
def sample_truth_labels():
    """Sample truth labels matching dirty entries to reference"""
    return ["New York", "Los Angeles", "Chicago", "Houston", "San Francisco"]


@pytest.fixture
def model_evaluation_result():
    """Sample ModelEvaluationResult for testing"""
    return ModelEvaluationResult(
        model_name="test-model",
        model_type="sentence_transformer",
        top1_accuracy=0.95,
        mean_reciprocal_rank=0.96,
        f1_score=0.94,
        mean_confidence=0.89,
        median_confidence=0.91,
        std_confidence=0.08,
        confidence_gap=0.15,
        total_time=1.5,
        memory_usage_mb=250.0,
        success=True,
    )


class TestModelEvaluationResult:
    """Tests for ModelEvaluationResult dataclass"""

    def test_initialization(self):
        """Test basic initialization"""
        result = ModelEvaluationResult(
            model_name="test-model",
            model_type="sentence_transformer"
        )
        assert result.model_name == "test-model"
        assert result.model_type == "sentence_transformer"
        assert result.success is True

    def test_to_dict(self, model_evaluation_result):
        """Test conversion to dictionary"""
        result_dict = model_evaluation_result.to_dict()

        assert result_dict["model_name"] == "test-model"
        assert result_dict["top1_accuracy"] == 0.95
        assert result_dict["mrr"] == 0.96
        assert result_dict["f1_score"] == 0.94
        assert result_dict["mean_confidence"] == 0.89
        assert result_dict["total_time"] == 1.5
        assert result_dict["success"] is True

    def test_to_dict_with_predictions(self):
        """Test to_dict with predictions included"""
        predictions_df = pd.DataFrame({
            "given_entity": ["NY", "LA"],
            "alethia_prediction": ["New York", "Los Angeles"],
            "alethia_score": [0.95, 0.92]
        })

        result = ModelEvaluationResult(
            model_name="test",
            model_type="sentence_transformer",
            predictions=predictions_df
        )

        result_dict = result.to_dict(include_predictions=True)
        assert "predictions" in result_dict
        assert isinstance(result_dict["predictions"], pd.DataFrame)

        result_dict_no_pred = result.to_dict(include_predictions=False)
        assert "predictions" not in result_dict_no_pred

    def test_error_details(self):
        """Test result with error details"""
        result = ModelEvaluationResult(
            model_name="test",
            model_type="sentence_transformer",
            success=False,
            error_details="Model not found"
        )

        result_dict = result.to_dict()
        assert result_dict["success"] is False
        assert result_dict["error"] == "Model not found"


class TestModelEvaluator:
    """Tests for ModelEvaluator class"""

    def test_initialization(
        self,
        sample_dirty_entries,
        sample_reference_entries,
        sample_truth_labels
    ):
        """Test ModelEvaluator initialization"""
        evaluator = ModelEvaluator(
            dirty_entries=sample_dirty_entries,
            reference_entries=sample_reference_entries,
            truth_labels=sample_truth_labels,
            verbose=False
        )

        assert evaluator.dirty_entries == sample_dirty_entries
        assert evaluator.reference_entries == sample_reference_entries
        assert evaluator.truth_labels == sample_truth_labels
        assert evaluator.verbose is False

    def test_initialization_invalid_truth_labels(
        self,
        sample_dirty_entries,
        sample_reference_entries
    ):
        """Test that mismatched truth labels raise error"""
        with pytest.raises(ValueError, match="Length of truth_labels.*must match"):
            ModelEvaluator(
                dirty_entries=sample_dirty_entries,
                reference_entries=sample_reference_entries,
                truth_labels=["New York", "Los Angeles"],  # Too short
                verbose=False
            )

    def test_initialization_invalid_label_values(
        self,
        sample_dirty_entries,
        sample_reference_entries
    ):
        """Test warning when truth labels not in reference"""
        with pytest.warns(UserWarning, match="truth labels not in reference_entries"):
            ModelEvaluator(
                dirty_entries=sample_dirty_entries,
                reference_entries=sample_reference_entries,
                truth_labels=["Invalid1", "Invalid2", "Invalid3", "Invalid4", "Invalid5"],
                verbose=False
            )

    @patch('alethia.model_selection.alethia')
    def test_evaluate_model_success(
        self,
        mock_alethia,
        sample_dirty_entries,
        sample_reference_entries,
        sample_truth_labels
    ):
        """Test successful model evaluation"""
        # Mock alethia response
        mock_df = pd.DataFrame({
            "given_entity": sample_dirty_entries,
            "alethia_prediction": sample_truth_labels,
            "alethia_score": [0.95, 0.93, 0.91, 0.94, 0.92]
        })
        mock_df.processing_time = 0.5
        mock_alethia.return_value = mock_df

        evaluator = ModelEvaluator(
            dirty_entries=sample_dirty_entries,
            reference_entries=sample_reference_entries,
            truth_labels=sample_truth_labels,
            verbose=False
        )

        result = evaluator.evaluate_model(
            model_name="all-MiniLM-L6-v2",
            model_type="sentence_transformer"
        )

        assert result.success is True
        assert result.model_name == "all-MiniLM-L6-v2"
        assert result.model_type == "sentence_transformer"
        assert result.top1_accuracy == 1.0  # All predictions correct
        assert result.mean_confidence is not None
        assert result.total_time is not None
        assert result.predictions is not None

    @patch('alethia.model_selection.alethia')
    def test_evaluate_model_failure(
        self,
        mock_alethia,
        sample_dirty_entries,
        sample_reference_entries,
        sample_truth_labels
    ):
        """Test model evaluation with failure"""
        mock_alethia.side_effect = Exception("Model not found")

        evaluator = ModelEvaluator(
            dirty_entries=sample_dirty_entries,
            reference_entries=sample_reference_entries,
            truth_labels=sample_truth_labels,
            verbose=False
        )

        result = evaluator.evaluate_model(
            model_name="invalid-model",
            model_type="sentence_transformer"
        )

        assert result.success is False
        assert result.error_details == "Model not found"

    def test_calculate_accuracy_metrics_perfect_match(
        self,
        sample_dirty_entries,
        sample_reference_entries,
        sample_truth_labels
    ):
        """Test accuracy calculation with perfect predictions"""
        evaluator = ModelEvaluator(
            dirty_entries=sample_dirty_entries,
            reference_entries=sample_reference_entries,
            truth_labels=sample_truth_labels,
            verbose=False
        )

        result = ModelEvaluationResult(
            model_name="test",
            model_type="sentence_transformer"
        )

        predictions_df = pd.DataFrame({
            "alethia_prediction": sample_truth_labels,
            "alethia_score": [0.95] * len(sample_truth_labels)
        })

        evaluator._calculate_accuracy_metrics(result, predictions_df)

        assert result.top1_accuracy == 1.0
        assert result.mean_reciprocal_rank == 1.0
        assert result.f1_score == 1.0

    def test_calculate_accuracy_metrics_partial_match(
        self,
        sample_dirty_entries,
        sample_reference_entries,
        sample_truth_labels
    ):
        """Test accuracy calculation with some incorrect predictions"""
        evaluator = ModelEvaluator(
            dirty_entries=sample_dirty_entries,
            reference_entries=sample_reference_entries,
            truth_labels=sample_truth_labels,
            verbose=False
        )

        result = ModelEvaluationResult(
            model_name="test",
            model_type="sentence_transformer"
        )

        # 3 out of 5 correct
        predictions_df = pd.DataFrame({
            "alethia_prediction": [
                "New York",      # Correct
                "Los Angeles",   # Correct
                "Houston",       # Incorrect (should be Chicago)
                "Houston",       # Correct
                "Chicago"        # Incorrect (should be San Francisco)
            ],
            "alethia_score": [0.95, 0.93, 0.70, 0.94, 0.75]
        })

        evaluator._calculate_accuracy_metrics(result, predictions_df)

        assert result.top1_accuracy == 0.6  # 3/5 correct
        assert result.mean_reciprocal_rank == 0.6
        assert result.f1_score is not None
        assert 0.0 <= result.f1_score <= 1.0

    def test_calculate_accuracy_metrics_no_truth_labels(
        self,
        sample_dirty_entries,
        sample_reference_entries
    ):
        """Test that accuracy metrics are None without truth labels"""
        evaluator = ModelEvaluator(
            dirty_entries=sample_dirty_entries,
            reference_entries=sample_reference_entries,
            truth_labels=None,
            verbose=False
        )

        result = ModelEvaluationResult(
            model_name="test",
            model_type="sentence_transformer"
        )

        predictions_df = pd.DataFrame({
            "alethia_prediction": sample_reference_entries,
            "alethia_score": [0.95] * len(sample_reference_entries)
        })

        evaluator._calculate_accuracy_metrics(result, predictions_df)

        assert result.top1_accuracy is None
        assert result.mean_reciprocal_rank is None
        assert result.f1_score is None

    def test_calculate_confidence_metrics(
        self,
        sample_dirty_entries,
        sample_reference_entries,
        sample_truth_labels
    ):
        """Test confidence metrics calculation"""
        evaluator = ModelEvaluator(
            dirty_entries=sample_dirty_entries,
            reference_entries=sample_reference_entries,
            truth_labels=sample_truth_labels,
            verbose=False
        )

        result = ModelEvaluationResult(
            model_name="test",
            model_type="sentence_transformer"
        )

        scores = [0.95, 0.85, 0.90, 0.80, 0.88]
        predictions_df = pd.DataFrame({
            "alethia_prediction": sample_truth_labels,
            "alethia_score": scores
        })

        evaluator._calculate_confidence_metrics(result, predictions_df)

        assert result.mean_confidence == pytest.approx(np.mean(scores))
        assert result.median_confidence == pytest.approx(np.median(scores))
        assert result.std_confidence == pytest.approx(np.std(scores))

    def test_calculate_confidence_gap(
        self,
        sample_dirty_entries,
        sample_reference_entries,
        sample_truth_labels
    ):
        """Test confidence gap calculation"""
        evaluator = ModelEvaluator(
            dirty_entries=sample_dirty_entries,
            reference_entries=sample_reference_entries,
            truth_labels=sample_truth_labels,
            verbose=False
        )

        result = ModelEvaluationResult(
            model_name="test",
            model_type="sentence_transformer"
        )

        # Correct predictions have higher scores
        predictions_df = pd.DataFrame({
            "alethia_prediction": [
                "New York",    # Correct - high score
                "Los Angeles", # Correct - high score
                "Houston",     # Incorrect - low score
                "Houston",     # Correct - high score
                "Chicago"      # Incorrect - low score
            ],
            "alethia_score": [0.95, 0.93, 0.60, 0.94, 0.65]
        })

        evaluator._calculate_confidence_metrics(result, predictions_df)

        # Correct scores: [0.95, 0.93, 0.94] mean ~ 0.94
        # Incorrect scores: [0.60, 0.65] mean ~ 0.625
        # Gap ~ 0.315
        assert result.confidence_gap is not None
        assert result.confidence_gap > 0.25

    @patch('alethia.model_selection.alethia')
    def test_evaluate_models(
        self,
        mock_alethia,
        sample_dirty_entries,
        sample_reference_entries,
        sample_truth_labels
    ):
        """Test evaluating multiple models"""
        # Mock alethia to return different scores for different models
        def mock_alethia_side_effect(*args, **kwargs):
            model = kwargs.get('model', 'default')
            if model == "model1":
                scores = [0.95, 0.93, 0.91, 0.94, 0.92]
            else:
                scores = [0.85, 0.83, 0.81, 0.84, 0.82]

            df = pd.DataFrame({
                "given_entity": sample_dirty_entries,
                "alethia_prediction": sample_truth_labels,
                "alethia_score": scores
            })
            df.processing_time = 0.5
            return df

        mock_alethia.side_effect = mock_alethia_side_effect

        evaluator = ModelEvaluator(
            dirty_entries=sample_dirty_entries,
            reference_entries=sample_reference_entries,
            truth_labels=sample_truth_labels,
            verbose=False
        )

        models = ["model1", "model2"]
        results = evaluator.evaluate_models(models)

        assert len(results) == 2
        assert all(r.success for r in results)
        assert results[0].model_name == "model1"
        assert results[1].model_name == "model2"

    @patch('alethia.model_selection.alethia')
    def test_select_best_model(
        self,
        mock_alethia,
        sample_dirty_entries,
        sample_reference_entries,
        sample_truth_labels
    ):
        """Test selecting the best model"""
        # Mock different accuracy for different models
        def mock_alethia_side_effect(*args, **kwargs):
            model = kwargs.get('model', 'default')

            if model == "good-model":
                predictions = sample_truth_labels  # All correct
                scores = [0.95, 0.93, 0.91, 0.94, 0.92]
            else:
                predictions = ["Houston"] * 5  # Mostly wrong
                scores = [0.75, 0.73, 0.71, 0.74, 0.72]

            df = pd.DataFrame({
                "given_entity": sample_dirty_entries,
                "alethia_prediction": predictions,
                "alethia_score": scores
            })
            df.processing_time = 0.5
            return df

        mock_alethia.side_effect = mock_alethia_side_effect

        evaluator = ModelEvaluator(
            dirty_entries=sample_dirty_entries,
            reference_entries=sample_reference_entries,
            truth_labels=sample_truth_labels,
            verbose=False
        )

        models = ["good-model", "bad-model"]
        best_result, comparison_df = evaluator.select_best_model(
            models=models,
            metric="top1_accuracy"
        )

        assert best_result.model_name == "good-model"
        assert best_result.top1_accuracy == 1.0
        assert len(comparison_df) == 2
        assert comparison_df.iloc[0]["model_name"] == "good-model"


class TestSelectBestModelFunction:
    """Tests for the select_best_model convenience function"""

    @patch('alethia.model_selection.alethia')
    def test_select_best_model_function(
        self,
        mock_alethia,
        sample_dirty_entries,
        sample_reference_entries,
        sample_truth_labels
    ):
        """Test the select_best_model convenience function"""
        mock_df = pd.DataFrame({
            "given_entity": sample_dirty_entries,
            "alethia_prediction": sample_truth_labels,
            "alethia_score": [0.95, 0.93, 0.91, 0.94, 0.92]
        })
        mock_df.processing_time = 0.5
        mock_alethia.return_value = mock_df

        best_model, model_type, comparison_df = select_best_model(
            dirty_entries=sample_dirty_entries,
            reference_entries=sample_reference_entries,
            truth_labels=sample_truth_labels,
            candidate_models=["all-MiniLM-L6-v2"],
            verbose=False
        )

        assert best_model == "all-MiniLM-L6-v2"
        assert model_type == "sentence_transformer"
        assert isinstance(comparison_df, pd.DataFrame)
        assert len(comparison_df) == 1


class TestGetRecommendedModels:
    """Tests for get_recommended_models_for_evaluation"""

    def test_speed_critical_use_case(self):
        """Test speed_critical use case recommendations"""
        models = get_recommended_models_for_evaluation(use_case="speed_critical")
        assert len(models) > 0
        assert all(isinstance(m, tuple) for m in models)
        assert all(len(m) == 2 for m in models)

    def test_general_purpose_use_case(self):
        """Test general_purpose use case recommendations"""
        models = get_recommended_models_for_evaluation(use_case="general_purpose")
        assert len(models) > 0
        # Should include all-mpnet-base-v2
        model_names = [m[0] for m in models]
        assert "all-mpnet-base-v2" in model_names

    def test_maximum_quality_use_case(self):
        """Test maximum_quality use case recommendations"""
        models = get_recommended_models_for_evaluation(use_case="maximum_quality")
        assert len(models) > 0

    def test_all_use_case(self):
        """Test all use case recommendations"""
        models = get_recommended_models_for_evaluation(use_case="all")
        assert len(models) > 0
        # Should include models from different categories
        assert len(models) >= 3

    def test_invalid_use_case_defaults_to_general(self):
        """Test that invalid use case defaults to general_purpose"""
        models = get_recommended_models_for_evaluation(use_case="invalid")
        general_models = get_recommended_models_for_evaluation(use_case="general_purpose")
        assert models == general_models

    def test_include_api_models(self):
        """Test including API models"""
        models = get_recommended_models_for_evaluation(
            use_case="general_purpose",
            include_api_models=True
        )

        model_types = [m[1] for m in models]
        # Should have at least one OpenAI model
        assert "openai" in model_types

    def test_exclude_api_models(self):
        """Test excluding API models (default)"""
        models = get_recommended_models_for_evaluation(
            use_case="general_purpose",
            include_api_models=False
        )

        model_types = [m[1] for m in models]
        # Should not have OpenAI models
        assert "openai" not in model_types


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
