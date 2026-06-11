"""Tests for WQ service helper functions — classify_alpha_check, finalize_alpha_statuses, safe_float, fitness_to_grade, parse_is_metrics."""

from unittest.mock import MagicMock, patch

import pytest

from qsearch.wq.service import (
    classify_alpha_check,
    finalize_alpha_statuses,
    fitness_to_grade,
    parse_is_metrics,
    safe_float,
)


class TestSafeFloat:
    def test_none_returns_none(self):
        assert safe_float(None) is None

    def test_float_passthrough(self):
        assert safe_float(3.14) == 3.14

    def test_int_converted(self):
        assert safe_float(42) == 42.0

    def test_string_number(self):
        assert safe_float("3.14") == 3.14

    def test_invalid_string_returns_none(self):
        assert safe_float("not-a-number") is None

    def test_empty_string_returns_none(self):
        assert safe_float("") is None

    def test_nan_returns_nan(self):
        import math
        result = safe_float(float("nan"))
        assert result is None or math.isnan(result)

    def test_inf_returns_inf(self):
        result = safe_float(float("inf"))
        assert result == float("inf")

    def test_zero(self):
        assert safe_float(0) == 0.0

    def test_negative(self):
        assert safe_float(-1.5) == -1.5

    def test_list_returns_none(self):
        assert safe_float([1, 2, 3]) is None

    def test_dict_returns_none(self):
        assert safe_float({"a": 1}) is None

    def test_bool_true(self):
        assert safe_float(True) == 1.0

    def test_bool_false(self):
        assert safe_float(False) == 0.0


class TestFitnessToGrade:
    def test_none_returns_D(self):
        assert fitness_to_grade(None) == "D"

    def test_above_1_returns_A(self):
        assert fitness_to_grade(1.5) == "A"

    def test_exactly_1_returns_A(self):
        assert fitness_to_grade(1.0) == "A"

    def test_above_0_5_returns_B(self):
        assert fitness_to_grade(0.75) == "B"
        assert fitness_to_grade(0.5) == "B"

    def test_above_0_25_returns_C(self):
        assert fitness_to_grade(0.3) == "C"
        assert fitness_to_grade(0.25) == "C"

    def test_below_0_25_returns_D(self):
        assert fitness_to_grade(0.1) == "D"
        assert fitness_to_grade(0.0) == "D"

    def test_negative_returns_D(self):
        assert fitness_to_grade(-1.0) == "D"


class TestParseIsMetrics:
    def test_typical_data(self):
        data = {"sharpe": 2.5, "fitness": 1.2, "returns": 0.15, "turnover": 0.3}
        result = parse_is_metrics(data)
        assert result["sharpe"] == 2.5
        assert result["fitness"] == 1.2
        assert result["returns"] == 0.15
        assert result["turnover"] == 0.3

    def test_missing_keys_default_to_none(self):
        result = parse_is_metrics({})
        assert result["sharpe"] is None
        assert result["fitness"] is None
        assert result["returns"] is None
        assert result["turnover"] is None

    def test_none_values(self):
        data = {"sharpe": None, "fitness": None, "returns": None, "turnover": None}
        result = parse_is_metrics(data)
        assert result["sharpe"] is None

    def test_string_numbers(self):
        data = {"sharpe": "2.5", "fitness": "1.2"}
        result = parse_is_metrics(data)
        assert result["sharpe"] == 2.5
        assert result["fitness"] == 1.2

    def test_invalid_values_default_to_none(self):
        data = {"sharpe": "invalid", "returns": [1, 2, 3]}
        result = parse_is_metrics(data)
        assert result["sharpe"] is None
        assert result["returns"] is None

    def test_extra_keys_ignored(self):
        data = {"sharpe": 1.0, "fitness": 0.5, "returns": 0.1, "turnover": 0.2, "extra": "ignored"}
        result = parse_is_metrics(data)
        assert "extra" not in result
        assert len(result) == 4


class TestClassifyAlphaCheck:
    """Status priority: ACTIVE > SC_FAIL > UNSUBMITTED > SC_PENDING > OTHER_FAIL > ERROR."""

    def test_active_status(self):
        data = {"ok": True, "status": "ACTIVE", "is": {"checks": [], "fitness": 1.5, "sharpe": 2.0}, "grade": "A"}
        result = classify_alpha_check(data)
        assert result["final_status"] == "ACTIVE"
        assert result["fitness"] == 1.5
        assert result["sharpe"] == 2.0
        assert result["grade"] == "A"

    def test_sc_fail(self):
        data = {"ok": True, "status": "UNSUBMITTED", "is": {"checks": [{"name": "SELF_CORRELATION", "result": "FAIL"}], "fitness": 0.3}, "grade": "C"}
        result = classify_alpha_check(data)
        assert result["final_status"] == "SC_FAIL"

    def test_unsubmitted_no_sc(self):
        data = {"ok": True, "status": "UNSUBMITTED", "is": {"checks": []}, "grade": None}
        result = classify_alpha_check(data)
        assert result["final_status"] == "UNSUBMITTED"

    def test_sc_pending_other_status(self):
        """SC_PENDING branch applies when status is not ACTIVE/UNSUBMITTED and sc_result is PENDING."""
        data = {"ok": True, "status": "OTHER", "is": {"checks": [{"name": "SELF_CORRELATION", "result": "PENDING"}]}}
        result = classify_alpha_check(data)
        assert result["final_status"] == "SC_PENDING"

    def test_null_sc_result_is_pending_other_status(self):
        data = {"ok": True, "status": "OTHER", "is": {"checks": [{"name": "SELF_CORRELATION", "result": None}]}}
        result = classify_alpha_check(data)
        assert result["final_status"] == "SC_PENDING"

    def test_error_no_ok(self):
        data = {"ok": False, "error": "Network failure"}
        result = classify_alpha_check(data)
        assert result["final_status"] == "ERROR"
        assert result["error"] == "Network failure"

    def test_empty_data(self):
        result = classify_alpha_check({})
        assert result["final_status"] == "ERROR"

    def test_missing_is_block_returns_sc_pending(self):
        data = {"ok": True}
        result = classify_alpha_check(data)
        assert result["final_status"] == "SC_PENDING"

    def test_active_with_sc_fail_still_active(self):
        data = {"ok": True, "status": "ACTIVE", "is": {"checks": [{"name": "SELF_CORRELATION", "result": "FAIL"}]}, "grade": "A"}
        result = classify_alpha_check(data)
        assert result["final_status"] == "ACTIVE"

    def test_lowercase_status(self):
        data = {"ok": True, "status": "active", "is": {"checks": []}, "grade": "A"}
        result = classify_alpha_check(data)
        assert result["final_status"] == "ACTIVE"

    def test_none_status_falls_through_to_sc_pending(self):
        """None status becomes empty string, not ACTIVE/UNSUBMITTED, falls to SC_PENDING."""
        data = {"ok": True, "status": None, "is": {"checks": []}}
        result = classify_alpha_check(data)
        assert result["final_status"] == "SC_PENDING"

    def test_unknown_status_without_sc(self):
        """Unknown status with no SC checks → falls to SC_PENDING (sc_result is None)."""
        data = {"ok": True, "status": "UNKNOWN_STATUS", "is": {"checks": []}}
        result = classify_alpha_check(data)
        assert result["final_status"] == "SC_PENDING"

    def test_nan_fitness_handled(self):
        import math
        data = {"ok": True, "status": "ACTIVE", "is": {"checks": [], "fitness": float("nan")}, "grade": "A"}
        result = classify_alpha_check(data)
        assert result["fitness"] is None or math.isnan(result["fitness"])


class TestFinalizeAlphaStatuses:
    def _make_mock_client(self, responses: dict):
        client = MagicMock()
        def check_alpha_status(alpha_id):
            return responses.get(alpha_id, {"ok": False, "error": "unknown"})
        client.check_alpha_status = check_alpha_status
        return client

    def test_single_active_alpha(self):
        client = self._make_mock_client({
            "alpha1": {"ok": True, "status": "ACTIVE", "is": {"checks": [], "fitness": 1.5}, "grade": "A"},
        })
        result = finalize_alpha_statuses(client, ["alpha1"])
        assert result["summary"]["total"] == 1
        assert result["summary"]["resolved"] == 1
        assert result["summary"]["active"] == 1
        assert result["alphas"]["alpha1"]["final_status"] == "ACTIVE"

    def test_mixed_statuses(self):
        client = self._make_mock_client({
            "a1": {"ok": True, "status": "ACTIVE", "is": {"checks": []}, "grade": "A"},
            "a2": {"ok": True, "status": "UNSUBMITTED", "is": {"checks": [{"name": "SELF_CORRELATION", "result": "FAIL"}]}},
            "a3": {"ok": True, "status": "UNSUBMITTED", "is": {"checks": []}},
            "a4": {"ok": False, "error": "timeout"},
        })
        result = finalize_alpha_statuses(client, ["a1", "a2", "a3", "a4"])
        assert result["summary"]["total"] == 4
        assert result["summary"]["active"] == 1
        assert result["summary"]["sc_fail"] == 1
        assert result["summary"]["unsubmitted"] == 1
        assert result["summary"]["error"] == 1
        assert result["summary"]["resolved"] == 2  # active + sc_fail

    def test_empty_list(self):
        client = self._make_mock_client({})
        result = finalize_alpha_statuses(client, [])
        assert result["summary"]["total"] == 0
        assert result["summary"]["resolved"] == 0
        assert result["alphas"] == {}

    def test_all_pending(self):
        """When status is not ACTIVE/UNSUBMITTED and SC is PENDING → SC_PENDING."""
        client = self._make_mock_client({
            "a1": {"ok": True, "status": "SUBMITTED", "is": {"checks": [{"name": "SELF_CORRELATION", "result": "PENDING"}]}},
            "a2": {"ok": True, "status": "SUBMITTED", "is": {"checks": [{"name": "SELF_CORRELATION", "result": None}]}},
        })
        result = finalize_alpha_statuses(client, ["a1", "a2"])
        assert result["summary"]["sc_pending"] == 2
        assert result["summary"]["resolved"] == 0

    def test_calls_user_id_callback(self):
        calls = []
        with patch("qsearch.alpha_tracker.update_submitted_alpha_status_sync") as mock_update:
            mock_update.side_effect = lambda aid, status: calls.append((aid, status))
            client = self._make_mock_client({
                "a1": {"ok": True, "status": "ACTIVE", "is": {"checks": []}, "grade": "A"},
            })
            finalize_alpha_statuses(client, ["a1"], user_id="user1")
            assert len(calls) == 1
            assert calls[0] == ("a1", "active")

    def test_many_alphas_batch(self):
        responses = {}
        for i in range(50):
            alpha_id = f"a{i}"
            if i < 20:
                responses[alpha_id] = {"ok": True, "status": "ACTIVE", "is": {"checks": []}, "grade": "A"}
            elif i < 35:
                responses[alpha_id] = {"ok": True, "status": "UNSUBMITTED", "is": {"checks": [{"name": "SELF_CORRELATION", "result": "FAIL"}]}}
            else:
                responses[alpha_id] = {"ok": True, "status": "SUBMITTED", "is": {"checks": [{"name": "SELF_CORRELATION", "result": "PENDING"}]}}
        client = self._make_mock_client(responses)
        result = finalize_alpha_statuses(client, list(responses.keys()))
        assert result["summary"]["total"] == 50
        assert result["summary"]["active"] == 20
        assert result["summary"]["sc_fail"] == 15
        assert result["summary"]["sc_pending"] == 15

    def test_network_error_handling(self):
        client = MagicMock()
        def check_alpha_status(alpha_id):
            if alpha_id == "bad":
                raise ConnectionError("Connection refused")
            return {"ok": True, "status": "ACTIVE", "is": {"checks": []}, "grade": "A"}
        client.check_alpha_status = check_alpha_status
        with pytest.raises(ConnectionError):
            finalize_alpha_statuses(client, ["bad"])

    def test_duplicate_ids(self):
        client = self._make_mock_client({
            "a1": {"ok": True, "status": "ACTIVE", "is": {"checks": []}, "grade": "A"},
        })
        result = finalize_alpha_statuses(client, ["a1", "a1"])
        assert result["summary"]["total"] == 2
        assert result["summary"]["active"] == 2
