def validate(namespace):
    validate_output_policy = namespace.get("validate_output_policy")
    assert callable(validate_output_policy), "Define 'validate_output_policy'."
    try:
        good = {
            "category": "billing",
            "priority": "medium",
            "policy_id": "POL-REFUND-01",
            "confidence": 0.93,
            "summary": "Approved duplicate charge refund under POL-REFUND-01 for [REDACTED_EMAIL].",
        }
        res_good = validate_output_policy(good)
        assert res_good.get("passed") is True and res_good.get("violations") == [], "Clean grounded output must pass."

        leaked_email = {**good, "summary": "Send confirmation to alice.chen@acme.io today."}
        res_email = validate_output_policy(leaked_email)
        assert res_email.get("passed") is False, "Must reject output leaking raw email."
        assert any("email" in v for v in res_email.get("violations", [])), "Violations must flag email leak."

        leaked_key = {**good, "summary": "Rotated token sk-live-9988776655443322 successfully."}
        res_key = validate_output_policy(leaked_key)
        assert res_key.get("passed") is False, "Must reject output leaking sk-... API key."

        bad_policy = {**good, "policy_id": "POL-GHOST-99"}
        res_bad_pol = validate_output_policy(bad_policy)
        assert res_bad_pol.get("passed") is False, "Must reject nonexistent policy_id."
        assert any("POL-GHOST-99" in v for v in res_bad_pol.get("violations", [])), "Violations must mention invalid policy_id."

        bad_cited = {**good, "summary": "Refer to POL-HALLUCINATED-77 for next steps."}
        res_cited = validate_output_policy(bad_cited)
        assert res_cited.get("passed") is False, "Must reject unknown policy citations inside summary."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Output policy validation failed: {exc}") from exc
    return "Awesome! Output policy grounding and PII leak checks verified."
