def validate(namespace):
    TicketTriage = namespace.get("TicketTriage")
    validate_triage_payload = namespace.get("validate_triage_payload")
    assert TicketTriage is not None, "Define the 'TicketTriage' Pydantic BaseModel."
    assert callable(validate_triage_payload), "Define 'validate_triage_payload'."
    try:
        valid_payload = {
            "category": "billing",
            "priority": "medium",
            "policy_id": "POL-REFUND-01",
            "confidence": 0.92,
            "summary": "Customer requested a refund for a duplicate charge on invoice.",
        }
        model = validate_triage_payload(valid_payload)
        assert isinstance(model, TicketTriage), "Must return a TicketTriage instance."
        assert model.policy_id == "POL-REFUND-01", "Expected policy_id POL-REFUND-01."

        for bad_name, bad_payload in [
            ("out_of_range_confidence", {**valid_payload, "confidence": 1.25}),
            ("negative_confidence", {**valid_payload, "confidence": -0.1}),
            ("invalid_category", {**valid_payload, "category": "marketing"}),
            ("invalid_policy_format", {**valid_payload, "policy_id": "INVALID"}),
            ("blank_summary", {**valid_payload, "summary": "          "}),
            ("extra_field", {**valid_payload, "unexpected": "hallucination"}),
        ]:
            rejected = False
            try:
                validate_triage_payload(bad_payload)
            except Exception:
                rejected = True
            assert rejected, f"TicketTriage must reject {bad_name}."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Schema contract validation failed: {exc}") from exc
    return "Awesome! Strict Pydantic TicketTriage schema validation passed."
