from pydantic import ValidationError


def validate(namespace):
    PREDICATE_CARDINALITY = namespace.get("PREDICATE_CARDINALITY")
    TemporalFact = namespace.get("TemporalFact")
    assert isinstance(PREDICATE_CARDINALITY, dict), "Define dict 'PREDICATE_CARDINALITY'."
    assert TemporalFact is not None, "Define Pydantic model 'TemporalFact'."

    try:
        functional_preds = {k for k, v in PREDICATE_CARDINALITY.items() if v == "functional"}
        multi_preds = {k for k, v in PREDICATE_CARDINALITY.items() if v == "multi_valued"}
        assert len(functional_preds) >= 4, "PREDICATE_CARDINALITY must define functional predicates."
        assert len(multi_preds) >= 2, "PREDICATE_CARDINALITY must define multi_valued predicates."
        assert PREDICATE_CARDINALITY.get("office_city") == "functional"
        assert PREDICATE_CARDINALITY.get("has_skill") == "multi_valued"

        fact = TemporalFact(
            id="f1",
            subject="  Alice Chen ",
            predicate="office_city",
            object=" New York ",
            valid_at="2025-01-12T00:00:00Z",
            invalid_at="2025-05-01T00:00:00Z",
            ingested_at="2025-01-12T09:30:00Z",
        )
        assert fact.subject == "Alice Chen" and fact.object == "New York"
        assert fact.cardinality == "functional"
        assert fact.is_valid_at("2025-01-12T00:00:00Z") is True, "valid_at boundary must be inclusive."
        assert fact.is_valid_at("2025-05-01T00:00:00Z") is False, "invalid_at boundary must be exclusive."
        assert fact.is_known_at("2025-01-12T09:30:00Z") is True
        assert fact.is_known_at("2025-01-12T09:29:59Z") is False
        assert fact.is_active_at("2025-03-01T00:00:00Z", "2025-04-01T00:00:00Z") is True
        assert fact.is_active_at("2025-05-01T00:00:00Z", "2025-04-01T00:00:00Z") is False

        skill = TemporalFact(
            subject="Bob Patel",
            predicate="has_skill",
            object="Python",
            valid_at="2025-02-10T00:00:00Z",
            ingested_at="2025-02-10T14:00:00Z",
        )
        assert skill.cardinality == "multi_valued"

        # Invalid predicate must raise ValidationError
        try:
            TemporalFact(
                subject="Alice Chen",
                predicate="favorite_color",
                object="Blue",
                valid_at="2025-01-01T00:00:00Z",
                ingested_at="2025-01-01T00:00:00Z",
            )
            raise AssertionError("Unknown predicate must fail validation.")
        except ValidationError:
            pass

        # Mismatched cardinality must raise ValidationError
        try:
            TemporalFact(
                subject="Alice Chen",
                predicate="office_city",
                object="New York",
                cardinality="multi_valued",
                valid_at="2025-01-01T00:00:00Z",
                ingested_at="2025-01-01T00:00:00Z",
            )
            raise AssertionError("Mismatched cardinality for functional predicate must fail validation.")
        except ValidationError:
            pass

        # invalid_at < valid_at must raise ValidationError
        try:
            TemporalFact(
                subject="Alice Chen",
                predicate="office_city",
                object="New York",
                valid_at="2025-05-01T00:00:00Z",
                invalid_at="2025-01-01T00:00:00Z",
                ingested_at="2025-05-01T00:00:00Z",
            )
            raise AssertionError("invalid_at < valid_at must fail validation.")
        except ValidationError:
            pass

        # expired_at < ingested_at must raise ValidationError
        try:
            TemporalFact(
                subject="Alice Chen",
                predicate="office_city",
                object="New York",
                valid_at="2025-01-01T00:00:00Z",
                ingested_at="2025-05-01T00:00:00Z",
                expired_at="2025-04-01T00:00:00Z",
            )
            raise AssertionError("expired_at < ingested_at must fail validation.")
        except ValidationError:
            pass
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Bi-temporal schema validation failed: {exc}") from exc

    return "Step 1 complete! Bi-temporal TemporalFact schema and predicate ontology verified."
