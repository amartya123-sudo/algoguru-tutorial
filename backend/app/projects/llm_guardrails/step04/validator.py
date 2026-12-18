def validate(namespace):
    extract_json_block = namespace.get("extract_json_block")
    parse_with_repair = namespace.get("parse_with_repair")
    assert callable(extract_json_block), "Define 'extract_json_block'."
    assert callable(parse_with_repair), "Define 'parse_with_repair'."
    try:
        fenced = 'Here you go:\n```json\n{"category":"billing","priority":"low","policy_id":"POL-REFUND-01","confidence":0.9,"summary":"Valid fenced refund summary payload."}\n```'
        extracted = extract_json_block(fenced)
        assert extracted.startswith("{") and extracted.endswith("}"), "extract_json_block must strip markdown fences."

        res1 = parse_with_repair("Triage", lambda _p: fenced, max_retries=2)
        assert res1.get("attempts") == 1 and res1.get("repaired") is False, "Valid fenced JSON should succeed on attempt 1."

        seen_prompts = []
        replies = iter([
            '{"category":"billing","priority":"medium","policy_id":"POL-BILLING-02","confidence":1.8,"summary":"Short"}',
            '{"category":"billing","priority":"medium","policy_id":"POL-BILLING-02","confidence":0.88,"summary":"Mid-cycle subscription downgrade qualifies for prorated credit."}',
        ])

        def mock_gen(p):
            seen_prompts.append(p)
            return next(replies)

        res2 = parse_with_repair("Prorate ticket", mock_gen, max_retries=2)
        assert res2.get("attempts") == 2 and res2.get("repaired") is True, "Must repair invalid schema on retry."
        assert len(res2.get("errors", [])) == 1, "Must record error from failed attempt."
        assert len(seen_prompts) == 2 and "error" in seen_prompts[1].lower(), "Retry prompt must include structured validation feedback."

        exhausted = False
        try:
            parse_with_repair("Bad", lambda _p: "not json at all", max_retries=1)
        except Exception:
            exhausted = True
        assert exhausted, "Must raise when max_retries are exhausted."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"JSON repair loop validation failed: {exc}") from exc
    return "Great job! JSON fence stripping and structured validation repair verified."
