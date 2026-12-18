import json


def validate(namespace):
    BiTemporalStore = namespace.get("BiTemporalStore")
    ingest_with_chronological_repair = namespace.get("ingest_with_chronological_repair")
    data_dir = namespace.get("DATA_DIR")

    assert BiTemporalStore is not None, "Define class 'BiTemporalStore'."
    assert callable(ingest_with_chronological_repair), "Define function 'ingest_with_chronological_repair'."

    try:
        store = BiTemporalStore()
        episodes = json.loads((data_dir / "memory_episodes.json").read_text(encoding="utf-8"))
        for ep in episodes:
            ingest_with_chronological_repair(store, ep)

        # 1. Mid-timeline backfill (Bob -> Security @ 2025-04-01) must NOT overwrite AI Agents (@ 2025-06-05)
        bob_active_team = store.get_edges("Bob Patel", "team", include_inactive=False)
        assert [e["object"] for e in bob_active_team] == ["AI Agents"], (
            f"Backdated fact overwrote current truth! Expected ['AI Agents'], got {bob_active_team}"
        )
        bob_teams = {e["object"]: e for e in store.get_edges("Bob Patel", "team", include_inactive=True)}
        assert bob_teams["Platform"]["invalid_at"] == "2025-04-01T00:00:00Z"
        assert bob_teams["Platform"]["superseded_by"] == bob_teams["Security"]["id"]
        assert bob_teams["Security"]["invalid_at"] == "2025-06-05T00:00:00Z"
        assert bob_teams["Security"]["superseded_by"] == bob_teams["AI Agents"]["id"]

        # 2. Earliest backfill (Acme -> Pilot @ 2024-11-01) must stay bounded at Starter (@ 2025-01-10)
        acme_active = store.get_edges("Acme Corp", "subscription_plan", include_inactive=False)
        assert [e["object"] for e in acme_active] == ["Enterprise"]
        acme_plans = {e["object"]: e for e in store.get_edges("Acme Corp", "subscription_plan", include_inactive=True)}
        assert acme_plans["Pilot"]["invalid_at"] == "2025-01-10T00:00:00Z"
        assert acme_plans["Pilot"]["superseded_by"] == acme_plans["Starter"]["id"]

        # 3. Exact-timestamp correction (Dan -> Austin @ 2025-02-20) must expire erroneous NYC edge
        dan_active = store.get_edges("Dan Rivera", "office_city", include_inactive=False)
        assert [e["object"] for e in dan_active] == ["Austin"]
        dan_all = {e["object"]: e for e in store.get_edges("Dan Rivera", "office_city", include_inactive=True)}
        assert dan_all["New York"]["expired_at"] == "2025-08-05T10:30:00Z"
        assert dan_all["New York"]["superseded_by"] == dan_all["Austin"]["id"]

        # 4. Mid-timeline backfill (Bob -> Seattle @ 2025-02-15) must keep San Francisco current
        bob_active_city = store.get_edges("Bob Patel", "office_city", include_inactive=False)
        assert [e["object"] for e in bob_active_city] == ["San Francisco"]
        bob_cities = {e["object"]: e for e in store.get_edges("Bob Patel", "office_city", include_inactive=True)}
        assert bob_cities["Austin"]["invalid_at"] == "2025-02-15T00:00:00Z"
        assert bob_cities["Seattle"]["invalid_at"] == "2025-09-01T00:00:00Z"

        # 5. Idempotent replay does not duplicate episodes/edges
        count_before = len(store.get_edges(include_inactive=True))
        ingest_with_chronological_repair(store, episodes[-1])
        assert len(store.get_edges(include_inactive=True)) == count_before
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Chronological repair validation failed: {exc}") from exc

    return "Step 6 complete! Late-arrival chronological repair and retroactive correction verified."
