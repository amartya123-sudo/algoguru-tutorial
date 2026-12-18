def validate(namespace):
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    load_transactions = namespace.get("load_transactions")
    split_transactions = namespace.get("split_transactions")
    build_preprocessor = namespace.get("build_preprocessor")
    fit_transform_splits = namespace.get("fit_transform_splits")
    assert callable(build_preprocessor), "Define 'build_preprocessor'."
    assert callable(fit_transform_splits), "Define 'fit_transform_splits'."

    try:
        rows = load_transactions()
        X_train, X_test, _, _ = split_transactions(rows)
        pre = build_preprocessor()
        assert isinstance(pre, ColumnTransformer), "build_preprocessor() must return a ColumnTransformer."

        X_train_t, X_test_t, fitted = fit_transform_splits(pre, X_train, X_test)
        assert X_train_t.shape == (900, 16), f"Expected X_train_t shape (900, 16), got {X_train_t.shape}."
        assert X_test_t.shape == (300, 16), f"Expected X_test_t shape (300, 16), got {X_test_t.shape}."
        assert np.all(np.isfinite(X_train_t)) and np.all(np.isfinite(X_test_t)), "Transformed arrays must be finite."

        transformers = [t for _, t, _ in fitted.transformers_]
        scalers = [t for t in transformers if isinstance(t, StandardScaler)]
        encoders = [t for t in transformers if isinstance(t, OneHotEncoder)]
        assert scalers, "ColumnTransformer must include StandardScaler for numeric columns."
        assert encoders, "ColumnTransformer must include OneHotEncoder for categorical columns."

        expected_train_mean = X_train[:, :5].astype(float).mean(axis=0)
        assert np.allclose(scalers[0].mean_, expected_train_mean, atol=1e-6), (
            "StandardScaler must be fitted strictly on X_train (leakage detected)."
        )

        unseen_row = np.array([[50.0, 12, 1, 5.0, 400, "crypto_exchange", "wire"]], dtype=object)
        unseen_t = fitted.transform(unseen_row)
        assert unseen_t.shape == (1, 16), "Unseen category transform must preserve output column count."
        assert np.allclose(unseen_t[0, 5:], 0.0), "Unseen categories must encode to all zeros with handle_unknown='ignore'."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Step 03 validation failed: {exc}") from exc

    return "Well done! ColumnTransformer scaled numerics strictly on train and handled unseen categories safely."
