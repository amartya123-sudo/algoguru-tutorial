def validate(namespace):
    AnomalyInspector = namespace.get("AnomalyInspector")
    load_surface_split = namespace.get("load_surface_split")
    assert AnomalyInspector is not None, "Define a class named 'AnomalyInspector'."
    assert callable(load_surface_split), "load_surface_split helper must be defined."

    try:
        inspector = AnomalyInspector(epochs=20)
        unfitted_rejected = False
        val_clean = load_surface_split("val_clean")
        val_defect = load_surface_split("val_defect")
        val_masks = load_surface_split("val_masks")
        try:
            inspector.predict(val_clean[0])
        except Exception:
            unfitted_rejected = True
        assert unfitted_rejected, "predict() must raise an error if called before fit()."

        summary = inspector.fit()
        assert isinstance(summary, dict), "fit() must return a calibration summary dictionary."
        assert summary.get("f1", 0.0) >= 0.9, f"Expected calibrated validation F1 >= 0.9, got {summary.get('f1')}."

        clean_pred = inspector.predict(val_clean[0])
        assert clean_pred.get("is_defective") is False, f"Clean patch falsely flagged: {clean_pred}"
        assert clean_pred.get("boxes") == [], f"Clean patch must return zero boxes, got {clean_pred.get('boxes')}."
        assert clean_pred.get("mask_iou") is None, "mask_iou must be None when gt_mask is omitted."

        defect_pred = inspector.predict(val_defect[0], gt_mask=val_masks[0])
        assert defect_pred.get("is_defective") is True, f"Defective patch missed: {defect_pred}"
        assert defect_pred.get("anomaly_score", 0.0) > clean_pred.get("anomaly_score", 0.0) * 3.0
        assert isinstance(defect_pred.get("boxes"), list) and len(defect_pred["boxes"]) >= 1, (
            "Defective patch must yield at least one localized bounding box."
        )
        iou = defect_pred.get("mask_iou")
        assert isinstance(iou, float) and iou >= 0.4, f"Expected defect mask_iou >= 0.4, got {iou}."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"AnomalyInspector validation failed: {exc}") from exc

    return "Congratulations! End-to-End Surface Anomaly Inspector passed full verification."
