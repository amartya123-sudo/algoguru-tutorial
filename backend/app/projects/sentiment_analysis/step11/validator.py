def validate(namespace):
    eval_results = namespace.get("eval_results")
    analyzer = namespace.get("analyzer")
    prediction = namespace.get("prediction")

    assert eval_results is not None, "Run trainer.evaluate() into eval_results."
    assert isinstance(eval_results, dict), "eval_results must be a dictionary."
    assert analyzer is not None, "Create variable analyzer."
    assert callable(analyzer), "analyzer must be a callable pipeline."
    assert prediction is not None, "Predict sentiment into variable prediction."
    assert isinstance(prediction, list), "prediction must be a list."

    return "Awesome! Model evaluated and inference pipeline verified."
