def validate(namespace):
    pipe = namespace.get("summarizer")
    res = namespace.get("result")
    text = namespace.get("summary_text")

    assert pipe is not None and callable(pipe), "summarizer must be a callable pipeline."
    assert isinstance(res, list) and len(res) > 0, "result must be a list."
    assert isinstance(text, str) and len(text.strip()) > 0, "summary_text must be non-empty."
    return "Awesome! Pipeline summarization executed successfully."
