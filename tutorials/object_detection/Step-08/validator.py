from collections import Counter

def validate(namespace):
    class_names_list = namespace.get("class_names_list")
    counts = namespace.get("counts")

    assert class_names_list is not None, "Create variable class_names_list."
    assert isinstance(class_names_list, list), "class_names_list must be a list."
    assert counts is not None, "Create variable counts."
    assert isinstance(counts, Counter), "counts must be a Counter instance."

    return "Awesome! Object counting works."
